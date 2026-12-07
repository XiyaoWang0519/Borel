"""Ragged candidate/board interaction for the history actor's decision head.

The board has a fixed number of slots per decision; candidate rows are never
padded to the largest legal action set. Module and snapshot-parameter forwards
share the entire routing computation.
"""
from __future__ import annotations

import importlib.util
import math
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_activation import activate, activation_module, check_slope, module_slope

TRITON_MAX_SLOTS = 64
TRITON_MAX_DEPTH = 128


def require_router_triton(device: torch.device, dtype: torch.dtype,
                          slots: int, depth: int) -> None:
    """Fail closed when Triton router attention is requested on an unsupported host."""
    if device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("candidate_router_triton requires NVIDIA CUDA")
    if dtype != torch.float32:
        raise ValueError("candidate_router_triton requires FP32")
    if not (1 <= slots <= TRITON_MAX_SLOTS) or not (1 <= depth <= TRITON_MAX_DEPTH):
        raise ValueError(
            f"candidate_router_triton requires 1 <= slots <= {TRITON_MAX_SLOTS} and "
            f"1 <= depth <= {TRITON_MAX_DEPTH}"
        )
    if importlib.util.find_spec("triton") is None:
        raise RuntimeError("candidate_router_triton requires the CUDA environment's Triton")


def router_triton_available(device: torch.device, dtype: torch.dtype,
                            slots: int, depth: int) -> bool:
    try:
        require_router_triton(device, dtype, slots, depth)
        return True
    except (RuntimeError, ValueError):
        return False


def report_attention(q_b: Tensor, k_x: Tensor, v_x: Tensor, rows: Tensor, n: int, *,
                     offsets: Tensor | None = None, use_triton: bool = False) -> Tensor:
    """Candidates -> board-slot attention ``[n, slots, heads, d]``."""
    slots, heads, d = q_b.shape[1], q_b.shape[2], q_b.shape[3]
    if use_triton:
        if offsets is None:
            raise ValueError("Triton report_attention requires contiguous decision offsets")
        require_router_triton(q_b.device, q_b.dtype, slots, d)
        from train.history_candidate_router_kernel import triton_report_attention
        return triton_report_attention(q_b, k_x, v_x, offsets)
    scale = d ** -0.5
    scores_r = (k_x[:, None, :, :] * q_b[rows]).sum(-1) * scale
    attn_r = segment_softmax_nd(scores_r, rows, n)
    return k_x.new_zeros((n, slots, heads, d)).index_add(
        0, rows, attn_r[..., None] * v_x[:, None, :, :])


def feedback_attention(q_x: Tensor, k_b: Tensor, v_b: Tensor, rows: Tensor, *,
                       offsets: Tensor | None = None, use_triton: bool = False) -> Tensor:
    """Board-slot -> candidates attention ``[c, heads, d]``."""
    slots, d = k_b.shape[1], k_b.shape[3]
    if use_triton:
        if offsets is None:
            raise ValueError("Triton feedback_attention requires contiguous decision offsets")
        require_router_triton(q_x.device, q_x.dtype, slots, d)
        from train.history_candidate_router_kernel import triton_feedback_attention
        return triton_feedback_attention(q_x, k_b, v_b, offsets)
    scale = d ** -0.5
    scores_f = (q_x[:, None, :, :] * k_b[rows]).sum(-1) * scale
    attn_f = F.softmax(scores_f, dim=1)
    return (attn_f[..., None] * v_b[rows]).sum(1)


def segment_softmax_nd(scores: Tensor, rows: Tensor, count: int) -> Tensor:
    """FP32 softmax over candidates independently for each decision and extra index."""
    if scores.shape[0] == 0:
        return scores
    s = scores.float()
    shape = (count, *s.shape[1:])
    idx = rows.view(-1, *([1] * (s.ndim - 1))).expand_as(s)
    # The stabilizing offset has no effect on the softmax derivative. Detach
    # it to avoid differentiating tied maxima or empty segments' -inf.
    top = s.new_full(shape, -torch.inf).scatter_reduce(
        0, idx, s.detach(), reduce="amax", include_self=True)
    shifted = (s - top[rows]).exp()
    total = s.new_zeros(shape).index_add(0, rows, shifted)
    return (shifted / total[rows]).to(scores.dtype)


# A layer accessor lets the live module use its registered submodules while
# the snapshot runner uses their flat parameter tensors without constructing
# modules, moving weights, or duplicating the routing formulas.
_Layer = Callable[[str, Tensor], Tensor]


def _module_layer(module: nn.Module) -> _Layer:
    def apply(name: str, x: Tensor) -> Tensor:
        if name == "kv_proj_x":
            k, v = module.k_proj_x, module.v_proj_x
            return F.linear(x, torch.cat((k.weight, v.weight), dim=0),
                            torch.cat((k.bias, v.bias), dim=0))
        if name == "qkv_proj_sa":
            q, k, v = module.q_proj_sa, module.k_proj_sa, module.v_proj_sa
            return F.linear(x, torch.cat((q.weight, k.weight, v.weight), dim=0),
                            torch.cat((q.bias, k.bias, v.bias), dim=0))
        if name == "kv_proj_b":
            k, v = module.k_proj_b, module.v_proj_b
            return F.linear(x, torch.cat((k.weight, v.weight), dim=0),
                            torch.cat((k.bias, v.bias), dim=0))
        return getattr(module, name)(x)
    return apply


def _parameter_layer(params: dict[str, Tensor], prefix: str, eps: float,
                     negative_slope: float) -> _Layer:
    def apply(name: str, x: Tensor) -> Tensor:
        if name == "kv_proj_x":
            return F.linear(
                x,
                torch.cat((params[prefix + "k_proj_x.weight"],
                           params[prefix + "v_proj_x.weight"]), dim=0),
                torch.cat((params[prefix + "k_proj_x.bias"],
                           params[prefix + "v_proj_x.bias"]), dim=0),
            )
        if name == "qkv_proj_sa":
            return F.linear(
                x,
                torch.cat((params[prefix + "q_proj_sa.weight"],
                           params[prefix + "k_proj_sa.weight"],
                           params[prefix + "v_proj_sa.weight"]), dim=0),
                torch.cat((params[prefix + "q_proj_sa.bias"],
                           params[prefix + "k_proj_sa.bias"],
                           params[prefix + "v_proj_sa.bias"]), dim=0),
            )
        if name == "kv_proj_b":
            return F.linear(
                x,
                torch.cat((params[prefix + "k_proj_b.weight"],
                           params[prefix + "v_proj_b.weight"]), dim=0),
                torch.cat((params[prefix + "k_proj_b.bias"],
                           params[prefix + "v_proj_b.bias"]), dim=0),
            )
        key = prefix + name
        if name in ("board_ffn", "cand_ffn", "score_head"):
            hidden = F.linear(x, params[key + ".0.weight"], params[key + ".0.bias"])
            return F.linear(activate(hidden, negative_slope),
                            params[key + ".2.weight"], params[key + ".2.bias"])
        weight, bias = params[key + ".weight"], params[key + ".bias"]
        if weight.ndim == 1:
            return F.layer_norm(x, weight.shape, weight, bias, eps)
        return F.linear(x, weight, bias)
    return apply


def _round_forward(layer: _Layer, b: Tensor, x: Tensor, b_in: Tensor, x_in: Tensor,
                   rows: Tensor, n: int, g_b: Tensor, g_x: Tensor, *,
                   width: int, heads: int, slots: int,
                   offsets: Tensor | None = None,
                   use_triton: bool = False) -> tuple[Tensor, Tensor]:
    d = width // heads
    scale = d ** -0.5
    c = x.shape[0]

    # Candidates report to the board: softmax across ragged candidate sets.
    b1, x1 = layer("ln_b1", b_in), layer("ln_x1", x_in)
    q_b = layer("q_norm_b", layer("q_proj_b", b1).view(n, slots, heads, d))
    kv_x = layer("kv_proj_x", x1).view(c, 2, heads, d)
    k_x = layer("k_norm_x", kv_x[:, 0])
    v_x = kv_x[:, 1]
    agg_b = report_attention(q_b, k_x, v_x, rows, n,
                             offsets=offsets, use_triton=use_triton).reshape(n, slots, width)
    b_mid = b_in + layer("out_proj_b", agg_b)

    # Unmasked board self-attention, using explicit FP32 attention math.
    bsa = layer("ln_b_sa", b_mid)
    qkv_sa = layer("qkv_proj_sa", bsa).view(n, slots, 3, heads, d)
    q_sa = layer("q_norm_sa", qkv_sa[:, :, 0]).transpose(1, 2)
    k_sa = layer("k_norm_sa", qkv_sa[:, :, 1]).transpose(1, 2)
    v_sa = qkv_sa[:, :, 2].transpose(1, 2)
    sa_scores = torch.matmul(q_sa.float(), k_sa.float().transpose(-2, -1)) * scale
    sa_attn = F.softmax(sa_scores, dim=-1)
    sa_out = torch.matmul(sa_attn, v_sa.float()).transpose(1, 2).reshape(
        n, slots, width).to(v_sa.dtype)
    b_mid = b_mid + layer("out_proj_sa", sa_out)
    b_new = b_mid + layer("board_ffn", layer("ln_b2", b_mid))
    b_next = b + g_b.view(1, 1, width) * (b_new - b_in)

    # Feedback must read the gated board, including on the final round.
    x2, b3 = layer("ln_x2", x_in), layer("ln_b3", b_next)
    q_x = layer("q_norm_x", layer("q_proj_x", x2).view(c, heads, d))
    kv_b = layer("kv_proj_b", b3).view(n, slots, 2, heads, d)
    k_b = layer("k_norm_b", kv_b[:, :, 0])
    v_b = kv_b[:, :, 1]
    agg_x = feedback_attention(q_x, k_b, v_b, rows,
                               offsets=offsets, use_triton=use_triton).reshape(c, width)
    x_mid = x_in + layer("out_proj_x", agg_x)
    x_new = x_mid + layer("cand_ffn", layer("ln_x3", x_mid))
    x_next = x + g_x.view(1, width) * (x_new - x_in)
    return b_next, x_next


def _check_dimensions(width: int, heads: int, slots: int) -> None:
    if width <= 0 or heads <= 0 or slots <= 0 or width % heads:
        raise ValueError("router requires positive width, heads, slots and width divisible by heads")


class CandidateBoardRound(nn.Module):
    """One pre-LN, QK-normalized round of candidate/board exchange."""

    def __init__(self, width: int, heads: int = 8, slots: int = 8,
                 negative_slope: float = 0.0):
        super().__init__()
        _check_dimensions(width, heads, slots)
        self.width, self.heads, self.slots = width, heads, slots
        self.depth = depth = width // heads
        self.scale = depth ** -0.5
        self.negative_slope = check_slope(negative_slope)

        self.ln_b1 = nn.LayerNorm(width)
        self.ln_x1 = nn.LayerNorm(width)
        self.q_proj_b = nn.Linear(width, width)
        self.k_proj_x = nn.Linear(width, width)
        self.v_proj_x = nn.Linear(width, width)
        self.out_proj_b = nn.Linear(width, width)
        self.q_norm_b = nn.LayerNorm(depth)
        self.k_norm_x = nn.LayerNorm(depth)

        self.ln_b_sa = nn.LayerNorm(width)
        self.q_proj_sa = nn.Linear(width, width)
        self.k_proj_sa = nn.Linear(width, width)
        self.v_proj_sa = nn.Linear(width, width)
        self.out_proj_sa = nn.Linear(width, width)
        self.q_norm_sa = nn.LayerNorm(depth)
        self.k_norm_sa = nn.LayerNorm(depth)

        self.ln_b2 = nn.LayerNorm(width)
        self.board_ffn = nn.Sequential(nn.Linear(width, width * 4),
                                       activation_module(negative_slope),
                                       nn.Linear(width * 4, width))

        self.ln_x2 = nn.LayerNorm(width)
        self.ln_b3 = nn.LayerNorm(width)
        self.q_proj_x = nn.Linear(width, width)
        self.k_proj_b = nn.Linear(width, width)
        self.v_proj_b = nn.Linear(width, width)
        self.out_proj_x = nn.Linear(width, width)
        self.q_norm_x = nn.LayerNorm(depth)
        self.k_norm_b = nn.LayerNorm(depth)

        self.ln_x3 = nn.LayerNorm(width)
        self.cand_ffn = nn.Sequential(nn.Linear(width, width * 4),
                                      activation_module(negative_slope),
                                      nn.Linear(width * 4, width))

    def forward(self, b: Tensor, x: Tensor, b_in: Tensor, x_in: Tensor,
                rows: Tensor, n: int, g_b: Tensor, g_x: Tensor, *,
                offsets: Tensor | None = None,
                use_triton: bool = False) -> tuple[Tensor, Tensor]:
        return _round_forward(_module_layer(self), b, x, b_in, x_in, rows, n, g_b, g_x,
                              width=self.width, heads=self.heads, slots=self.slots,
                              offsets=offsets, use_triton=use_triton)


def _loop_schedule(loop_steps: Tensor | int | None, n: int, rounds: int,
                   share_rounds: bool, device: torch.device) -> tuple[int, Tensor | None]:
    """Return the maximum depth and, only for mixed depths, the row-wise schedule."""
    if loop_steps is None:
        return rounds, None
    if isinstance(loop_steps, bool):
        raise ValueError("loop_steps must be integer, not bool")
    if isinstance(loop_steps, int):
        low = high = loop_steps
        k_vec = None
    elif isinstance(loop_steps, Tensor):
        if loop_steps.shape != (n,) or loop_steps.dtype not in (
            torch.uint8, torch.uint16, torch.uint32, torch.uint64,
            torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("loop_steps must be an integer tensor of shape (n,)")
        if n == 0:
            return rounds, None
        k_vec = loop_steps.to(device=device, dtype=torch.long)
        low, high = int(k_vec.min()), int(k_vec.max())
    else:
        raise ValueError("loop_steps must be an integer or integer tensor")
    if low < 1 or (not share_rounds and (low != rounds or high != rounds)):
        raise ValueError("loop_steps must be positive and equal rounds without sharing")
    return high, k_vec if low != high else None


_Round = Callable[..., tuple[Tensor, Tensor]]


def _router_forward(layer: _Layer, round_step: _Round, state: Tensor, actions: Tensor,
                    rows: Tensor, *, width: int, heads: int, slots: int, rounds: int,
                    share_rounds: bool, g_b: Tensor, g_x: Tensor,
                    alpha_b: Tensor | None, alpha_x: Tensor | None,
                    loop_steps: Tensor | int | None,
                    return_features: bool,
                    offsets: Tensor | None = None,
                    use_triton: bool = False,
                    cand_addon: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
    if use_triton:
        require_router_triton(state.device, state.dtype, slots, width // heads)
    n, c = state.shape[0], actions.shape[0]
    steps, k_vec = _loop_schedule(loop_steps, n, rounds, share_rounds, state.device)
    board_0 = layer("board_in_proj", state).view(n, slots, width)
    cand_0 = layer("cand_in_proj", actions) + layer("state_to_cand", state)[rows]
    if cand_addon is not None:
        # Optional per-candidate input (the actor's candidate rank readout).
        cand_0 = cand_0 + cand_addon

    cand_order: Tensor | None = None
    offsets_use: Tensor | None = None
    if k_vec is not None and c:
        order = torch.argsort(k_vec, descending=True, stable=True)
        inv_order = torch.argsort(order)
        k_sorted = k_vec[order]
        board_0 = board_0[order]
        sorted_rows = inv_order[rows]
        cand_order = torch.argsort(sorted_rows, stable=True)
        sorted_rows = sorted_rows[cand_order]
        cand_0 = cand_0[cand_order]
        # One host transfer for all prefix sizes, not a sync at every round.
        active_n = (k_sorted[None, :] > torch.arange(
            steps, device=k_sorted.device)[:, None]).sum(1)
        if sorted_rows.device.type == "mps":
            # Keep this path independent of MPS support for bincount.
            active_c = (sorted_rows[None, :] < active_n[:, None]).sum(1)
        else:
            cand_ends = torch.cat((rows.new_zeros(1),
                                  torch.bincount(sorted_rows, minlength=n).cumsum(0)))
            active_c = cand_ends[active_n]
            if use_triton:
                offsets_use = cand_ends
        sizes = torch.stack((active_n, active_c), dim=1).tolist()
    else:
        sorted_rows = rows
        sizes = [(n, c)] * steps
        if use_triton and c:
            if offsets is not None:
                offsets_use = offsets
            elif c <= 1 or bool((rows[1:] >= rows[:-1]).all()):
                offsets_use = torch.cat((rows.new_zeros(1),
                                         torch.bincount(rows, minlength=n).cumsum(0)))
            else:
                cand_order = torch.argsort(rows, stable=True)
                sorted_rows = rows[cand_order]
                cand_0 = cand_0[cand_order]
                offsets_use = torch.cat((rows.new_zeros(1),
                                         torch.bincount(sorted_rows, minlength=n).cumsum(0)))

    b, x = board_0, cand_0
    if c:
        for t, (n_t, c_t) in enumerate(sizes):
            idx = min(t, rounds - 1)
            b_act = b[:n_t] if n_t < n else b
            x_act = x[:c_t] if c_t < c else x
            if share_rounds:
                assert alpha_b is not None and alpha_x is not None
                a_b, a_x = alpha_b[idx].sigmoid(), alpha_x[idx].sigmoid()
                b0_act = board_0[:n_t] if n_t < n else board_0
                x0_act = cand_0[:c_t] if c_t < c else cand_0
                b_in = (1.0 - a_b) * b_act + a_b * b0_act
                x_in = (1.0 - a_x) * x_act + a_x * x0_act
            else:
                b_in, x_in = b_act, x_act
            rows_act = sorted_rows[:c_t] if c_t < c else sorted_rows
            off_act = (offsets_use[:n_t + 1] if (offsets_use is not None and n_t < n)
                       else offsets_use)
            b_next, x_next = round_step(t, b_act, x_act, b_in, x_in,
                                        rows_act, n_t, g_b[idx], g_x[idx],
                                        offsets=off_act, use_triton=use_triton)
            b = torch.cat((b_next, b[n_t:]), dim=0) if n_t < n else b_next
            x = torch.cat((x_next, x[c_t:]), dim=0) if c_t < c else x_next
        if cand_order is not None:
            x = x[torch.argsort(cand_order)]

    x_out = layer("coda_norm", x)
    logits = layer("score_head", x_out).squeeze(-1)
    return (logits, x_out) if return_features else logits


class CandidateBoardRouter(nn.Module):
    """Independent interaction rounds (Option A), or one recurrent shared round."""

    def __init__(self, state_width: int, action_width: int, width: int = 256,
                 heads: int = 8, slots: int = 8, rounds: int = 4,
                 share_rounds: bool = False, negative_slope: float = 0.0):
        super().__init__()
        _check_dimensions(width, heads, slots)
        if min(state_width, action_width, rounds) <= 0:
            raise ValueError("router requires positive input widths and round count")
        self.state_width, self.action_width = state_width, action_width
        self.width, self.heads, self.slots = width, heads, slots
        self.num_rounds = rounds
        self.share_rounds = bool(share_rounds)
        self.negative_slope = check_slope(negative_slope)
        # Runtime backend switch only: weights and checkpoints stay identical.
        self.use_triton = False

        self.board_in_proj = nn.Linear(state_width, slots * width)
        self.cand_in_proj = nn.Linear(action_width, width)
        self.state_to_cand = nn.Linear(state_width, width)
        if self.share_rounds:
            self.shared_round = CandidateBoardRound(width, heads, slots, negative_slope)
            self.rounds = None
        else:
            self.rounds = nn.ModuleList([
                CandidateBoardRound(width, heads, slots, negative_slope) for _ in range(rounds)])
            self.shared_round = None

        self.g_b = nn.Parameter(torch.full((rounds, width), 0.1))
        self.g_x = nn.Parameter(torch.full((rounds, width), 0.1))
        if self.share_rounds:
            init_alpha = math.log(0.1 / 0.9)
            self.alpha_b = nn.Parameter(torch.full((rounds,), init_alpha))
            self.alpha_x = nn.Parameter(torch.full((rounds,), init_alpha))
        else:
            self.alpha_b = self.alpha_x = None

        self.coda_norm = nn.LayerNorm(width)
        self.score_head = nn.Sequential(nn.Linear(width, width),
                                        activation_module(negative_slope),
                                        nn.Linear(width, 1))
        with torch.no_grad():
            self.score_head[-1].weight.mul_(0.01)
            self.score_head[-1].bias.zero_()

    def forward(self, state: Tensor, actions: Tensor, rows: Tensor, *,
                loop_steps: Tensor | int | None = None,
                return_features: bool = False,
                offsets: Tensor | None = None,
                use_triton: bool | None = None,
                cand_addon: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        """``cand_addon`` (optional, ``[candidates, width]``) is added to every
        candidate's initial router state, before the first round."""
        triton_on = self.use_triton if use_triton is None else bool(use_triton)

        def step(t: int, *args, **kwargs) -> tuple[Tensor, Tensor]:
            mod = self.shared_round if self.share_rounds else self.rounds[t]
            return mod(*args, **kwargs)

        return _router_forward(_module_layer(self), step, state, actions, rows,
                               width=self.width, heads=self.heads, slots=self.slots,
                               rounds=self.num_rounds, share_rounds=self.share_rounds,
                               g_b=self.g_b, g_x=self.g_x, alpha_b=self.alpha_b,
                               alpha_x=self.alpha_x, loop_steps=loop_steps,
                               return_features=return_features,
                               offsets=offsets, use_triton=triton_on, cand_addon=cand_addon)


def router_parameter_dict(router: CandidateBoardRouter) -> dict[str, Tensor]:
    """Flat live parameters with the same names as the state dict."""
    return dict(router.named_parameters())


def router_parameters(router: CandidateBoardRouter) -> tuple[Tensor, ...]:
    """Live parameters in deterministic module registration order."""
    return tuple(router.parameters())


def run_candidate_board_router_params(
    params: dict[str, Tensor], state: Tensor, actions: Tensor, rows: Tensor, *,
    width: int, heads: int, slots: int, rounds: int, share_rounds: bool,
    negative_slope: float, eps: float = 1e-5,
    loop_steps: Tensor | int | None = None, return_features: bool = False,
    offsets: Tensor | None = None, use_triton: bool = False,
    cand_addon: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Stateless router forward over one snapshot's flat parameter dictionary."""
    def step(t: int, *args, **kwargs) -> tuple[Tensor, Tensor]:
        prefix = "shared_round." if share_rounds else f"rounds.{t}."
        return _round_forward(_parameter_layer(params, prefix, eps, negative_slope),
                              *args, width=width, heads=heads, slots=slots, **kwargs)

    return _router_forward(_parameter_layer(params, "", eps, negative_slope), step,
                           state, actions, rows, width=width, heads=heads, slots=slots,
                           rounds=rounds, share_rounds=share_rounds, g_b=params["g_b"],
                           g_x=params["g_x"], alpha_b=params.get("alpha_b"),
                           alpha_x=params.get("alpha_x"), loop_steps=loop_steps,
                           return_features=return_features,
                           offsets=offsets, use_triton=use_triton, cand_addon=cand_addon)


def validate_router(router: CandidateBoardRouter, *, state_width: int,
                    action_width: int, width: int, heads: int, slots: int,
                    rounds: int, share_rounds: bool, negative_slope: float,
                    eps: float) -> None:
    """Reject modules the stateless FP32 snapshot runner cannot reproduce."""
    def require(valid: bool, what: str) -> None:
        if not valid:
            raise ValueError(f"merged snapshot inference requires standard candidate router: {what}")

    def linear(mod: nn.Module, in_dim: int, out_dim: int) -> None:
        require(type(mod) is nn.Linear and mod.in_features == in_dim
                and mod.out_features == out_dim and mod.weight.shape == (out_dim, in_dim)
                and mod.bias is not None and mod.bias.shape == (out_dim,), "biased linear dimensions")

    def norm(mod: nn.Module, dim: int) -> None:
        require(type(mod) is nn.LayerNorm and mod.normalized_shape == (dim,)
                and mod.elementwise_affine and mod.weight is not None
                and mod.weight.shape == (dim,) and mod.bias is not None
                and mod.bias.shape == (dim,) and mod.eps == eps, "affine LayerNorm dimensions/eps")

    def mlp(mod: nn.Module, hidden: int, out_dim: int) -> None:
        require(type(mod) is nn.Sequential and len(mod) == 3
                and module_slope(mod[1]) == negative_slope
                and not mod[1].inplace, "MLP activation")
        linear(mod[0], width, hidden)
        linear(mod[2], hidden, out_dim)

    def parameter(p: Tensor, shape: tuple[int, ...]) -> None:
        require(isinstance(p, nn.Parameter) and p.shape == shape, "gate/injection dimensions")

    _check_dimensions(width, heads, slots)
    require(type(router) is CandidateBoardRouter, "module type")
    require((router.state_width, router.action_width, router.width, router.heads,
             router.slots, router.num_rounds, router.share_rounds, router.negative_slope)
            == (state_width, action_width, width, heads, slots, rounds,
                share_rounds, negative_slope), "configuration")
    linear(router.board_in_proj, state_width, slots * width)
    linear(router.cand_in_proj, action_width, width)
    linear(router.state_to_cand, state_width, width)
    parameter(router.g_b, (rounds, width))
    parameter(router.g_x, (rounds, width))
    if share_rounds:
        require(router.rounds is None, "shared-round layout")
        parameter(router.alpha_b, (rounds,))
        parameter(router.alpha_x, (rounds,))
        modules = [router.shared_round]
    else:
        require(type(router.rounds) is nn.ModuleList and len(router.rounds) == rounds
                and router.shared_round is None and router.alpha_b is None
                and router.alpha_x is None, "independent-round layout")
        require(len({id(m) for m in router.rounds}) == rounds, "independent round modules")
        modules = router.rounds
    for mod in modules:
        require(type(mod) is CandidateBoardRound, "round module type")
        require((mod.width, mod.heads, mod.slots, mod.depth, mod.scale, mod.negative_slope)
                == (width, heads, slots, width // heads, (width // heads) ** -0.5,
                    negative_slope), "round configuration")
        for name in ("ln_b1", "ln_x1", "ln_b_sa", "ln_b2", "ln_x2", "ln_b3", "ln_x3"):
            norm(getattr(mod, name), width)
        for name in ("q_norm_b", "k_norm_x", "q_norm_sa", "k_norm_sa", "q_norm_x", "k_norm_b"):
            norm(getattr(mod, name), width // heads)
        for name in ("q_proj_b", "k_proj_x", "v_proj_x", "out_proj_b",
                     "q_proj_sa", "k_proj_sa", "v_proj_sa", "out_proj_sa",
                     "q_proj_x", "k_proj_b", "v_proj_b", "out_proj_x"):
            linear(getattr(mod, name), width, width)
        mlp(mod.board_ffn, 4 * width, width)
        mlp(mod.cand_ffn, 4 * width, width)
    norm(router.coda_norm, width)
    mlp(router.score_head, width, 1)
    require(all(p.dtype == torch.float32 for p in router.parameters()), "FP32 parameters")
