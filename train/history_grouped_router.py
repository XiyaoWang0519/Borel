"""Grouped projections for real candidates, decisions and events with stacked FP32 weights.

Only imported for rollout_grouped_router. TF32 follows the CUDA matmul setting.
Slots are independent policies and can have very different numbers of rows.
A tile never crosses a slot boundary. No extra weight copies are needed.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
import triton
import triton.language as tl

from train.common import precision
from train.history_candidate_router import _round_forward, _router_forward
from train.history_rank_encoder import extract_cand_rank_weights
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_policy_config import HistoryPolicyConfig
    from train.history_snapshot_layout import MergedLayout


@triton.jit
def _rank_readout(PROJ, ROWS, TOP, WEIGHTS, OUT, ORDER: tl.constexpr):
    # Two graph capacities. Both are multiples of 16, width is exactly 384.
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    first = tl.load(ROWS + r).to(tl.int32) * 15
    result = tl.zeros((16, 128), tl.float32)
    for i in tl.static_range(5):
        index = r * 5 + ORDER[i]
        pos = first + tl.load(TOP + index).to(tl.int32)
        weight = tl.load(WEIGHTS + index)
        x = tl.load(PROJ + pos[:, None] * 384 + c[None, :])
        result += x * weight[:, None]
    tl.store(OUT + r[:, None] * 384 + c[None, :], result)


def fused_rank_readout(proj: Tensor, rows: Tensor, top: Tensor, weights: Tensor) -> Tensor:
    """Gather five rank vectors directly into an FP32 sum in merged graph inference."""
    count = rows.numel()
    if (torch.is_grad_enabled() or proj.ndim != 3 or proj.shape[1:] != (15, 384)
            or not 0 < proj.size(0) <= 128 or proj.dtype != torch.float32
            or weights.dtype != torch.float32 or rows.dtype not in (torch.int32, torch.int64)
            or top.dtype != torch.int64 or count not in (5120, 8192)
            or rows.shape != (count,) or top.shape != weights.shape or top.shape != (count, 5)
            or not all(x.is_cuda and x.is_contiguous() and x.device == proj.device
                       for x in (proj, rows, top, weights))):
        raise ValueError("invalid grouped FP32 rank readout")
    y = proj.new_empty((count, 384))
    with torch.cuda.device(proj.device):
        # The five-way ATen sum adds lane 4 to lane 0 before merging lanes 1-3.
        # The product in the unfused expression is rounded before the sum.
        _rank_readout[(count // 16, 3)](proj, rows, top, weights, y, (0, 4, 1, 2, 3),
                                        num_warps=8, num_stages=1, enable_fp_fusion=False)
    return y


def rank_readout(proj: Tensor, rows: Tensor, top: Tensor, weights: Tensor) -> Tensor:
    return (proj[rows[:, None], top] * weights[..., None]).sum(dim=1)


@triton.jit
def _tf32(x):
    # tl.dot can truncate FP32 inputs to TF32. Explicitly round both operands
    # first, keeping the FP32 exponent and accumulating in FP32.
    return tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;", constraints="=r,f", args=[x],
        dtype=tl.int32, is_pure=True, pack=1,
    ).to(tl.float32, bitcast=True)


@triton.jit
def _linear(X, W, B, Tiles, Out, K: tl.constexpr, N: tl.constexpr,
            SWK: tl.constexpr, SWN: tl.constexpr, SLOPE: tl.constexpr,
            USE_TF32: tl.constexpr, BF16: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            PADDED_PLAN: tl.constexpr = False, WeightSlots=None,
            Residual=None, Start=None, Gate=None, GATE_STRIDE: tl.constexpr = 0):
    block = 3 * tl.program_id(0)
    stop = tl.load(Tiles + block + 2)
    if PADDED_PLAN:
        if stop == 0:
            return
    slot = tl.load(Tiles + block)
    matrix = slot
    if WeightSlots is not None:
        matrix = tl.load(WeightSlots + slot)
    row = tl.load(Tiles + block + 1) + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(X + row[:, None] * K + k[None, :],
                    (row[:, None] < stop) & (k[None, :] < K), other=0.)
        w = tl.load(W + matrix * K * N + k[:, None] * SWK + col[None, :] * SWN,
                    (k[:, None] < K) & (col[None, :] < N), other=0.)
        if BF16:
            acc = tl.dot(x.to(tl.bfloat16), w.to(tl.bfloat16), acc)
        elif USE_TF32:
            acc = tl.dot(_tf32(x), _tf32(w), acc, input_precision="tf32")
        else:
            acc = tl.dot(x, w, acc, input_precision="ieee")
    bias = tl.load(B + slot * N + col, col < N, other=0.)
    y = acc + bias[None, :]
    if SLOPE >= 0.:
        y = tl.where(y >= 0., y, y * SLOPE)
    if Residual is not None:
        index = row[:, None] * N + col[None, :]
        valid = (row[:, None] < stop) & (col[None, :] < N)
        y = tl.load(Residual + index, valid, 0.) + y
        if Start is not None:
            # Gate and bias are local. Only the projection matrix may be
            # remapped to another device-local copy in WeightSlots.
            start = tl.load(Start + index, valid, 0.)
            gate = tl.load(Gate + slot * GATE_STRIDE + col, col < N, 0.)
            gate = tl.broadcast_to(gate[None, :], (BM, BN))
            delta = y - start
            y = tl.where(tl.abs(gate) < .5, tl.fma(gate, delta, start),
                         tl.fma(-(1. - gate), delta, y))
    tl.store(Out + row[:, None] * N + col[None, :], y,
             (row[:, None] < stop) & (col[None, :] < N))


class _TileProjection:
    """A tile map used by every linear layer with the same slot boundaries."""

    def __init__(self, tiles: Tensor, block: int, tf32: bool, *, padded: bool = False,
                 wide_board: bool = False) -> None:
        self.tiles = tiles
        self.block = block
        self.tf32 = tf32
        self.padded = padded
        self.wide_board = wide_board

    def __call__(self, x: Tensor, w: Tensor, b: Tensor, slope: float = -1.,
                 *, weight_slots: Tensor | None = None, residual: Tensor | None = None,
                 start: Tensor | None = None, gate: Tensor | None = None) -> Tensor:
        x = x.contiguous()
        k, n = w.shape[-1], w.shape[1]
        assert x.shape[-1] == k and w.stride(0) == k * n and b.is_contiguous()
        y = x.new_empty((*x.shape[:-1], n))
        if residual is not None:
            assert residual.shape == y.shape and residual.is_contiguous()
        if gate is not None or start is not None:
            assert residual is not None and start is not None and gate is not None
            assert start.shape == y.shape and start.is_contiguous()
            assert gate.shape == b.shape and gate.stride(1) == 1
        # The row plan owns exactly one slot per block. Change only tile
        # geometry, preserving the FP32 inner product and activation order.
        width = 128 if self.block >= 64 else 64
        warps = 4 if self.block >= 64 else 2
        inner, stages = 32, 3
        if self.block == 128:
            # A single 32-wide dot must not turn into two 16-wide products.
            inner = 32 if k <= 32 else 16
            stages = 4 if n == 384 and inner == 16 else 2
        elif self.wide_board and min(k, n) >= 384:
            width, inner = 128, 16
        with torch.cuda.device(x.device):
            _linear[(len(self.tiles), triton.cdiv(n, width))](
                x, w, b, self.tiles, y, k, n, w.stride(2), w.stride(1), slope,
                self.tf32, precision.current().amp_bf16 and precision.large(k, n),
                self.block, width, inner,
                PADDED_PLAN=self.padded, WeightSlots=weight_slots,
                Residual=residual, Start=start, Gate=gate,
                GATE_STRIDE=0 if gate is None else gate.stride(0),
                num_warps=warps, num_stages=stages,
                enable_fp_fusion=bool(self.tf32))
        return y


class _Projection(_TileProjection):
    def __init__(self, slots: Sequence[int], bounds: list[tuple[int, int]], device: torch.device,
                 block: int, repeat: int = 1, tf32: bool | None = None, *,
                 wide_board: bool = False) -> None:
        tiles = [(slot, i, end * repeat) for slot, (begin, end) in zip(slots, bounds, strict=True)
                 for i in range(begin * repeat, end * repeat, block)]
        plan, = upload_arrays((np.asarray(tiles, np.int32),), device)
        super().__init__(plan, block, bool(torch.backends.cuda.matmul.allow_tf32)
                         if tf32 is None else tf32, wide_board=wide_board)


@triton.jit
def _affine_norm(X, W, B, Owners, Out, VECTORS, D: tl.constexpr,
                 PER_ROW: tl.constexpr, GROUP: tl.constexpr, STRIDE: tl.constexpr,
                 EPS: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, Live=None):
    if Live is not None:
        if tl.program_id(0) * BM >= tl.load(Live) * PER_ROW:
            return
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    owner = tl.load(Owners + i // PER_ROW, i < VECTORS, other=0)
    # Each Q/K slice may skip the other projections between sets of heads.
    base = (i // GROUP) * STRIDE + (i % GROUP) * D
    valid = (i[:, None] < VECTORS) & (d[None, :] < D)
    x = tl.load(X + base[:, None] + d[None, :], valid, other=0.)
    offset = owner[:, None] * D + d[None, :]
    scale = tl.load(W + offset, valid, other=0.)
    bias = tl.load(B + offset, valid, other=0.)
    mean = tl.sum(x, axis=1) / D
    centered = tl.where(d[None, :] < D, x - mean[:, None], 0.)
    var = tl.sum(centered * centered, axis=1) / D
    norm = centered * tl.rsqrt(var[:, None] + EPS)
    tl.store(Out + i[:, None] * D + d[None, :], norm * scale + bias, valid)


def _norm(x: Tensor, w: Tensor, b: Tensor, index: Tensor, eps: float, *,
          live: Tensor | None = None) -> Tensor:
    d = x.shape[-1]
    group = x.shape[-2] if x.ndim > 2 else 1
    vectors = x.numel() // d
    src = x.view(-1, group, d)
    assert src.stride(-1) == 1 and (group == 1 or src.stride(-2) == d)
    assert w.is_contiguous() and b.is_contiguous() and index.is_contiguous()
    bd = triton.next_power_of_2(d)
    bm = max(1, 2048 // bd)
    y = x.new_empty(x.shape)
    with torch.cuda.device(x.device):
        _affine_norm[(triton.cdiv(vectors, bm),)](
            src, w, b, index, y, vectors, d, vectors // len(x), group, src.stride(0),
            eps, bm, bd, Live=live, num_warps=4,
            enable_fp_fusion=bool(torch.backends.cuda.matmul.allow_tf32))
    return y


def grouped_logits(params: dict[str, Tensor], cfg: HistoryPolicyConfig, eps: float,
                   layout: MergedLayout, slots: Sequence[int], fields: dict[str, Tensor],
                   state: Tensor, actions: Tensor, addon: Tensor | None, *,
                   prepare_grid=None, tiled_feedback: bool = False,
                   grouped_tiles: bool = False, shared_router=None, split_report: bool = False) -> Tensor:
    """Reuse the actor's router math, selecting the appropriate policy in each layer."""
    pad, rows = fields["row_pad"], fields["cand_row"]
    if not len(rows):
        return state.new_empty(0)
    state = state.flatten(0, 1).index_select(0, pad)
    row_slot = pad // layout.rows_per_slot
    offsets = torch.searchsorted(rows, torch.arange(len(pad) + 1, device=rows.device))
    tokens = cfg.candidate_router_slots
    plans = {(1, 16): _Projection(slots, layout.group_rows, state.device, 16),
             (tokens, 32): _Projection(slots, layout.group_rows, state.device, 32, repeat=tokens,
                                       wide_board=grouped_tiles)}
    cand = _Projection(slots, layout.group_cands, state.device, 128 if grouped_tiles else 64)
    if grouped_tiles:
        plans[0, 64] = _Projection(slots, layout.group_cands, state.device, 64)
    if prepare_grid is not None:
        plans.update({(r, 32): _Projection(slots, layout.group_rows, state.device, 32, repeat=r)
                      for r in (15, 60, 68)})
    return _grouped_body(params, cfg, eps, fields, state, actions, addon, row_slot,
                         offsets, plans, cand, prepare_grid, tiled_feedback,
                         shared_router=shared_router, split_report=split_report,
                         groups=(slots, layout.group_cands))


def _grouped_body(params, cfg, eps, fields, state, actions, addon, row_slot, offsets, plans,
                  cand, prepare_grid, tiled_feedback=False, score_terms=None,
                  readout=rank_readout, shared_router=None, *, fused_residual=False, live_norm=False,
                  split_report=False, groups=None):
    """Common FP32 computation for variable layouts and bounded CUDA graph replay."""
    rows = fields["cand_row"]
    cand_slot = row_slot.index_select(0, rows)
    # The final offset lives in the graph's input buffer. Its value changes
    # at every step without a host read, even for the same capture key.
    live = offsets[-1:] if live_norm else None
    tokens, width = cfg.candidate_router_slots, cfg.candidate_router_width
    row, board = plans[1, 16], plans[tokens, 32]
    exchange = None
    if cfg.grid_layers and prepare_grid is None:
        raise ValueError("grouped belief grid requires its history and rank inputs")
    if prepare_grid is not None:
        # Advisor reads, writes and history review share the board's eight-token plan.
        def grid_linear(x, name):
            w, b = params[name + "_w"], params[name + "_b"]
            repeat = x.numel() // (len(x) * x.shape[-1])
            plan = row if repeat == 1 else plans[repeat, 32]
            return plan(x, w.transpose(1, 2), b[:, 0])

        def grid_norm(x, name):
            return _norm(x.contiguous(), params[name + "_w"][:, 0], params[name + "_b"][:, 0],
                         row_slot, eps)

        state, ranks, exchange = prepare_grid(state, grid_linear, grid_norm)
        projected = grid_linear(ranks, "rr.proj")
        top, weights, has_cards = extract_cand_rank_weights(fields["cand"].float())
        context = readout(projected, rows, top, weights)
        normed = _norm(context, params["rr.norm_w"], params["rr.norm_b"], cand_slot, eps,
                       live=live)
        addon = params["rr.gate"][cand_slot] * normed * has_cards
    slope = cfg.negative_slope
    # The transposed action tower includes an irregular 397-feature input.
    # Keep its original inner tiling and use the wide plan only for the router.
    action = plans.get((0, 64), cand)
    for name in ("a0", "a1"):
        actions = action(actions, params[name + "_w"].transpose(1, 2), params[name + "_b"][:, 0], slope)

    def project(plan, x, name, activation=-1., **finish):
        matrix = name + ".weight"
        bias = params[name + ".bias"]
        if shared_router is not None and not shared_router.full:
            return plan(x, shared_router.table[matrix], bias, activation,
                        weight_slots=shared_router.index, **finish)
        return plan(x, params[matrix], bias, activation, **finish)

    def layer(prefix: str):
        def apply(name: str, x: Tensor) -> Tensor:
            key = prefix + name
            if name in ("board_ffn", "cand_ffn", "score_head"):
                if name == "cand_ffn" and precision.current().fp8_ffn:
                    def weights(i):
                        matrix = key + f".{i}.weight"
                        if shared_router is None or shared_router.full:
                            return params[matrix]
                        return shared_router.table[matrix].index_select(0, shared_router.index.long())
                    return precision.group_ffn(x, *groups, slope, weights(0), params[key + ".0.bias"],
                                               weights(2), params[key + ".2.bias"])
                proj = board if name == "board_ffn" else cand
                y = project(proj, x, key + ".0", slope)
                if name == "score_head":
                    w, b = params[key + ".2.weight"], params[key + ".2.bias"]
                    # One output per candidate. Keep the final dot product in FP32.
                    weights = w[:, 0].index_select(0, cand_slot)
                    if score_terms is not None:
                        # Graph replay finishes the dot using the real number of rows.
                        torch.mul(y, weights, out=score_terms)
                        return b.index_select(0, cand_slot)
                    score = (y * weights).sum(-1, keepdim=True)
                    return score + b.index_select(0, cand_slot)
                return project(proj, y, key + ".2")
            w = params.get(key + ".weight")
            if w is not None and w.ndim == 2:
                b = params[key + ".bias"]
                is_x = name.startswith("ln_x") or name in ("k_norm_x", "q_norm_x", "coda_norm")
                return _norm(x, w, b, cand_slot if is_x else row_slot, eps,
                             live=live if is_x else None)
            if name in ("board_in_proj", "state_to_cand"):
                return project(row, x, key)
            proj = cand if name.endswith("_x") or name == "cand_in_proj" else board
            return project(proj, x, key)
        return apply

    def step(t, *args, **kwargs):
        prefix = f"cr.rounds.{t}."
        apply = layer(prefix)
        if fused_residual:
            def finish(agg_x, start, gate):
                mid = project(cand, agg_x, prefix + "out_proj_x", residual=start)
                hidden = project(cand, apply("ln_x3", mid), prefix + "cand_ffn.0", slope)
                return project(cand, hidden, prefix + "cand_ffn.2",
                               residual=mid, start=start, gate=gate)
            kwargs["finish_candidates"] = finish
        return _round_forward(apply, *args, width=width, slots=tokens,
                              heads=cfg.candidate_router_heads, tiled_feedback=tiled_feedback,
                              split_report=split_report, **kwargs)

    gates = params["cr.g_x"]
    if not fused_residual:
        gates = gates.index_select(0, cand_slot)
    return _router_forward(
        layer("cr."), step, state, actions, rows, width=width, slots=tokens,
        heads=cfg.candidate_router_heads, rounds=cfg.candidate_router_rounds,
        g_b=params["cr.g_b"].index_select(0, row_slot).transpose(0, 1),
        g_x=gates.transpose(0, 1),
        offsets=offsets, use_triton=True, return_features=False, cand_addon=addon,
        exchange=exchange)
