"""15-rank structured private frontend and candidate rank readout (opt-in).

``--private-rank-layers L`` (> 0) replaces the private MLP ``HistoryActor.private``
with ``RankFieldPrivateEncoder``: the observation (after ``mask_public_obs``) is cut,
losslessly, into 16 drawers and an ``L``-layer Transformer runs over them. Plan:
docs/reports/rank-field-frontend-plan-2026-12-06.md.

Observation decomposition (``cpp/include/gd/encoder.h``; card id = rank * 4 + suit,
suits S, H, C, D with hearts = 1, small joker 52, big joker 53):

* 27 card planes of 54 (one value per card id) start at ``CARD_PLANE_STARTS``: own
  hand, unseen, 4 x played (each ">= 1 copy" then "== 2 copies"), trick top cards,
  3 x last action cards, 4 x tribute cards, 3 x known holdings. 1,458 dims.
* The other 391 dims (``GLOBAL_INDEX``) are the global drawer.

Drawers (tokens):

* ``r = 0..12`` (2..A, natural order), 138 dims each through one shared
  ``nat_in_proj``: the 27 planes x 4 suits (108, plane-major), 27 explicit wild
  bits (the hearts column of every plane, times ``is_round_level[r]``) and the 3
  level roles of the rank (round, own team, other team; ``obs[748:787]``).
* ``13`` small joker and ``14`` big joker, 27 dims each (card 52 / 53 of every
  plane), with their own projections ``bj_in_proj`` / ``rj_in_proj``.
* ``15`` global, 391 dims, ``global_in_proj``.

Every rank slot adds a sequence-order embedding ``seq_emb[r]`` and a power-order
embedding ``power_emb[power(r, level)]`` (``POWER_TABLE``, RULES.md 4: the level
rank is lifted above the ace); the global slot adds ``global_emb``. Each layer is
pre-LN attention with per-head QK LayerNorm, an explicit FP32 16 x 16 softmax (no
masked SDPA kernel) and two additive biases per head, both zero at init:
``B_seq[h, i, j]`` (no wrap-around) and ``B_power_rel[h, bucket]`` with
``bucket = power(i) - power(j) + 14`` for two rank slots and 29 when either is the
global slot (``POWER_REL_BUCKET``, gathered from the live parameter on every learner
forward so its gradient flows). Then a pre-LN feed-forward ``D -> 4D -> D``. The 16
output tokens (``out_norm``) are flattened into ``Linear(16 * D, state_width)`` +
``LayerNorm`` + activation: the private vector the decoder trunk reads. The 15
rank tokens are also returned for the candidate rank readout.

Candidate rank readout (``--candidate-rank-readout``, candidate router actors):
each candidate's cards give per-rank counts (``extract_cand_rank_weights``, at most
five distinct ranks in any play), so its router input gains
``gate * LayerNorm(sum_k w_k * proj(rank_token[top_k])) * has_cards``; a pass has
no cards and adds exactly zero.

``rank_field_stacked`` is the same encoder over ``SnapshotHeads``' per-identity
stacked weights (``rk.*`` tensors), for merged snapshot inference.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_activation import activate, activation_module, check_slope, module_slope

if TYPE_CHECKING:
    from train.history_shared_router import SharedRouter

OBS_DIM = 1849
CARD_IDS = 54
RANKS = 13
RANK_SLOTS = 15          # 13 natural ranks, small joker, big joker
TOKENS = 16              # rank slots plus the global drawer
GLOBAL_SLOT = 15
OBS_LEVELS = 748         # kObsLevels: 3 x 13 one-hot (round, own team, other team)
# kObsOwnHand, kObsUnseen, kObsPlayed x 4, kObsTrickTop, kObsLastAction x 3,
# kObsTribute x 4 (card part), kObsKnownHoldings x 3: 27 planes of 54 card ids.
CARD_PLANE_STARTS = (0, 54, 108, 162, 216, 270, 324, 378, 432, 486, 540, 594,
                     805, 859, 968, 1022, 1122, 1176, 1276, 1330,
                     1439, 1501, 1563, 1625, 1687, 1741, 1795)
PLANES = len(CARD_PLANE_STARTS)                       # 27
NAT_FEATURES = PLANES * 4 + PLANES + 3                # 138
JOKER_FEATURES = PLANES                               # 27
CARD_INDEX = np.asarray([start + card for start in CARD_PLANE_STARTS
                         for card in range(CARD_IDS)], np.int64)
GLOBAL_INDEX = np.setdiff1d(np.arange(OBS_DIM, dtype=np.int64), CARD_INDEX)
GLOBAL_FEATURES = len(GLOBAL_INDEX)                   # 391
POWER_REL_BUCKETS = 30                                # 0..28 rank-rank, 29 global
assert len(CARD_INDEX) == 1458 and len(np.unique(CARD_INDEX)) == 1458
assert GLOBAL_FEATURES == 391 and NAT_FEATURES == 138


def power(rank: int, level: int) -> int:
    """RULES.md 4 power order (``gd::power``): the level rank above the ace."""
    if rank >= RANKS:
        return rank
    if rank == level:
        return 12
    return rank if rank < level else rank - 1


POWER_TABLE = np.asarray([[power(r, level) for r in range(RANK_SLOTS)]
                          for level in range(RANKS)], np.int64)          # [13, 15]
POWER_REL_BUCKET = np.full((RANKS, TOKENS, TOKENS), POWER_REL_BUCKETS - 1, np.int64)
POWER_REL_BUCKET[:, :RANK_SLOTS, :RANK_SLOTS] = (POWER_TABLE[:, :, None]
                                                 - POWER_TABLE[:, None, :] + 14)


@lru_cache(maxsize=None)
def _tables(device: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(CARD_INDEX, GLOBAL_INDEX, POWER_TABLE, POWER_REL_BUCKET)`` on ``device``."""
    return tuple(torch.as_tensor(t, device=device) for t in
                 (CARD_INDEX, GLOBAL_INDEX, POWER_TABLE, POWER_REL_BUCKET))


def tables(device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _tables(str(torch.device(device)))


def round_level(obs: Tensor) -> Tensor:
    """``[n]`` int64 round level from the one-hot ``obs[:, 748:761]`` (no host sync)."""
    return obs[:, OBS_LEVELS:OBS_LEVELS + RANKS].argmax(dim=-1)


def card_planes(obs: Tensor, card_index: Tensor | None = None) -> Tensor:
    """``[n, 27, 54]`` card planes of float observations ``[n, 1849]``."""
    index = tables(obs.device)[0] if card_index is None else card_index
    return obs[:, index].view(len(obs), PLANES, CARD_IDS)


def rank_features(obs: Tensor, card_index: Tensor | None = None,
                  global_index: Tensor | None = None
                  ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(nat [n, 13, 138], bj [n, 27], rj [n, 27], glob [n, 391], level [n])``.

    Lossless: ``compose_obs`` rebuilds ``obs`` exactly from the card parts of
    ``nat``/``bj``/``rj`` and ``glob``."""
    n = len(obs)
    if card_index is None or global_index is None:
        card_index, global_index = tables(obs.device)[:2]
    planes = card_planes(obs, card_index)
    suits = planes[:, :, :RANKS * 4].reshape(n, PLANES, RANKS, 4).permute(0, 2, 1, 3)
    roles = obs[:, OBS_LEVELS:OBS_LEVELS + 3 * RANKS].reshape(n, 3, RANKS).transpose(1, 2)
    wild = suits[..., 1] * roles[..., :1]                         # hearts of the level rank
    nat = torch.cat((suits.reshape(n, RANKS, PLANES * 4), wild, roles), dim=-1)
    return (nat, planes[:, :, 52], planes[:, :, 53], obs[:, global_index],
            round_level(obs))


def compose_obs(nat: Tensor, bj: Tensor, rj: Tensor, glob: Tensor) -> Tensor:
    """Inverse of ``rank_features`` (its card and global parts): ``[n, 1849]``."""
    n = len(glob)
    suits = nat[:, :, :PLANES * 4].reshape(n, RANKS, PLANES, 4).permute(0, 2, 1, 3)
    planes = torch.cat((suits.reshape(n, PLANES, RANKS * 4), bj[..., None], rj[..., None]),
                       dim=-1)
    card_index, global_index = tables(glob.device)[:2]
    obs = glob.new_zeros((n, OBS_DIM))
    obs[:, card_index] = planes.reshape(n, -1)
    obs[:, global_index] = glob
    return obs


def attention_16(q: Tensor, k: Tensor, v: Tensor, bias: Tensor) -> Tensor:
    """Explicit FP32 softmax attention over the 16 drawers.

    ``q, k, v [n, heads, 16, depth]``, ``bias [n, heads, 16, 16]``; returns
    ``[n, 16, heads * depth]``. Never a masked SDPA kernel."""
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + bias.float()
    out = torch.matmul(F.softmax(scores, dim=-1), v.float()).to(v.dtype)
    return out.transpose(1, 2).reshape(len(q), TOKENS, -1)


class RankFieldLayer(nn.Module):
    """One pre-LN, QK-normalized 16 x 16 attention + feed-forward layer."""

    def __init__(self, width: int, heads: int, negative_slope: float = 0.0) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("rank field width must be divisible by heads")
        self.width, self.heads = width, heads
        self.depth = width // heads
        self.parallel_head_norm = False
        self.fast_head_grad = False
        self.fast_head_stats = False
        self.small_attention = False
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = nn.LayerNorm(self.depth)
        self.k_norm = nn.LayerNorm(self.depth)
        self.attn_out = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), activation_module(negative_slope, inplace=True),
                                 nn.Linear(4 * width, width))
        self.B_seq = nn.Parameter(torch.zeros(heads, TOKENS, TOKENS))
        self.B_power_rel = nn.Parameter(torch.zeros(heads, POWER_REL_BUCKETS))

    def bias(self, bucket: Tensor) -> Tensor:
        """``[n, heads, 16, 16]`` for per-row buckets ``[n, 16, 16]``, from the live
        parameters (gradients reach both tables)."""
        # A single index_select avoids a broadcasted multi-index scatter in backward.
        power = self.B_power_rel.index_select(1, bucket.flatten())
        return self.B_seq[None] + power.view(self.heads, *bucket.shape).transpose(0, 1)

    def bias_for_level(self, level: Tensor, power_rel_bucket: Tensor) -> Tensor:
        """Assemble the live bias once per round level, then gather decision rows."""
        table = self.B_seq[None] + self.B_power_rel[:, power_rel_bucket].transpose(0, 1)
        return table.index_select(0, level)

    def forward(self, x: Tensor, bucket: Tensor, *, level: Tensor | None = None) -> Tensor:
        n, heads, depth = len(x), self.heads, self.depth
        q, k, v = self.qkv(self.ln1(x)).view(n, TOKENS, 3, heads, depth).unbind(2)
        if self.parallel_head_norm or self.fast_head_grad or self.fast_head_stats:
            from train.history_parallel_norm import head_norm
            q = head_norm(self.q_norm, q, affine=self.parallel_head_norm,
                          input_grad=self.fast_head_grad, stats=self.fast_head_stats)
            k = head_norm(self.k_norm, k, affine=self.parallel_head_norm,
                          input_grad=self.fast_head_grad, stats=self.fast_head_stats)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
        bias = (self.bias_for_level(level, bucket)
                if level is not None and bucket.ndim == 3 and bucket.shape[0] == RANKS
                else self.bias(bucket))
        out = None
        if self.small_attention:
            from train.history_small_attention import small_attention
            out = small_attention(q, k, v, bias)
        if out is None:
            out = attention_16(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), bias)
        x = x + self.attn_out(out)
        return x + self.ffn(self.ln2(x))


class RankFieldPrivateEncoder(nn.Module):
    """``obs [n, 1849] -> (private [n, state_width], rank_tokens [n, 15, width])``."""

    def __init__(self, state_width: int, width: int = 192, layers: int = 4, heads: int = 8,
                 negative_slope: float = 0.0) -> None:
        super().__init__()
        if min(state_width, width, layers, heads) <= 0 or width % heads:
            raise ValueError("rank field sizes must be positive and width divisible by heads")
        self.state_width, self.width, self.heads = state_width, width, heads
        self.num_layers = layers
        self.negative_slope = check_slope(negative_slope)
        self.nat_in_proj = nn.Linear(NAT_FEATURES, width)
        self.bj_in_proj = nn.Linear(JOKER_FEATURES, width)
        self.rj_in_proj = nn.Linear(JOKER_FEATURES, width)
        self.global_in_proj = nn.Linear(GLOBAL_FEATURES, width)
        self.seq_emb = nn.Parameter(torch.randn(RANK_SLOTS, width) * 0.02)
        self.power_emb = nn.Embedding(RANK_SLOTS, width)
        nn.init.normal_(self.power_emb.weight, std=0.02)
        self.global_emb = nn.Parameter(torch.randn(width) * 0.02)
        self.layers = nn.ModuleList([RankFieldLayer(width, heads, negative_slope)
                                     for _ in range(layers)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(TOKENS * width, state_width)
        self.out_ln = nn.LayerNorm(state_width)
        card_index, global_index, power_table, rel_bucket = (
            torch.as_tensor(t) for t in (CARD_INDEX, GLOBAL_INDEX, POWER_TABLE, POWER_REL_BUCKET))
        # Constant index tables: never saved, so checkpoints carry weights only.
        self.register_buffer("card_index", card_index, persistent=False)
        self.register_buffer("global_index", global_index, persistent=False)
        self.register_buffer("power_table", power_table, persistent=False)
        self.register_buffer("power_rel_bucket", rel_bucket, persistent=False)

    def tokens_in(self, obs: Tensor, *,
                  precomputed: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
                  ) -> tuple[Tensor, Tensor]:
        """Initial drawer tokens ``[n, 16, width]`` and the round level ``[n]``.

        ``precomputed``, if supplied, is ``rank_features(obs)`` for this observation.
        """
        if precomputed is None:
            precomputed = rank_features(obs, self.card_index, self.global_index)
        nat, bj, rj, glob, level = precomputed
        x = torch.cat((self.nat_in_proj(nat), self.bj_in_proj(bj)[:, None],
                       self.rj_in_proj(rj)[:, None], self.global_in_proj(glob)[:, None]), dim=1)
        ranks = self.seq_emb[None] + self.power_emb(self.power_table[level])
        position = torch.cat((ranks, self.global_emb.expand(len(obs), 1, -1)), dim=1)
        return x + position, level

    def forward(self, obs: Tensor, *,
                precomputed: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
                ) -> tuple[Tensor, Tensor]:
        x, level = self.tokens_in(obs, precomputed=precomputed)
        for layer in self.layers:
            x = layer(x, self.power_rel_bucket, level=level)
        tokens = self.out_norm(x)
        private = activate(self.out_ln(self.out_proj(tokens.reshape(len(obs), -1))),
                           self.negative_slope)
        return private, tokens[:, :RANK_SLOTS]


# ---- candidate rank readout -----------------------------------------------------------

def extract_cand_rank_weights(cand: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(top_idx [C, 5] int64, w [C, 5], has_cards [C, 1])`` of candidates ``[C, 154]``.

    Per-rank card counts of each candidate (``kActCards1 + kActCards2``: 4 suits
    for ranks 0..12, cards 52 and 53 for slots 13 and 14); its five largest and
    their shares. No play uses more than five distinct ranks (a straight or
    straight flush), so the top five hold every card. ``has_cards`` is 0 for a
    pass (no cards) and 1 otherwise."""
    counts = cand[:, :CARD_IDS].float() + cand[:, CARD_IDS:2 * CARD_IDS].float()
    rank_cnt = torch.cat((counts[:, :RANKS * 4].reshape(-1, RANKS, 4).sum(-1),
                          counts[:, 52:54]), dim=-1)                    # [C, 15] float32
    top_cnt, top_idx = rank_cnt.topk(5, dim=-1)
    total = top_cnt.sum(dim=-1, keepdim=True)
    has_cards = (total > 0).to(top_cnt.dtype)
    return top_idx, top_cnt / total.clamp_min(1.0), has_cards


def candidate_rank_addon(rank_proj: Tensor, rows: Tensor, cand: Tensor,
                         norm: Callable[[Tensor], Tensor], gate: Tensor) -> Tensor:
    """``[C, router_width]`` router input addon of every candidate.

    ``rank_proj [n, 15, router_width]`` is ``cand_rank_proj(rank_tokens)`` of the
    decisions, ``rows [C]`` each candidate's decision. The ``has_cards`` mask comes
    after the LayerNorm, so a pass adds exactly zero whatever the norm's bias."""
    top_idx, w, has_cards = extract_cand_rank_weights(cand)
    index = rows[:, None] * rank_proj.shape[1] + top_idx
    dtype = torch.promote_types(rank_proj.dtype, w.dtype)
    context = F.embedding_bag(
        index, rank_proj.flatten(0, 1).to(dtype), per_sample_weights=w.to(dtype), mode="sum"
    )
    return gate * norm(context) * has_cards


# ---- validation and the stacked (SnapshotHeads) forward ------------------------------

def validate_rank_encoder(encoder: nn.Module, *, state_width: int, width: int, layers: int,
                          heads: int, negative_slope: float, eps: float) -> None:
    """Refuse modules ``rank_field_stacked`` does not reproduce exactly."""
    def require(valid: bool, what: str) -> None:
        if not valid:
            raise ValueError(f"merged snapshot inference requires the standard rank field "
                             f"encoder: {what}")

    def linear(mod, in_dim: int, out_dim: int) -> None:
        require(type(mod) is nn.Linear and mod.bias is not None
                and (mod.in_features, mod.out_features) == (in_dim, out_dim), "linear")

    def norm(mod, dim: int) -> None:
        require(type(mod) is nn.LayerNorm and mod.elementwise_affine and mod.bias is not None
                and mod.normalized_shape == (dim,) and mod.eps == eps, "LayerNorm/eps")

    require(type(encoder) is RankFieldPrivateEncoder, "module type")
    require((encoder.state_width, encoder.width, encoder.num_layers, encoder.heads,
             encoder.negative_slope) == (state_width, width, layers, heads, negative_slope),
            "configuration")
    linear(encoder.nat_in_proj, NAT_FEATURES, width)
    linear(encoder.bj_in_proj, JOKER_FEATURES, width)
    linear(encoder.rj_in_proj, JOKER_FEATURES, width)
    linear(encoder.global_in_proj, GLOBAL_FEATURES, width)
    require(encoder.seq_emb.shape == (RANK_SLOTS, width)
            and encoder.global_emb.shape == (width,)
            and type(encoder.power_emb) is nn.Embedding
            and encoder.power_emb.weight.shape == (RANK_SLOTS, width), "embeddings")
    require(len(encoder.layers) == layers, "layer count")
    depth = width // heads
    for layer in encoder.layers:
        require(type(layer) is RankFieldLayer and (layer.width, layer.heads) == (width, heads),
                "layer type")
        norm(layer.ln1, width)
        norm(layer.ln2, width)
        norm(layer.q_norm, depth)
        norm(layer.k_norm, depth)
        linear(layer.qkv, width, 3 * width)
        linear(layer.attn_out, width, width)
        require(type(layer.ffn) is nn.Sequential and len(layer.ffn) == 3
                and module_slope(layer.ffn[1]) == negative_slope, "feed-forward")
        linear(layer.ffn[0], width, 4 * width)
        linear(layer.ffn[2], 4 * width, width)
        require(layer.B_seq.shape == (heads, TOKENS, TOKENS)
                and layer.B_power_rel.shape == (heads, POWER_REL_BUCKETS), "bias tables")
    norm(encoder.out_norm, width)
    linear(encoder.out_proj, TOKENS * width, state_width)
    norm(encoder.out_ln, state_width)
    require(all(p.dtype == torch.float32 for p in encoder.parameters()), "FP32 parameters")


def rank_encoder_values(encoder: RankFieldPrivateEncoder) -> dict[str, Tensor]:
    """One identity's encoder in the stacked layout (``rk.`` names): Linear weights
    ``[in, out]``, biases and norm weights ``[1, out]``, and each layer's two bias
    tables pre-assembled per round level, ``[13, heads, 16, 16]`` (written once per
    slot; the learner always gathers them from the live parameters)."""
    linear = lambda m, name: {f"rk.{name}_w": m.weight.t(), f"rk.{name}_b": m.bias[None]}
    norm = lambda m, name: {f"rk.{name}_w": m.weight[None], f"rk.{name}_b": m.bias[None]}
    values = {**linear(encoder.nat_in_proj, "nat"), **linear(encoder.bj_in_proj, "bj"),
              **linear(encoder.rj_in_proj, "rj"), **linear(encoder.global_in_proj, "glob"),
              "rk.seq_emb": encoder.seq_emb, "rk.power_emb": encoder.power_emb.weight,
              "rk.global_emb": encoder.global_emb[None],
              **norm(encoder.out_norm, "on"), **linear(encoder.out_proj, "op"),
              **norm(encoder.out_ln, "ol")}
    bucket = encoder.power_rel_bucket
    for index, layer in enumerate(encoder.layers):
        values.update({**norm(layer.ln1, f"{index}_ln1"), **linear(layer.qkv, f"{index}_qkv"),
                       **norm(layer.q_norm, f"{index}_qn"), **norm(layer.k_norm, f"{index}_kn"),
                       **linear(layer.attn_out, f"{index}_ao"), **norm(layer.ln2, f"{index}_ln2"),
                       **linear(layer.ffn[0], f"{index}_f0"), **linear(layer.ffn[2], f"{index}_f1"),
                       f"rk.{index}_bias": (layer.B_seq[None]
                                            + layer.B_power_rel[:, bucket].transpose(0, 1))})
    return values


def rank_field_stacked(tensors: dict[str, Tensor], obs: Tensor, slots: int, rows: int, *,
                       layers: int, heads: int, slope: float, eps: float,
                       groups: tuple[Tensor, Sequence[int], list[tuple[int, int]]] | None = None,
                       shared_router: SharedRouter | None = None
                       ) -> tuple[Tensor, Tensor]:
    """Rank-field encoding over stacked per-identity weights.

    By default each slot owns a padded block of rows. With groups each real
    decision has its own leading index and one row. Both paths use the same
    attention, power order, relative bias, and final readout.
    """
    n = len(obs)
    if groups is None:
        S, M = slots, rows
        slot = torch.arange(S, device=obs.device).repeat_interleave(M)

        def lin(x: Tensor, name: str) -> Tensor:
            key = f"rk.{name}_w"
            w = (shared_router.dense_weight(key, S) if shared_router is not None and key in shared_router.table
                 else tensors[key][:S])
            return torch.baddbmm(tensors[f"rk.{name}_b"][:S], x, w)

        def norm(x: Tensor, name: str) -> Tensor:
            return torch.addcmul(tensors[f"rk.{name}_b"][:S],
                                 F.layer_norm(x, (x.shape[-1],), eps=eps), tensors[f"rk.{name}_w"][:S])
    else:
        from train.history_grouped_router import _Projection, _norm

        S, M = n, 1
        slot, owners, bounds = groups
        plans = {r: _Projection(owners, bounds, obs.device, 16 if r == 1 else 32, repeat=r)
                 for r in (1, RANKS, TOKENS)}

        def lin(x: Tensor, name: str) -> Tensor:
            key, bias = f"rk.{name}_w", tensors[f"rk.{name}_b"][:, 0]
            if shared_router is not None and key in shared_router.table:
                return shared_router.project_head(plans[x.shape[1]], key, x, bias)
            return plans[x.shape[1]](x, tensors[key].transpose(1, 2), bias)

        def norm(x: Tensor, name: str) -> Tensor:
            return _norm(x.contiguous(), tensors[f"rk.{name}_w"], tensors[f"rk.{name}_b"], slot, eps)

    return _stacked_body(tensors, obs, S, M, slot, lin, norm, layers, heads, slope)


def _stacked_body(tensors: dict[str, Tensor], obs: Tensor, S: int, M: int, slot: Tensor,
                  lin: Callable, norm: Callable, layers: int, heads: int,
                  slope: float) -> tuple[Tensor, Tensor]:
    """Shared rank attention and readout, independent of slot packing."""
    n = len(obs)
    nat, bj, rj, glob, level = rank_features(obs)
    width = tensors["rk.seq_emb"].shape[-1]
    depth = width // heads
    x = torch.cat((lin(nat.reshape(S, M * RANKS, -1), "nat").view(n, RANKS, width),
                   lin(bj.view(S, M, -1), "bj").view(n, 1, width),
                   lin(rj.view(S, M, -1), "rj").view(n, 1, width),
                   lin(glob.view(S, M, -1), "glob").view(n, 1, width)), dim=1)
    power_id = tables(obs.device)[2][level]
    ranks = (tensors["rk.seq_emb"].index_select(0, slot)
             + tensors["rk.power_emb"][slot[:, None], power_id])
    glob_pos = tensors["rk.global_emb"].index_select(0, slot)
    x = x + torch.cat((ranks, glob_pos), dim=1)
    for index in range(layers):
        h = norm(x.view(S, M * TOKENS, width), f"{index}_ln1")
        q, k, v = lin(h, f"{index}_qkv").view(n, TOKENS, 3, heads, depth).unbind(2)
        q = norm(q.reshape(S, M * TOKENS * heads, depth), f"{index}_qn")
        k = norm(k.reshape(S, M * TOKENS * heads, depth), f"{index}_kn")
        q = q.view(n, TOKENS, heads, depth).transpose(1, 2)
        k = k.view(n, TOKENS, heads, depth).transpose(1, 2)
        v = v.transpose(1, 2)
        bias = tensors[f"rk.{index}_bias"][slot, level]                   # [n, heads, 16, 16]
        out = attention_16(q, k, v, bias)
        x = x + lin(out.reshape(S, M * TOKENS, width), f"{index}_ao").view(n, TOKENS, width)
        h = norm(x.view(S, M * TOKENS, width), f"{index}_ln2")
        h = activate(lin(h, f"{index}_f0"), slope)
        x = x + lin(h, f"{index}_f1").view(n, TOKENS, width)
    tokens = norm(x.view(S, M * TOKENS, width), "on").view(S, M, TOKENS, width)
    private = activate(norm(lin(tokens.reshape(S, M, TOKENS * width), "op"), "ol"), slope)
    return private, tokens[:, :, :RANK_SLOTS]
