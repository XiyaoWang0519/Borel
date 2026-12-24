"""Multi-layer relative-position private cross-attention decoder and obs masking.

Implements the sequence-decoder architecture components:
- ``OBS_KEEP_SLICES`` and ``mask_public_obs`` for device-only public
  observation masking without CUDA host synchronizations.
- ``compute_stream_pos_arrays``, ``extract_stream_pos``, and
  ``infer_decision_rounds`` for 1-based stream event seat/round metadata
  (0 reserved for BOS and padding).
- ``PrivateDecoderLayer`` and ``PrivateCrossDecoder`` for Pre-LN multi-layer
  cross-attention with query-conditioned relative seat/round/step attention
  biases, optional multi-slot queries, and FP32-equivalent dispatch across
  per-match, batched-private, wide-projection, and batched-match layouts.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.config.architecture import PRIVATE_OBS_MODES as PRIVATE_OBS_MODES
from train.history_activation import activate, activation_module, check_slope
from train.history_attention import private_sdpa

CARD_COUNTER_OBS_KEEP_SLICES = ((0, 216), (648, 968), (1430, 1439))
# card_counter plus this round's public tribute exchanges and the tribute cards
# publicly known to still be in a seat's hand (kObsTribute, kObsKnownHoldings).
CARD_COUNTER_TRIBUTE_OBS_KEEP_SLICES = ((0, 216), (648, 968), (1430, 1849))
OBS_KEEP_SLICES = {"card_counter": CARD_COUNTER_OBS_KEEP_SLICES,
                   "card_counter_tribute": CARD_COUNTER_TRIBUTE_OBS_KEEP_SLICES}
REL_SEAT_BUCKETS = 5
REL_STEP_EXACT = 32
REL_STEP_BUCKETS = 39
# Round-summary decoders (``round_summary_tokens > 0``) add one dedicated step
# bucket, index ``REL_STEP_BUCKETS``, for the summary tokens of finished rounds.
SUMMARY_STEP_BUCKET = REL_STEP_BUCKETS
# In that mode ``pos_round`` stores the true 1-based round number (``round + 1``,
# at most ``POS_ROUND_LIMIT``) instead of a value clipped to ``max_rounds``.
POS_ROUND_LIMIT = 254
MAX_SUMMARY_ROUND = POS_ROUND_LIMIT - 1


def private_obs_keep_mask(
    obs_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    mode: str = "card_counter",
) -> Tensor:
    """Return a ``[1, obs_dim]`` tensor with ``1.0`` on kept dims for ``mode`` and ``0.0`` elsewhere."""
    if obs_dim < 0:
        raise ValueError("obs_dim must be non-negative")
    if mode not in PRIVATE_OBS_MODES:
        raise ValueError(f"private_obs_mode must be one of {PRIVATE_OBS_MODES}, got {mode!r}")
    if mode == "full":
        return torch.ones((1, obs_dim), device=device, dtype=dtype)
    slices = OBS_KEEP_SLICES[mode]
    mask = torch.zeros((1, obs_dim), device=device, dtype=dtype)
    for start, end in slices:
        lo = max(0, min(start, obs_dim))
        hi = max(0, min(end, obs_dim))
        if hi > lo:
            mask[:, lo:hi] = 1.0
    return mask


def mask_public_obs(obs: Tensor, mode: str) -> Tensor:
    """The observation as FP32 with every dim outside ``mode``'s kept slices zeroed
    (``mode`` "full": unchanged). Device tensor operations only, no host sync.

    Masked actors always mask: the observation-mask warmup that applied the mask
    to a hashed fraction of rows was removed on December 9, 2026."""
    x = obs.float()
    if mode == "full":
        return x
    return x * private_obs_keep_mask(x.shape[1], x.device, x.dtype, mode=mode)


def compute_stream_pos_arrays(
    tokens: np.ndarray,
    rounds: np.ndarray,
    max_rounds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos_seat_events, pos_round_events)`` as ``uint8 [K]`` arrays.

    Values are 1-based (``1..4`` for seat, ``1..max_rounds`` for round) so ``0``
    remains reserved for BOS and padding. ``max_rounds`` is the clip bound: a
    round-summary actor passes ``POS_ROUND_LIMIT`` to keep the true round.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    tokens_arr = np.asarray(tokens)
    rounds_arr = np.asarray(rounds)
    if len(tokens_arr) != len(rounds_arr):
        raise ValueError("tokens and rounds must have the same length")
    if len(tokens_arr) == 0:
        empty = np.zeros(0, dtype=np.uint8)
        return empty, empty.copy()
    pos_seat = (tokens_arr[:, :4].argmax(axis=1) + 1).astype(np.uint8)
    pos_round = (np.clip(rounds_arr, 0, max_rounds - 1) + 1).astype(np.uint8)
    return pos_seat, pos_round


def extract_stream_pos(
    streams: Any,
    encoded_len: int,
    max_rounds: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Return ``(pos_seat, pos_round)`` as ``int64 [B, encoded_len]`` on ``device``.

    Position ``0`` (BOS) and padding positions ``s > length`` are ``0``; valid
    event positions ``1 <= s <= length`` hold ``1..4`` and ``1..max_rounds``.
    """
    if encoded_len < 0 or max_rounds < 1:
        raise ValueError("encoded_len must be non-negative and max_rounds positive")
    cached_seat = getattr(streams, "pos_seat", None)
    cached_round = getattr(streams, "pos_round", None)
    if cached_seat is not None and cached_round is not None:
        pos_seat = cached_seat.to(device=device, dtype=torch.long)
        pos_round = cached_round.to(device=device, dtype=torch.long)
        if pos_seat.shape[1] >= encoded_len:
            return pos_seat[:, :encoded_len], pos_round[:, :encoded_len]
        pad = encoded_len - pos_seat.shape[1]
        return F.pad(pos_seat, (0, pad), value=0), F.pad(pos_round, (0, pad), value=0)

    tokens = streams.tokens.to(device=device)
    rounds = streams.rounds.to(device=device)
    lengths = streams.lengths.to(device=device, dtype=torch.long)
    batch_size, raw_len = tokens.shape[0], tokens.shape[1]
    pos_seat = torch.zeros((batch_size, encoded_len), device=device, dtype=torch.long)
    pos_round = torch.zeros((batch_size, encoded_len), device=device, dtype=torch.long)
    avail = min(raw_len, max(encoded_len - 1, 0))
    if batch_size > 0 and avail > 0:
        valid = (
            torch.arange(1, avail + 1, device=device, dtype=torch.long)[None, :]
            <= lengths[:, None]
        )
        ev_seat = tokens[:, :avail, :4].argmax(dim=-1).to(torch.long) + 1
        ev_round = rounds[:, :avail].to(torch.long).clamp(0, max_rounds - 1) + 1
        pos_seat[:, 1 : 1 + avail] = torch.where(valid, ev_seat, 0)
        pos_round[:, 1 : 1 + avail] = torch.where(valid, ev_round, 0)
    return pos_seat, pos_round


def infer_decision_rounds(
    round_index: Tensor | None,
    pos_round: Tensor,
    match_index: Tensor,
    prefix: Tensor,
) -> Tensor:
    """Return 0-based ``int64 [n]`` decision rounds, inferring from ``pos_round`` if None."""
    if round_index is not None:
        return round_index.to(device=prefix.device, dtype=torch.long)
    if len(match_index) == 0 or pos_round.shape[1] == 0:
        return torch.zeros(len(match_index), device=prefix.device, dtype=torch.long)
    max_pos = max(pos_round.shape[1] - 1, 0)
    m_idx = match_index.to(device=pos_round.device, dtype=torch.long)
    clamped_prefix = prefix.to(device=pos_round.device, dtype=torch.long).clamp(min=0, max=max_pos)
    r = pos_round[m_idx, clamped_prefix].to(torch.long)
    return torch.where(r > 0, r - 1, torch.zeros_like(r))


def _wide_project(layer: nn.Linear, value: Tensor) -> Tensor:
    return layer(value)


def _project_independent(layer: nn.Linear, value: Tensor) -> Tensor:
    """Batch independent per-decision linear ops without widening the GEMM row count."""
    if len(value) == 0:
        return layer(value)
    if value.device.type == "cuda":
        return torch.cat([layer(value[i : i + 1]) for i in range(len(value))], dim=0)
    weights = layer.weight.t()[None].expand(len(value), -1, -1)
    return torch.baddbmm(layer.bias[None, None], value, weights)


@lru_cache(maxsize=None)
def _step_buckets(device: torch.device) -> Tensor:
    """Exact offsets below 32, then one bucket per doubling up to 1024."""
    return torch.tensor([d + 1 if d < REL_STEP_EXACT else
                         REL_STEP_EXACT + (d // REL_STEP_EXACT).bit_length()
                         for d in range(1025)], dtype=torch.long, device=device)


def _compute_rel_buckets(
    pos_seat: Tensor,
    pos_round: Tensor,
    prefix: Tensor,
    seat: Tensor,
    my_round: Tensor,
    max_rounds: int,
    summary: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute ``(allowed, seat_bucket, round_bucket, step_bucket)`` via broadcasting.

    ``pos_seat`` / ``pos_round`` have trailing dim ``S``; ``prefix`` / ``seat`` /
    ``my_round`` have trailing dim ``1``.

    ``summary`` (round-summary decoders): ``pos_round`` is the true 1-based round
    and ``my_round`` the true 0-based decision round, so a valid position with
    ``pos_round <= my_round`` is the summary of an earlier round and takes the
    dedicated step bucket; the current round's raw events (``pos_round ==
    my_round + 1``) and BOS (not ``valid_event``) are unchanged.
    """
    seq_len = pos_seat.shape[-1]
    positions = torch.arange(seq_len, device=pos_seat.device, dtype=torch.long)
    allowed = positions <= prefix
    valid_event = (positions > 0) & allowed & (pos_seat > 0)

    seat_bucket = torch.where(valid_event, ((pos_seat - 1 - seat) % 4) + 1, 0)
    round_bucket = torch.where(
        valid_event,
        (my_round - (pos_round - 1)).clamp(0, max_rounds - 1) + 1,
        0,
    )
    table = _step_buckets(prefix.device)
    raw_step = table[(prefix - positions).clamp(0, len(table) - 1)]
    step_bucket = torch.where(valid_event, raw_step, 0)
    if summary:
        is_summary = valid_event & (pos_round <= my_round)
        step_bucket = torch.where(is_summary, SUMMARY_STEP_BUCKET, step_bucket)
    return allowed, seat_bucket, round_bucket, step_bucket


def _bias_indices(allowed: Tensor, seat: Tensor, round_: Tensor, step: Tensor,
                  heads: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The same visibility mask and gather indices serve every decoder layer."""
    return (~allowed.unsqueeze(1), seat.unsqueeze(1).expand(-1, heads, -1, -1),
            round_.unsqueeze(1).expand(-1, heads, -1, -1),
            step.unsqueeze(1).expand(-1, heads, -1, -1))


def _gather_attn_bias(rel_seat: Tensor, rel_round: Tensor, rel_step: Tensor,
                      indices: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
    """Gather query-conditioned relative biases into float32 [B, heads, Q_rows, S]."""
    blocked, sb, rb, tb = indices
    bias = (
        rel_seat.gather(-1, sb)
        + rel_round.gather(-1, rb)
        + rel_step.gather(-1, tb)
    ).to(torch.float32)
    return bias.masked_fill_(blocked, float("-inf"))


def _scatter_slots(values: tuple[Tensor, ...], batches: int, slots: int,
                   index: Tensor) -> tuple[Tensor, ...]:
    """Pack the query and its three biases into one scatter per decoder layer."""
    _, queries, heads, _ = values[0].shape
    packed = torch.cat(values, dim=-1)
    width = packed.shape[-1]
    padded = packed.new_zeros(batches * slots, queries, heads, width)
    padded.index_copy_(0, index, packed)
    fields = padded.view(batches, slots * queries, heads, width).transpose(1, 2)
    q, rs, rr, rt = fields.split([v.shape[-1] for v in values], dim=-1)
    # Bias widths need not align with SDPA's CUDA vector loads.
    return q.contiguous(), rs, rr, rt


class PrivateDecoderLayer(nn.Module):
    """Pre-LN cross-attention with relative seat/round/step bias + Pre-LN ReLU FFN."""

    def __init__(self, width: int, heads: int, max_rounds: int,
                 negative_slope: float = 0.0, step_buckets: int = REL_STEP_BUCKETS) -> None:
        super().__init__()
        self.negative_slope = check_slope(negative_slope)
        self.width = width
        self.heads = heads
        self.depth = width // heads
        self.max_rounds = max_rounds
        self.step_buckets = step_buckets
        self.q_ln = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, 2 * width)
        self.q_norm = nn.LayerNorm(self.depth)
        self.k_norm = nn.LayerNorm(self.depth)
        self.rel_seat_proj = nn.Linear(width, heads * REL_SEAT_BUCKETS)
        self.rel_round_proj = nn.Linear(width, heads * (max_rounds + 1))
        self.rel_step_proj = nn.Linear(width, heads * step_buckets)
        self._query_widths = (width, self.rel_seat_proj.out_features,
                              self.rel_round_proj.out_features, self.rel_step_proj.out_features)
        self.out_proj = nn.Linear(width, width)
        self.ffn_ln = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 4),
            activation_module(self.negative_slope),
            nn.Linear(width * 4, width),
        )

    def project_kv(self, encoded: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(k, v)`` of shape ``[B, heads, S, depth]`` from ``encoded``."""
        batches, seq_len, _ = encoded.shape
        keys, values = self.kv_proj(encoded).chunk(2, dim=-1)
        k = self.k_norm(keys.view(batches, seq_len, self.heads, self.depth)).transpose(1, 2)
        v = values.view(batches, seq_len, self.heads, self.depth).transpose(1, 2)
        return k, v

    def combined_query_projection(self) -> tuple[Tensor, Tensor]:
        """Pack queries and their relative biases for this forward only."""
        layers = self.q_proj, self.rel_seat_proj, self.rel_round_proj, self.rel_step_proj
        return (torch.cat([layer.weight for layer in layers]),
                torch.cat([layer.bias for layer in layers]))

    def project_queries(
        self,
        z: Tensor,
        project: Callable[[nn.Linear, Tensor], Tensor],
        combined: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project ``z [n, K, width]`` into normalized queries and relative bias tables."""
        n, k_slots, _ = z.shape
        q_in = self.q_ln(z)
        if project is _wide_project:
            weight, bias = self.combined_query_projection() if combined is None else combined
            projections = F.linear(q_in, weight, bias).split(self._query_widths, dim=-1)
        else:
            layers = self.q_proj, self.rel_seat_proj, self.rel_round_proj, self.rel_step_proj
            projections = [project(layer, q_in) for layer in layers]
        q, rel_seat, rel_round, rel_step = [
            x.view(n, k_slots, self.heads, width // self.heads)
            for x, width in zip(projections, self._query_widths)]
        q = self.q_norm(q)
        return q, rel_seat, rel_round, rel_step

    def finish_layer(
        self,
        z: Tensor,
        attended: Tensor,
        project: Callable[[nn.Linear, Tensor], Tensor],
    ) -> Tensor:
        """Apply attention residual projection and Pre-LN ReLU FFN residual."""
        z = z + project(self.out_proj, attended)
        hidden = self.ffn_ln(z)
        ffn_hidden = activate(project(self.ffn[0], hidden), self.negative_slope)
        return z + project(self.ffn[2], ffn_hidden)


class PrivateCrossDecoder(nn.Module):
    """Multi-layer causal cross-attention decoder over the encoded public stream."""

    def __init__(
        self,
        width: int,
        heads: int,
        layers: int,
        max_rounds: int = 16,
        query_slots: int = 1,
        negative_slope: float = 0.0,
        summary_bucket: bool = False,
    ) -> None:
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads != 0:
            raise ValueError("width and heads must be positive with width divisible by heads")
        if layers < 1 or max_rounds < 1 or query_slots < 1:
            raise ValueError("layers, max_rounds, and query_slots must be at least 1")
        self.width = width
        self.heads = heads
        self.depth = width // heads
        self.max_rounds = max_rounds
        self.query_slots = query_slots
        # Round-summary actors: one extra step bucket for finished-round summaries.
        self.summary_bucket = bool(summary_bucket)
        step_buckets = REL_STEP_BUCKETS + int(self.summary_bucket)

        self.reader_bias = nn.Parameter(torch.zeros(width))
        self.query_round = nn.Embedding(max_rounds, width)
        nn.init.zeros_(self.query_round.weight)
        if query_slots > 1:
            self.slot_embeddings = nn.Parameter(torch.randn(query_slots, width) * 0.02)
            self.slot_proj = nn.Linear(query_slots * width, width)
        else:
            self.slot_embeddings = None
            self.slot_proj = None
        self.layers = nn.ModuleList(
            [PrivateDecoderLayer(width, heads, max_rounds, negative_slope, step_buckets)
             for _ in range(layers)]
        )

    def reset_for_migration(
        self,
        reader_bias: Tensor,
        residual_scale: float = 0.02,
    ) -> None:
        """Initialize migration state near identity around ``attention_norm(query + r_bar)``."""
        if reader_bias.shape != self.reader_bias.shape:
            raise ValueError(
                f"reader_bias must have shape {tuple(self.reader_bias.shape)}, "
                f"got {tuple(reader_bias.shape)}"
            )
        with torch.no_grad():
            self.reader_bias.copy_(
                reader_bias.to(device=self.reader_bias.device, dtype=self.reader_bias.dtype)
            )
            self.query_round.weight.zero_()
            for layer in self.layers:
                layer.out_proj.weight.mul_(residual_scale)
                layer.out_proj.bias.zero_()
                layer.ffn[2].weight.mul_(residual_scale)
                layer.ffn[2].bias.zero_()
            if self.slot_proj is not None:
                nn.init.normal_(self.slot_proj.weight, std=residual_scale)
                self.slot_proj.bias.zero_()

    def forward(
        self,
        query: Tensor,
        attention_norm: nn.LayerNorm,
        encoded: Tensor,
        pos_seat: Tensor,
        pos_round: Tensor,
        match_index: Tensor,
        prefix: Tensor,
        seat: Tensor,
        round_index: Tensor,
        *,
        one_decision_per_stream: bool = False,
        batched_private_attention: bool = False,
        wide_private_projection: bool = False,
        batched_match_attention: bool = False,
        rank: Tensor | None = None,
        slots: int = 0,
        cached_kv: Tensor | None = None,
    ) -> Tensor:
        """Decode ``[n, width]`` decision states from ``encoded [B, S, width]``."""
        if encoded.ndim != 3 or encoded.shape[2] != self.width:
            raise ValueError(f"encoded must have shape [B, S, {self.width}]")
        n = len(query)
        raw_round = round_index.to(device=query.device, dtype=torch.long)
        my_round = raw_round.clamp(0, self.max_rounds - 1)
        base = attention_norm(query + self.reader_bias) + self.query_round(my_round)
        if self.summary_bucket:
            # The summary test compares true round numbers (see _compute_rel_buckets);
            # the query embedding above keeps the clamped one.
            my_round = raw_round.clamp(0, MAX_SUMMARY_ROUND)
        if n == 0:
            if self.slot_proj is None:
                return base
            return base + self.slot_proj(query.new_zeros(0, self.query_slots * self.width))

        batches, seq_len, _ = encoded.shape
        if cached_kv is not None:
            if torch.is_grad_enabled():
                raise ValueError("cached decoder K/V is for frozen rollout inference only")
            if cached_kv.shape != (len(self.layers), 2, batches, self.heads, seq_len, self.depth):
                raise ValueError("cached decoder K/V dimensions do not match the encoded streams")
        if batches == 0 or seq_len == 0:
            raise ValueError("encoded must have non-zero batch and sequence length when n > 0")

        match_index = match_index.to(device=query.device, dtype=torch.long)
        prefix = prefix.to(device=query.device, dtype=torch.long)
        seat = seat.to(device=query.device, dtype=torch.long)
        pos_seat_l = pos_seat.to(device=encoded.device, dtype=torch.long)
        pos_round_l = pos_round.to(device=encoded.device, dtype=torch.long)

        if self.slot_embeddings is None:
            z0 = base[:, None, :]
        else:
            z0 = base[:, None, :] + self.slot_embeddings[None, :, :]
        z = z0

        if batched_private_attention and one_decision_per_stream and n > 1:
            z = self._forward_batched_private(
                z, encoded, pos_seat_l, pos_round_l, prefix, seat, my_round, wide_private_projection,
                cached_kv,
            )
        elif batched_match_attention and not one_decision_per_stream and n > 1:
            z = self._forward_batched_match(
                z, encoded, pos_seat_l, pos_round_l, match_index, prefix, seat, my_round, rank,
                slots, cached_kv,
            )
        else:
            z = self._forward_per_match(
                z,
                encoded,
                pos_seat_l,
                pos_round_l,
                match_index,
                prefix,
                seat,
                my_round,
                one_decision_per_stream,
                cached_kv,
            )

        if self.slot_proj is None:
            return z[:, 0]
        return base + self.slot_proj((z - z0).reshape(n, -1))

    def _layer_projections(self, encoded: Tensor, cached_kv: Tensor | None
                           ) -> Iterator[tuple[PrivateDecoderLayer, tuple[Tensor, Tensor]]]:
        for index, layer in enumerate(self.layers):
            kv = layer.project_kv(encoded) if cached_kv is None else cached_kv[index].unbind(0)
            yield layer, kv

    def _forward_batched_private(
        self,
        z: Tensor,
        encoded: Tensor,
        pos_seat: Tensor,
        pos_round: Tensor,
        prefix: Tensor,
        seat: Tensor,
        my_round: Tensor,
        wide_private_projection: bool,
        cached_kv: Tensor | None,
    ) -> Tensor:
        n, seq_len = encoded.shape[0], encoded.shape[1]
        if n != len(z):
            raise ValueError("one_decision_per_stream requires one stream per decision")
        project = _wide_project if wide_private_projection else _project_independent
        allowed, seat_b, round_b, step_b = _compute_rel_buckets(
            pos_seat, pos_round, prefix[:, None], seat[:, None], my_round[:, None], self.max_rounds,
            self.summary_bucket,
        )
        k_slots = self.query_slots
        allowed_q = allowed[:, None, :].expand(n, k_slots, seq_len)
        seat_q = seat_b[:, None, :].expand(n, k_slots, seq_len)
        round_q = round_b[:, None, :].expand(n, k_slots, seq_len)
        step_q = step_b[:, None, :].expand(n, k_slots, seq_len)

        indices = _bias_indices(allowed_q, seat_q, round_q, step_q, self.heads)
        for layer, (k, v) in self._layer_projections(encoded, cached_kv):
            q, r_seat, r_round, r_step = layer.project_queries(z, project)
            q_sdpa = q.transpose(1, 2)
            attn_bias = _gather_attn_bias(
                r_seat.permute(0, 2, 1, 3),
                r_round.permute(0, 2, 1, 3),
                r_step.permute(0, 2, 1, 3),
                indices,
            )
            mask = attn_bias if q_sdpa.dtype == torch.float32 else attn_bias.to(q_sdpa.dtype)
            out = private_sdpa(q_sdpa, k, v, attn_mask=mask)
            attended = out.transpose(1, 2).reshape(n, k_slots, self.width)
            z = layer.finish_layer(z, attended, project)
        return z

    def _forward_batched_match(
        self,
        z: Tensor,
        encoded: Tensor,
        pos_seat: Tensor,
        pos_round: Tensor,
        match_index: Tensor,
        prefix: Tensor,
        seat: Tensor,
        my_round: Tensor,
        rank: Tensor | None,
        slots: int,
        cached_kv: Tensor | None,
    ) -> Tensor:
        n = len(z)
        batches, seq_len, _ = encoded.shape
        if rank is None:
            per_match = torch.bincount(match_index, minlength=batches)
            slots = int(per_match.max())
            order = torch.argsort(match_index, stable=True)
            starts = torch.cumsum(per_match, 0) - per_match
            rank = torch.empty_like(match_index)
            rank[order] = torch.arange(n, device=z.device) - starts[match_index[order]]
        else:
            rank = rank.to(device=z.device, dtype=torch.long)
            if slots <= 0:
                slots = int(rank.max()) + 1

        vis_prefix = prefix.new_zeros(batches, slots).index_put((match_index, rank), prefix)
        vis_seat = seat.new_zeros(batches, slots).index_put((match_index, rank), seat)
        vis_round = my_round.new_zeros(batches, slots).index_put((match_index, rank), my_round)

        allowed, seat_b, round_b, step_b = _compute_rel_buckets(
            pos_seat[:, None, :],
            pos_round[:, None, :],
            vis_prefix[:, :, None],
            vis_seat[:, :, None],
            vis_round[:, :, None],
            self.max_rounds,
            self.summary_bucket,
        )
        k_slots = self.query_slots
        q_rows = slots * k_slots
        allowed_q = allowed[:, :, None, :].expand(batches, slots, k_slots, seq_len).reshape(
            batches, q_rows, seq_len
        )
        seat_q = seat_b[:, :, None, :].expand(batches, slots, k_slots, seq_len).reshape(
            batches, q_rows, seq_len
        )
        round_q = round_b[:, :, None, :].expand(batches, slots, k_slots, seq_len).reshape(
            batches, q_rows, seq_len
        )
        step_q = step_b[:, :, None, :].expand(batches, slots, k_slots, seq_len).reshape(
            batches, q_rows, seq_len
        )

        indices = _bias_indices(allowed_q, seat_q, round_q, step_q, self.heads)
        index = match_index * slots + rank
        for layer, (k, v) in self._layer_projections(encoded, cached_kv):
            fields = layer.project_queries(z, _wide_project)
            q_sdpa, rs, rr, rt = _scatter_slots(fields, batches, slots, index)
            attn_bias = _gather_attn_bias(rs, rr, rt, indices)
            mask = attn_bias if q_sdpa.dtype == torch.float32 else attn_bias.to(q_sdpa.dtype)
            out = private_sdpa(q_sdpa, k, v, attn_mask=mask)
            padded = out.transpose(1, 2).reshape(batches * slots, k_slots, self.width)
            attended = padded.index_select(0, index)
            z = layer.finish_layer(z, attended, _wide_project)
        return z

    def _forward_per_match(
        self,
        z: Tensor,
        encoded: Tensor,
        pos_seat: Tensor,
        pos_round: Tensor,
        match_index: Tensor,
        prefix: Tensor,
        seat: Tensor,
        my_round: Tensor,
        one_decision_per_stream: bool,
        cached_kv: Tensor | None,
    ) -> Tensor:
        batches, seq_len, _ = encoded.shape
        if one_decision_per_stream and batches != len(z):
            raise ValueError("one_decision_per_stream requires one stream per decision")
        # Share the projections across matches, never across optimizer steps.
        projections = [(layer, kv, layer.combined_query_projection())
                       for layer, kv in self._layer_projections(encoded, cached_kv)]
        k_slots = self.query_slots
        parts: list[Tensor] = []
        row_indices: list[Tensor] = []

        for b in range(batches):
            if one_decision_per_stream:
                rows: slice | Tensor = slice(b, b + 1)
                r_count = 1
            else:
                rows = (match_index == b).nonzero(as_tuple=True)[0]
                r_count = len(rows)
                if r_count == 0:
                    continue
                row_indices.append(rows)

            zb = z[rows]
            allowed, seat_b, round_b, step_b = _compute_rel_buckets(
                pos_seat[b : b + 1],
                pos_round[b : b + 1],
                prefix[rows, None],
                seat[rows, None],
                my_round[rows, None],
                self.max_rounds,
                self.summary_bucket,
            )
            q_rows = r_count * k_slots
            allowed_q = allowed[:, None, :].expand(r_count, k_slots, seq_len).reshape(
                1, q_rows, seq_len
            )
            seat_q = seat_b[:, None, :].expand(r_count, k_slots, seq_len).reshape(
                1, q_rows, seq_len
            )
            round_q = round_b[:, None, :].expand(r_count, k_slots, seq_len).reshape(
                1, q_rows, seq_len
            )
            step_q = step_b[:, None, :].expand(r_count, k_slots, seq_len).reshape(
                1, q_rows, seq_len
            )

            indices = _bias_indices(allowed_q, seat_q, round_q, step_q, self.heads)
            for layer, (k_all, v_all), combined in projections:
                q, r_seat, r_round, r_step = layer.project_queries(
                    zb, _wide_project, combined=combined)
                q_sdpa = q.reshape(1, q_rows, self.heads, self.depth).transpose(1, 2)
                rs = r_seat.reshape(1, q_rows, self.heads, REL_SEAT_BUCKETS).transpose(1, 2)
                rr = r_round.reshape(1, q_rows, self.heads, self.max_rounds + 1).transpose(1, 2)
                rt = r_step.reshape(1, q_rows, self.heads, layer.step_buckets).transpose(1, 2)
                attn_bias = _gather_attn_bias(rs, rr, rt, indices)
                mask = attn_bias if q_sdpa.dtype == torch.float32 else attn_bias.to(q_sdpa.dtype)
                out = private_sdpa(
                    q_sdpa,
                    k_all[b : b + 1],
                    v_all[b : b + 1],
                    attn_mask=mask,
                )
                attended = out.transpose(1, 2).reshape(r_count, k_slots, self.width)
                zb = layer.finish_layer(zb, attended, _wide_project)
            parts.append(zb)

        if one_decision_per_stream:
            return torch.cat(parts, dim=0)
        return torch.zeros_like(z).index_copy(0, torch.cat(row_indices), torch.cat(parts, dim=0))
