"""Route A: the whole current round as raw events, finished rounds as seat summaries.

With ``HistoryPolicyConfig.round_summary_tokens = K > 0`` (``K`` a multiple of 4,
``K / 4`` summary slots per seat) the private decoder no longer reads the whole
match as one stream. A decision of round ``r`` reads, in this order,

    [BOS, Z_{r-n} .. Z_{r-1} (K vectors each), H_r[1 .. p]]

where ``H_k`` is the causal public-stream encoding of round ``k`` alone (BOS,
then that round's events; positions restart at 0 each round), ``Z_k`` is the
``RoundSummarizer`` output for the finished round ``k`` (``n = min(r, max_rounds)``
rounds are kept) and ``p`` is the number of events of round ``r`` the decision
has seen. The decoder's visibility rule is unchanged (``position <= prefix``)
with ``prefix = n * K + p``. Everything is built from public events only.

This module holds

* ``RoundSummarizer``: seat-equivariant cross-attention from ``K`` queries to a
  finished round's encoding, and the slot-stacked functional core that
  ``train.history_snapshot_batch`` reuses for frozen snapshot identities;
* the host planner and reference forward (``route_decision_states``) used by the
  learner and by every uncached caller;
* the pieces the incremental caches share: ``RoundStreamView``, ``RoundState``,
  ``SummaryStore`` and the compact-context composer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import gd
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_activation import activate, activation_module, check_slope
from train.history_attention import private_sdpa
from train.history_decoder import MAX_SUMMARY_ROUND, POS_ROUND_LIMIT, extract_stream_pos
from train.history_transfers import upload_arrays
from train.public_history import TOKEN_DIM, PublicStream

PLAY_PHASE = int(gd.Phase.Play)
SEATS = 4
EPS = 1e-5       # nn.LayerNorm's default, written out for the stacked path


# ---- summarizer ----------------------------------------------------------------

class RoundSummaryLayer(nn.Module):
    """One Pre-LN layer: cross-attention to the round, seat self-attention, FFN."""

    def __init__(self, width: int, heads: int, slots: int, negative_slope: float) -> None:
        super().__init__()
        depth = width // heads
        self.cross_q_ln, self.cross_kv_ln = nn.LayerNorm(width), nn.LayerNorm(width)
        self.cross_q, self.cross_kv = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.cross_qn, self.cross_kn = nn.LayerNorm(depth), nn.LayerNorm(depth)
        # Bias per head by bucket: 0 = BOS / padding, 1 = own seat, 2 = next, 3 = partner, 4 = previous.
        self.cross_seat_bias = nn.Parameter(torch.zeros(heads, 5))
        # Bias per head by quarter of the round (opening .. endgame); 0 = BOS / padding.
        self.cross_progress_bias = nn.Parameter(torch.zeros(heads, 5))
        self.cross_out = nn.Linear(width, width)
        self.self_ln, self.self_qkv = nn.LayerNorm(width), nn.Linear(width, 3 * width)
        self.self_qn, self.self_kn = nn.LayerNorm(depth), nn.LayerNorm(depth)
        self.self_seat_bias = nn.Parameter(torch.zeros(heads, SEATS))
        self.self_slot_bias = nn.Parameter(torch.zeros(heads, slots, slots)) if slots > 1 else None
        self.self_out = nn.Linear(width, width)
        self.ffn_ln = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), activation_module(negative_slope),
                                 nn.Linear(4 * width, width))


class RoundSummarizer(nn.Module):
    """``[B, T + 1, width]`` encoding of a finished round -> ``[B, K, width]`` summaries.

    Summary ``q = seat * (K / 4) + slot``. The queries carry no absolute seat:
    the seat of every event enters only through attention biases relative to the
    query's own seat, so rotating all event seats by ``s`` rotates the output
    summaries by ``s`` seats (checked in tests).
    """

    def __init__(self, width: int, heads: int, tokens: int, layers: int, max_rounds: int,
                 negative_slope: float = 0.0) -> None:
        super().__init__()
        if tokens < SEATS or tokens % SEATS or layers < 1 or width % heads:
            raise ValueError("round summaries need tokens a multiple of 4, layers >= 1 and "
                             "width divisible by heads")
        self.width, self.heads, self.tokens, self.max_rounds = width, heads, tokens, max_rounds
        self.slots = tokens // SEATS
        self.negative_slope = check_slope(negative_slope)
        self.slot_embed = nn.Parameter(torch.randn(self.slots, width) * 0.02)
        self.round_embed = nn.Embedding(max_rounds, width)
        nn.init.normal_(self.round_embed.weight, std=0.02)
        self.layers = nn.ModuleList(RoundSummaryLayer(width, heads, self.slots, negative_slope)
                                    for _ in range(layers))
        self.output_norm = nn.LayerNorm(width)
        self.summary_kind_bias = nn.Parameter(torch.zeros(width))

    def values(self, *, live: bool = False) -> dict[str, Tensor]:
        """Parameters for one snapshot slot, or the current trainable actor.

        The live actor uses ordinary linear and LayerNorm parameters. Give
        only the lookup tables a slot axis for the shared summary code.
        """
        def table(t: Tensor) -> Tensor:
            return t.unsqueeze(0) if live else t

        def weights(layer: nn.Linear | nn.LayerNorm, name: str) -> dict[str, Tensor]:
            # Keep live parameters in the layout consumed directly by the
            # native operations. Only snapshot GEMMs need a transpose.
            w, b = layer.weight, layer.bias
            if not live:
                w = w.t() if isinstance(layer, nn.Linear) else w[None]
                b = b[None]
            return {f"{name}_w": w, f"{name}_b": b}

        values: dict[str, Tensor] = {"slot_embed": table(self.slot_embed),
                                     "round_embed": table(self.round_embed.weight),
                                     "kind": table(self.summary_kind_bias[None]),
                                     **weights(self.output_norm, "out_n")}
        for i, layer in enumerate(self.layers):
            values.update({
                **weights(layer.cross_q_ln, f"l{i}_cqln"),
                **weights(layer.cross_kv_ln, f"l{i}_ckvln"),
                **weights(layer.cross_q, f"l{i}_cq"),
                **weights(layer.cross_kv, f"l{i}_ckv"),
                **weights(layer.cross_qn, f"l{i}_cqn"),
                **weights(layer.cross_kn, f"l{i}_ckn"),
                f"l{i}_crs": table(layer.cross_seat_bias),
                f"l{i}_crp": table(layer.cross_progress_bias),
                **weights(layer.cross_out, f"l{i}_co"),
                **weights(layer.self_ln, f"l{i}_sln"),
                **weights(layer.self_qkv, f"l{i}_sqkv"),
                **weights(layer.self_qn, f"l{i}_sqn"),
                **weights(layer.self_kn, f"l{i}_skn"),
                f"l{i}_sseat": table(layer.self_seat_bias),
                **weights(layer.self_out, f"l{i}_so"),
                **weights(layer.ffn_ln, f"l{i}_fln"),
                **weights(layer.ffn[0], f"l{i}_f0"),
                **weights(layer.ffn[2], f"l{i}_f1"),
            })
            if layer.self_slot_bias is not None:
                values[f"l{i}_sslot"] = table(layer.self_slot_bias)
        return values

    def parameter_tensors(self) -> tuple[Tensor, ...]:
        return tuple(self.parameters())

    def forward(self, encoded: Tensor, lengths: Tensor, pos_seat: Tensor, round_ids: Tensor
                ) -> Tensor:
        """``encoded`` ``[B, T + 1, W]`` (position 0 is BOS), ``lengths`` ``[B]`` events,
        ``pos_seat`` ``[B, T + 1]`` (0 at BOS and padding, else seat + 1), ``round_ids`` ``[B]``."""
        stacked = self.values(live=True)
        out = summarize_stacked(stacked, encoded[None], lengths[None], pos_seat[None],
                                round_ids[None], heads=self.heads, tokens=self.tokens,
                                layers=len(self.layers), slope=self.negative_slope)
        return out[0]


def _lin(x: Tensor, values: dict[str, Tensor], name: str, slots: int) -> Tensor:
    weight, bias = values[f"{name}_w"], values[f"{name}_b"]
    if bias.ndim == 1:
        return F.linear(x, weight, bias)
    flat = x.reshape(slots, -1, x.shape[-1])
    out = torch.baddbmm(bias, flat, weight)
    return out.view(*x.shape[:-1], out.shape[-1])


def _ln(x: Tensor, values: dict[str, Tensor], name: str, slots: int) -> Tensor:
    width = x.shape[-1]
    weight, bias = values[f"{name}_w"], values[f"{name}_b"]
    if bias.ndim == 1:
        return F.layer_norm(x, (width,), weight, bias, EPS)
    shape = (slots, *([1] * (x.ndim - 2)), width)
    return torch.addcmul(bias.view(shape), F.layer_norm(x, (width,), eps=EPS), weight.view(shape))


def _bucket_bias(table: Tensor, buckets: Tensor) -> Tensor:
    """[S, H, buckets] and [S, R, ...] to [S, R, H, ...]."""
    s, h, _ = table.shape
    indices = buckets.flatten(1).unsqueeze(1).expand(-1, h, -1)
    return table.gather(2, indices).view(s, h, *buckets.shape[1:]).transpose(1, 2)


def summarize_stacked(values: dict[str, Tensor], encoded: Tensor, lengths: Tensor,
                      pos_seat: Tensor, round_ids: Tensor, *, heads: int, tokens: int,
                      layers: int, slope: float) -> Tensor:
    """The summarizer over ``S`` weight sets at once.

    ``encoded`` ``[S, R, T1, W]``, ``lengths`` / ``round_ids`` ``[S, R]``, ``pos_seat``
    ``[S, R, T1]``; ``values`` as ``RoundSummarizer.values`` with a leading slot
    dimension restricted to the active slots. Returns ``[S, R, K, W]``; the reference uses ``S = 1``.
    """
    S, R, T1, W = encoded.shape
    K, D = tokens, W // heads
    slots_per_seat = tokens // SEATS
    device = encoded.device
    lengths, round_ids = lengths.long(), round_ids.long()
    pos_seat = pos_seat.long()
    q_index = torch.arange(K, device=device)
    q_seat, q_slot = q_index // slots_per_seat, q_index % slots_per_seat
    t = torch.arange(T1, device=device)
    visible = t[None, None, :] <= lengths[..., None]                          # [S, R, T1]
    event = visible & (t > 0) & (pos_seat > 0)
    seat_bucket = torch.where(event[:, :, None, :],
                              (pos_seat[:, :, None, :] - 1 - q_seat[None, None, :, None]) % SEATS + 1,
                              0)                                               # [S, R, K, T1]
    progress = torch.where(event, (4 * (t - 1)) // lengths.clamp(min=1)[..., None] + 1, 0)
    slot_index = torch.arange(S, device=device)
    q = (values["slot_embed"][:, q_slot][:, None, :, :]
         + values["round_embed"][slot_index[:, None], round_ids.clamp(0, values["round_embed"].shape[1] - 1)]
         [:, :, None, :])                                                     # [S, R, K, W]
    mask_visible = ~visible[:, :, None, None, :]
    self_seat = (q_seat[None, :] - q_seat[:, None]) % SEATS                   # [K(q), K(k)]
    for i in range(layers):
        # -- cross-attention to the round's encoding ------------------------------
        q_in = _ln(q, values, f"l{i}_cqln", S)
        qp = _lin(q_in, values, f"l{i}_cq", S).view(S, R, K, heads, D)
        qp = _ln(qp, values, f"l{i}_cqn", S)
        kv = _lin(_ln(encoded, values, f"l{i}_ckvln", S), values, f"l{i}_ckv", S)
        k_raw, v_raw = kv.view(S, R, T1, 2, heads, D).unbind(3)
        k_raw = _ln(k_raw, values, f"l{i}_ckn", S)
        bias = (_bucket_bias(values[f"l{i}_crs"], seat_bucket)
                + _bucket_bias(values[f"l{i}_crp"], progress).unsqueeze(3))
        bias = bias.masked_fill(mask_visible, float("-inf")).reshape(S * R, heads, K, T1)
        out = private_sdpa(qp.reshape(S * R, K, heads, D).transpose(1, 2),
                           k_raw.reshape(S * R, T1, heads, D).transpose(1, 2),
                           v_raw.reshape(S * R, T1, heads, D).transpose(1, 2),
                           attn_mask=bias.to(qp.dtype))
        out = out.transpose(1, 2).reshape(S, R, K, W)
        q = q + _lin(out, values, f"l{i}_co", S)
        # -- the K summaries look at each other (relative seats only) -----------------
        qkv = _lin(_ln(q, values, f"l{i}_sln", S), values, f"l{i}_sqkv", S).view(S, R, K, 3, heads, D)
        sq, sk, sv = qkv.unbind(3)
        sq, sk = _ln(sq, values, f"l{i}_sqn", S), _ln(sk, values, f"l{i}_skn", S)
        sbias = values[f"l{i}_sseat"][:, :, self_seat]                    # [S, H, K, K]
        if f"l{i}_sslot" in values:
            sbias = sbias + values[f"l{i}_sslot"][:, :, q_slot[:, None], q_slot[None, :]]
        sbias = sbias[:, None].expand(S, R, heads, K, K).reshape(S * R, heads, K, K)
        out = private_sdpa(sq.reshape(S * R, K, heads, D).transpose(1, 2),
                           sk.reshape(S * R, K, heads, D).transpose(1, 2),
                           sv.reshape(S * R, K, heads, D).transpose(1, 2),
                           attn_mask=sbias.to(sq.dtype))
        q = q + _lin(out.transpose(1, 2).reshape(S, R, K, W), values, f"l{i}_so", S)
        # -- feed-forward ------------------------------------------------------------
        hidden = activate(_lin(_ln(q, values, f"l{i}_fln", S), values, f"l{i}_f0", S), slope)
        q = q + _lin(hidden, values, f"l{i}_f1", S)
    return _ln(q, values, "out_n", S) + values["kind"].view(S, 1, 1, W)


# ---- host planning of the reference forward ---------------------------------------

def require_round_index(inputs: Any) -> Tensor:
    """The decision rounds of a round-summary actor. Never inferred: the first decision
    of a new round has no event of that round yet, so the last token names the wrong one."""
    if inputs.round_index is None:
        raise ValueError("a round-summary actor needs DecisionInputs.round_index "
                         "(0-based round of every decision)")
    return inputs.round_index


def round_bounds(rounds: np.ndarray, length: int, round_index: int) -> tuple[int, int]:
    """``[start, end)`` of the events of ``round_index`` in a non-decreasing round array."""
    head = rounds[:length]
    return (int(np.searchsorted(head, round_index, side="left")),
            int(np.searchsorted(head, round_index, side="right")))


def effective_prefixes(streams: Sequence[PublicStream], round_index: np.ndarray,
                       prefix: np.ndarray, tokens: int, max_rounds: int) -> np.ndarray:
    """Positions of its compact context each decision reads: ``min(r, max_rounds)`` rounds of
    ``tokens`` summaries, then the ``prefix - start`` events of its own round ``r``.
    ``streams[i]`` is decision ``i``'s match stream."""
    out = np.empty(len(streams), np.int64)
    for i, (stream, r, p) in enumerate(zip(streams, round_index.tolist(), prefix.tolist())):
        check_decision_round(stream, r)
        out[i] = min(r, max_rounds) * tokens + p - round_bounds(stream.rounds, p, r)[0]
    return out


@dataclass
class RoundPlan:
    """Host layout of one reference forward: which rounds to encode and how the
    decoder's compact contexts are cut from them. ``E`` encoded rounds, ``C`` contexts."""
    entry_match: np.ndarray        # [E] stream of each encoded round
    entry_round: np.ndarray        # [E] its 0-based round
    entry_start: np.ndarray        # [E] index of its first event in the match stream
    entry_length: np.ndarray       # [E] events encoded (full round if summarized, else as read)
    entry_active: np.ndarray       # [E] events some decision reads: a summarized round whole,
                                   #     else as far as any decision of that round reads
    past: np.ndarray               # [P] entries summarized (each once, however many contexts read it)
    source: np.ndarray             # [C, S] row of the flat source [H rows, Z rows, zero row]
    context: np.ndarray            # [n] context of every decision
    effective_prefix: np.ndarray   # [n] summary tokens + events of the current round seen
    rank: np.ndarray               # [n] rank of a decision within its context
    slots: int                     # most decisions of one context
    longest: int                   # Lmax: encoded events of the longest round
    device_tensors: tuple[Tensor, ...] | None = None


def round_plan_host_arrays(plan: RoundPlan) -> tuple[np.ndarray, ...]:
    """The decoder's eleven arrays, in upload order."""
    steps = np.arange(plan.longest, dtype=np.int64)
    return (plan.entry_match, plan.entry_start[:, None] + steps[None],
            steps[None] < plan.entry_length[:, None], plan.entry_length, plan.entry_round,
            plan.past, plan.source.reshape(-1), plan.context, plan.effective_prefix,
            plan.rank, plan.entry_active)


def plan_rounds(streams: Sequence[tuple[np.ndarray, int]], match_index: np.ndarray,
                prefix: np.ndarray, round_index: np.ndarray, *, summary_tokens: int,
                max_summary_rounds: int) -> RoundPlan:
    """Plan the reference forward from host arrays.

    ``streams[m] = (rounds, length)``. Decision ``i`` of round ``r = round_index[i]``
    reads ``prefix[i]`` events of stream ``match_index[i]``: those of rounds ``< r``
    are finished rounds (summarized), those of round ``r`` are the raw current round.
    A token of a round after ``r`` among the first ``prefix`` is an error.
    """
    n = len(match_index)
    round_index = round_index.astype(np.int64, copy=False)
    invalid = (round_index < 0) | (round_index > MAX_SUMMARY_ROUND)
    if invalid.any():
        raise ValueError(f"round summaries support decision rounds 0..{MAX_SUMMARY_ROUND}, "
                         f"got {round_index[invalid][0]}")
    # Pack by (match, round), preserving the first appearance of each context
    # and the original order of its decisions.
    codes = match_index.astype(np.int64, copy=False) * POS_ROUND_LIMIT + round_index
    _, first, inverse, counts = np.unique(codes, return_index=True, return_inverse=True,
                                          return_counts=True)
    appearance = np.argsort(first)
    context = np.argsort(appearance)[inverse]
    first = first[appearance]
    keys = list(zip(match_index[first].tolist(), round_index[first].tolist()))
    rank = np.empty(n, np.int64)
    group_starts = np.repeat(np.cumsum(counts) - counts, counts)
    rank[np.argsort(inverse, kind="stable")] = np.arange(n) - group_starts

    bounds: dict[tuple[int, int], tuple[int, int]] = {}
    for m in {m for m, _ in keys}:
        rounds, length = streams[m]
        if length and (np.diff(rounds[:length]) < 0).any():
            raise ValueError("public stream rounds must not decrease")
    starts = np.empty(len(keys), np.int64)
    ends = np.empty_like(starts)
    lengths = np.empty_like(starts)
    for i, (m, r) in enumerate(keys):
        rounds, length = streams[m]
        lengths[i] = length
        bounds[m, r] = round_bounds(rounds, length, r)
        starts[i], ends[i] = bounds[m, r]
    if ((prefix < 0) | (prefix > lengths[context])).any():
        raise ValueError("a decision cites more events than its stream holds")
    if (prefix > ends[context]).any():
        raise ValueError("a decision reads an event of a later round than its own")
    local = prefix - starts[context]
    if (local < 0).any():
        raise ValueError("a decision of round r must have seen every event of earlier rounds")
    entries: dict[tuple[int, int], int] = {}
    entry_length: list[int] = []
    entry_active: list[int] = []
    entry_start: list[int] = []
    past_set: dict[int, None] = {}
    heads: list[list[int]] = []                       # per context: entry of each past round, oldest first
    current: list[int] = []
    maxlocal = np.zeros(len(keys), np.int64)
    np.maximum.at(maxlocal, context, local)

    def entry(m: int, k: int) -> int:
        if (m, k) not in entries:
            rounds, length = streams[m]
            start, end = bounds[m, k] if (m, k) in bounds else round_bounds(rounds, length, k)
            bounds[m, k] = (start, end)
            entries[m, k] = len(entry_length)
            entry_length.append(0)
            entry_active.append(0)
            entry_start.append(start)
        return entries[m, k]

    for c, (m, r) in enumerate(keys):
        rounds, length = streams[m]
        first = max(0, r - max_summary_rounds)
        past_entries = []
        for k in range(first, r):
            e = entry(m, k)
            start, end = bounds[m, k]
            entry_length[e] = end - start
            past_set[e] = None
            past_entries.append(e)
        e = entry(m, r)
        entry_active[e] = max(entry_active[e], int(maxlocal[c]))
        heads.append(past_entries)
        current.append(e)
    for e in range(len(entry_length)):
        entry_length[e] = max(entry_length[e], entry_active[e])
    for e in past_set:
        entry_active[e] = entry_length[e]       # a summarized round is read whole
    past = np.fromiter(past_set, np.int64, len(past_set))
    longest = max(entry_length, default=0)
    stride = longest + 1
    E, K = len(entry_length), summary_tokens
    pos_of_past = {int(e): j for j, e in enumerate(past)}
    zero_row = E * stride + len(past) * K
    sizes = [1 + len(h) * K + int(maxlocal[c]) for c, h in enumerate(heads)]
    source = np.full((len(keys), max(sizes, default=1)), zero_row, np.int64)
    for c, (h, e) in enumerate(zip(heads, current)):
        source[c, 0] = e * stride
        for j, pe in enumerate(h):
            base = E * stride + pos_of_past[pe] * K
            source[c, 1 + j * K:1 + (j + 1) * K] = np.arange(base, base + K)
        offset = 1 + len(h) * K
        count = int(maxlocal[c])
        source[c, offset:offset + count] = e * stride + 1 + np.arange(count)
    effective = np.minimum(round_index, max_summary_rounds) * K + local
    return RoundPlan(
        entry_match=np.asarray([m for (m, _k) in entries], np.int64),
        entry_round=np.asarray([k for (_m, k) in entries], np.int64),
        entry_start=np.asarray(entry_start, np.int64),
        entry_length=np.asarray(entry_length, np.int64),
        entry_active=np.asarray(entry_active, np.int64),
        past=past, source=source, context=context, effective_prefix=effective, rank=rank,
        slots=int(counts.max(initial=0)), longest=longest)


@dataclass
class RoundNextTargets:
    """What the next-event head reads of a round-wise encoding (``collect`` entries)."""
    tokens: Tensor       # [E, T, TOKEN_DIM] events of every encoded round
    valid: Tensor        # bool [E, T]: events some decision of the minibatch reads


def decode_round_states(actor: Any, query: Tensor, encoded: Tensor | None, inputs: Any,
                        collect: list | None = None, *, grid_memory: list | None = None) -> Tensor:
    """Base decision states ``[n, width]`` of a round-summary actor (see the module doc).

    ``encoded is None``: the learner and every uncached caller. ``inputs.streams`` are the
    raw match streams; the rounds are cut, encoded and summarized here, with gradients.
    ``encoded`` given: the compact contexts ``[BOS, summaries, current round]`` of a KV
    cache (``StreamBatch.context_prefix`` set), frozen inference only.
    """
    rounds_in = require_round_index(inputs)
    streams = inputs.streams
    if encoded is not None:
        if streams.context_prefix is None:
            raise ValueError("a round-summary actor decodes cache contexts, not a raw "
                             "encode_batch of whole matches")
        if collect is not None:
            raise ValueError("the next-token head needs raw streams, not cache contexts")
        pos_seat, pos_round = extract_stream_pos(streams, encoded.shape[1], POS_ROUND_LIMIT,
                                                 encoded.device)
        effective = streams.context_prefix.to(device=query.device,
                                              dtype=torch.long)[inputs.match_index]
        if grid_memory is not None:
            grid_memory.extend((encoded, pos_seat, inputs.match_index, effective, inputs.seat))
        return actor.private_decoder(
            query, actor.attention_norm, encoded, pos_seat, pos_round, inputs.match_index,
            effective, inputs.seat, rounds_in,
            one_decision_per_stream=inputs.one_decision_per_stream,
            batched_private_attention=actor.batched_private_attention,
            wide_private_projection=actor.wide_private_projection,
            batched_match_attention=actor.batched_match_attention,
            rank=inputs.match_rank, slots=inputs.match_slots, cached_kv=streams.decoder_kv)
    if streams.context_prefix is not None:
        raise ValueError("cache contexts must be passed as the encoded memory")
    config, device = actor.config, query.device
    plan = inputs.round_plan
    if plan is None:
        lengths_h = streams.lengths.cpu().numpy()
        rounds_h = streams.rounds.cpu().numpy()
        plan = plan_rounds(
            [(rounds_h[m], int(lengths_h[m])) for m in range(len(lengths_h))],
            inputs.match_index.cpu().numpy(), inputs.prefix.cpu().numpy(), rounds_in.cpu().numpy(),
            summary_tokens=config.round_summary_tokens, max_summary_rounds=config.max_rounds)
    E, K, W = len(plan.entry_length), config.round_summary_tokens, config.width
    if E == 0:
        return torch.zeros_like(query)
    Lmax = plan.longest
    stride = Lmax + 1
    tensors = plan.device_tensors
    if tensors is None:
        tensors = upload_arrays(round_plan_host_arrays(plan), device)
    (match_d, position_d, valid_d, length_d, round_d, past_d, source_d, context_d,
     effective_d, rank_d, active_d) = tensors
    T = streams.tokens.shape[1]
    if Lmax and T:
        rows = match_d[:, None].expand(E, Lmax)
        cols = position_d.clamp(max=T - 1)
        tokens = torch.where(valid_d[..., None], streams.tokens[rows, cols],
                             torch.zeros((), dtype=torch.uint8, device=device))
        phases = torch.where(valid_d, streams.phases[rows, cols],
                             torch.full((), PLAY_PHASE, dtype=torch.long, device=device))
    else:
        tokens = torch.zeros((E, Lmax, TOKEN_DIM), dtype=torch.uint8, device=device)
        phases = torch.full((E, Lmax), PLAY_PHASE, dtype=torch.long, device=device)
    event_round = round_d[:, None].expand(E, Lmax) * valid_d
    graphs = inputs.learner_graphs
    encode = graphs.stream if graphs else actor.encode_stream
    encoded = encode(tokens, event_round, phases, length_d)         # [E, Lmax+1, W]
    pos_seat = torch.zeros((E, stride), dtype=torch.long, device=device)
    pos_round = torch.zeros((E, stride), dtype=torch.long, device=device)
    if Lmax:
        pos_seat[:, 1:] = torch.where(valid_d, tokens[..., :SEATS].argmax(-1) + 1, 0)
        pos_round[:, 1:] = valid_d * (round_d.clamp(0, MAX_SUMMARY_ROUND) + 1)[:, None]
    if collect is not None:
        collect.append((encoded, RoundNextTargets(
            tokens, valid_d & (torch.arange(Lmax, device=device)[None] < active_d[:, None]))))
    past_rounds = round_d[past_d]
    summarize = graphs.summary if graphs else actor.round_summarizer
    summaries = (summarize(encoded[past_d], length_d[past_d], pos_seat[past_d],
                                        past_rounds).reshape(-1, W) if len(plan.past)
                 else encoded.new_zeros(0, W))
    slot_seat, slot_round = summary_positions(past_rounds, K)
    zero = encoded.new_zeros(1, W)
    flat = torch.cat((encoded.reshape(E * stride, W), summaries, zero))
    flat_seat = torch.cat((pos_seat.reshape(-1), slot_seat, slot_seat.new_zeros(1)))
    flat_round = torch.cat((pos_round.reshape(-1), slot_round, slot_round.new_zeros(1)))
    contexts, size = plan.source.shape
    memory = flat.index_select(0, source_d).view(contexts, size, W)
    positions = flat_seat.index_select(0, source_d).view(contexts, size)
    if grid_memory is not None:
        grid_memory.extend((memory, positions, context_d, effective_d, inputs.seat))
    return actor.private_decoder(
        query, actor.attention_norm, memory, positions,
        flat_round.index_select(0, source_d).view(contexts, size),
        context_d, effective_d, inputs.seat, rounds_in,
        one_decision_per_stream=inputs.one_decision_per_stream,
        batched_private_attention=actor.batched_private_attention,
        wide_private_projection=actor.wide_private_projection,
        batched_match_attention=actor.batched_match_attention, rank=rank_d, slots=plan.slots)


def summary_positions(rounds: Tensor, tokens: int) -> tuple[Tensor, Tensor]:
    """``pos_seat`` (1..4) and 1-based ``pos_round`` of the ``tokens`` summaries of each
    round in ``rounds``, flattened round by round: ``[len(rounds) * tokens]`` each."""
    seat = (torch.arange(tokens, device=rounds.device) // (tokens // SEATS) + 1).repeat(len(rounds))
    round_ = (rounds.long().clamp(0, MAX_SUMMARY_ROUND) + 1).repeat_interleave(tokens)
    return seat, round_


# ---- incremental caches --------------------------------------------------------------

class RoundStreamView:
    """The events of one round of a ``PublicStream``, read with round-local positions.

    It is what a cache entry encodes: ``tokens`` / ``rounds`` / ``phases`` start at
    the round's first event and ``prefix`` is the number of its events the stream
    holds so far, so every append routine written for whole matches runs on it
    unchanged. The cache keeps one view per match and replaces it on a round change.
    """
    __slots__ = ("stream", "round", "start")

    def __init__(self, stream: PublicStream, round_index: int, start: int) -> None:
        self.stream, self.round, self.start = stream, int(round_index), int(start)

    @property
    def generation(self) -> int:
        return self.stream.generation

    @property
    def match_id(self) -> int:
        return self.stream.match_id

    @property
    def tokens(self) -> np.ndarray:
        return self.stream.tokens[self.start:]

    @property
    def rounds(self) -> np.ndarray:
        return self.stream.rounds[self.start:]

    @property
    def phases(self) -> np.ndarray:
        return self.stream.phases[self.start:]

    @property
    def prefix(self) -> int:
        return self.stream.prefix - self.start


def check_decision_round(stream: PublicStream, round_index: int) -> None:
    if not 0 <= round_index <= MAX_SUMMARY_ROUND:
        raise ValueError(f"round summaries support decision rounds 0..{MAX_SUMMARY_ROUND}, "
                         f"got {round_index}")
    if stream.prefix and int(stream.rounds[stream.prefix - 1]) > round_index:
        raise ValueError("a decision reads an event of a later round than its own")


def extend_round_items(
        caches: Sequence[Any], keys: Sequence[tuple[int, int]], streams: Sequence[PublicStream],
        rounds: Sequence[int], chunk_size: int,
        append: Callable[[list[int], list, list[int]], None],
        summarize: Callable[[list[int], list, list[int]], Tensor],
        roll: Callable[[list[int], list, Tensor, list[int], list], list]) -> list:
    """Entries (one per item) at their decision round, encoded up to their decision.

    Item ``i`` is a match of ``caches[i]`` whose next decision is in ``rounds[i]``. An
    entry that is behind that round encodes the rest of its active round, then
    ``summarize(items, entries, rounds)`` -> ``[len(items), K, width]`` (one batched call
    per wave) and ``roll(items, entries, summaries, round_ends, nexts)`` stores the
    summaries, drops the round's storage and returns the entries at the next round. A new
    or reset match replays rounds ``0 .. r-1`` the same way. ``append(items, entries,
    counts)`` encodes ``counts`` more positions of the entries (an item may appear twice),
    as the cache's ``_append`` (or a merged pass over several caches) does.
    ``cache._round_entry`` makes or reuses an entry; the rest of the storage is the caches'
    own.

    A round's events are encoded from that round's own BOS and never read a summary, so
    each wave's append passes also carry the entries already at their decision round and,
    for an item one round behind, the decision round's events in a fresh entry
    (``cache._fresh_round_entry``), handed to ``roll`` as ``nexts[j]`` (else ``None``).
    The common step, where some matches have just finished a round, is then one append
    pass and one summarizer call instead of two passes.
    """
    for stream, r in zip(streams, rounds):
        check_decision_round(stream, int(r))
    entries = [cache._round_entry(key, stream, int(r))
               for cache, key, stream, r in zip(caches, keys, streams, rounds)]

    def fill(work: list[tuple[int, Any, int]]) -> None:
        """Encode ``(item, entry, target length)`` units in chunked append passes."""
        while True:
            short = [(i, e, n) for i, e, n in work if e.length < n]
            if not short:
                return
            append([i for i, _, _ in short], [e for _, e, _ in short],
                   [min(chunk_size, n - e.length) for _, e, n in short])

    while True:
        behind = [i for i, (e, r) in enumerate(zip(entries, rounds)) if e.round < int(r)]
        if not behind:
            break
        ends = [round_bounds(streams[i].rounds, streams[i].prefix, entries[i].round)[1]
                for i in behind]
        work = [(i, entries[i], end - entries[i].start + 1) for i, end in zip(behind, ends)]
        nexts = []
        for i, end in zip(behind, ends):
            nxt = None
            if entries[i].round + 1 == int(rounds[i]):
                nxt = caches[i]._fresh_round_entry(
                    RoundStreamView(streams[i], entries[i].round + 1, end))
                nxt.round, nxt.start = entries[i].round + 1, end
                work.append((i, nxt, streams[i].prefix - end + 1))
            nexts.append(nxt)
        lagging = set(behind)
        work += [(i, entries[i], streams[i].prefix - entries[i].start + 1)
                 for i in range(len(entries)) if i not in lagging]
        fill(work)
        z = summarize(behind, [entries[i] for i in behind], [entries[i].round for i in behind])
        for i, entry in zip(behind, roll(behind, [entries[i] for i in behind], z, ends, nexts)):
            entries[i] = entry
    fill([(i, entries[i], streams[i].prefix - entries[i].start + 1) for i in range(len(entries))])
    return entries
