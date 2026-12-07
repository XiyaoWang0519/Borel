"""Bucketed FP32 CUDA graphs of the learner's rollout decision forward.

``train.history_cuda_graphs.PrivateDecisionGraphs`` captures exact shapes of
the single-reader actor and refuses the private decoder. This module covers
the actor trained today (private MLP, multi-layer private decoder over the
decoder K/V cache, trunk, factored candidate scorer) as two graph families:

* **state** graphs, keyed by (decision rows, stream span): obs, seat, prefix,
  round, stream positions and decoder K/V (or the encoded memory) -> one
  decision state per row;
* **candidate** graphs, keyed by (decision rows, candidates): decision states,
  obs, candidates and their rows -> log softmax within each decision.

Splitting keeps the number of shapes small: spans and candidate counts vary
independently from step to step. Sampling, the generator and the candidate
table stay eager in the actor, so the random stream is unchanged.

Every graph reads and writes one set of shared buffers sized for the largest
shape seen, through views of their leading rows, positions and candidates.
Shapes are padded to buckets:

* decision rows to a multiple of ``ROW_ALIGN`` with at least one spare row; the
  padded candidates belong to the last (spare) row, so they never enter a real
  decision's context maximum or softmax;
* stream spans to a multiple of ``SPAN_ALIGN``; positions past a decision's
  prefix are masked out of its attention whatever they hold;
* candidates to ``candidate_bucket`` sizes; more than ``max_candidates`` runs
  eagerly.

Padding rows and positions hold earlier (finite) inputs. Every row of the
forward is computed independently of the others (linear layers, per-row
attention, per-decision scatter reductions), so padding changes only which
GEMM and attention kernels run, i.e. FP32 summation order, not the function
(acceptance tier 2, as for the other rollout backends). Before a shape is
admitted the same padded functions run eagerly.

All graphs share one memory pool: they are replayed one at a time on one
stream, and each keeps its output alive. Parameters are read through their
retained storage; optimizer steps update them in place between collections.
A change of parameter storage, module structure or numerical backend clears
the graphs (checked once per collection interval, or on every call outside
one), as does growing the shared buffers.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from train.history_cuda_graphs import (interval_backend_signature, storage_references,
                                       storage_signature, version_signature)
from train.history_model import DecisionInputs, HistoryActor, StreamBatch, segment_log_softmax

ROW_ALIGN = 48
SPAN_ALIGN = 128
# (step, largest count using that step): 256-candidate steps up to 2048, then
# 1024 up to 8192, then 2048.
CANDIDATE_STEPS = ((256, 2048), (1024, 8192), (2048, 1 << 62))


def candidate_bucket(count: int) -> int:
    """Padded candidate count of a call with ``count`` candidates."""
    for step, limit in CANDIDATE_STEPS:
        if count <= limit:
            return max(step, -(-count // step) * step)
    raise AssertionError("unreachable")


def row_bucket(decisions: int) -> int:
    """Padded decision count: a multiple of ``ROW_ALIGN`` with a spare row."""
    return -(-(decisions + 1) // ROW_ALIGN) * ROW_ALIGN


def span_bucket(span: int) -> int:
    """Padded stream span: a positive multiple of ``SPAN_ALIGN``."""
    return max(SPAN_ALIGN, -(-span // SPAN_ALIGN) * SPAN_ALIGN)


@dataclass
class _Entry:
    graph: Any
    output: Tensor | None
    parameter_refs: tuple[Tensor, ...]


class DecoderDecisionGraphs:
    """Candidate log-probabilities of one actor through bucketed CUDA graphs."""

    def __init__(self, actor: HistoryActor, *, max_entries: int = 128,
                 max_candidates: int = 16384, warmup: int = 2, admit_after: int = 2) -> None:
        if getattr(actor.config, "candidate_router_rounds", 0) > 0:
            raise ValueError("decision graphs do not support candidate_router")
        if actor.config.round_summary_tokens > 0:
            raise ValueError("decision graphs do not support round summaries "
                             "(round_summary_tokens > 0)")
        if actor.config.private_rank_layers > 0:
            raise ValueError("decision graphs do not support the rank field frontend "
                             "(private_rank_layers > 0)")
        device = next(actor.parameters()).device
        if device.type != "cuda":
            raise ValueError("decision graphs need a CUDA actor")
        if actor.config.window or actor.config.style_input:
            raise ValueError("decision graphs need a full-history actor without the style input")
        if torch.is_autocast_enabled() or any(p.dtype != torch.float32 for p in actor.parameters()):
            raise ValueError("decision graphs require FP32 weights with autocast disabled")
        if min(max_entries, max_candidates, warmup, admit_after) < 1:
            raise ValueError("graph limits and warmup must be positive")
        self.actor = actor
        self.device = device
        self.max_entries, self.max_candidates = max_entries, max_candidates
        self.warmup, self.admit_after = warmup, admit_after
        self.entries: OrderedDict[tuple, _Entry] = OrderedDict()
        self.observed: OrderedDict[tuple, int] = OrderedDict()
        self.buffers: dict[str, Tensor] = {}
        self.layout: tuple | None = None
        self.rows_capacity = self.span_capacity = 0
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.current_stream(device)
        self.side = torch.cuda.Stream(device=device)
        self.signature = storage_signature(actor)
        self._versions = version_signature(actor)
        self._interval_active = False
        self._interval_backend = None
        self.stats = dict(calls=0, hits=0, misses=0, captures=0, evictions=0, invalidations=0,
                          admission_fallbacks=0, ineligible=0, oversized=0, reallocations=0,
                          intervals=0, full_refreshes=0, inplace_refreshes=0)

    # -- bookkeeping ------------------------------------------------------------

    @property
    def bytes(self) -> int:
        """Shared buffer bytes plus graph outputs (the shared pool is not included)."""
        shared = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                  for t in self.buffers.values()}
        outputs = sum(e.output.untyped_storage().nbytes() for e in self.entries.values()
                      if e.output is not None)
        return sum(shared.values()) + outputs

    def metrics(self) -> dict:
        families = {}
        for key in self.entries:
            families[key[0]] = families.get(key[0], 0) + 1
        return dict(self.stats, entries=len(self.entries), entry_families=families,
                    buffer_bytes=self.bytes, rows_capacity=self.rows_capacity,
                    span_capacity=self.span_capacity, max_entries=self.max_entries,
                    max_candidates=self.max_candidates, capture_scope="decision_log_probs",
                    interval_active=self._interval_active)

    def _reset_graphs(self) -> None:
        if self.entries:
            torch.cuda.synchronize(self.device)
            for entry in self.entries.values():
                entry.graph.reset()
            self.entries.clear()
            self.pool = torch.cuda.graph_pool_handle()
        self.observed.clear()

    def clear(self) -> None:
        self.end_interval()
        self._reset_graphs()

    def _evict(self) -> None:
        torch.cuda.synchronize(self.device)
        _, entry = self.entries.popitem(last=False)
        entry.graph.reset()
        self.stats["evictions"] += 1

    def _full_refresh(self) -> None:
        if torch.cuda.current_stream(self.device) != self.stream:
            raise ValueError("graph replay must stay on its original CUDA stream")
        if torch.is_autocast_enabled():
            raise ValueError("decision graphs require CUDA autocast disabled")
        signature = storage_signature(self.actor)
        versions = version_signature(self.actor)
        if signature != self.signature:
            self._reset_graphs()
            self.signature = signature
            self.stats["invalidations"] += 1
        elif versions != self._versions:
            self.stats["inplace_refreshes"] += 1
        self._versions = versions
        self.stats["full_refreshes"] += 1

    def _refresh(self) -> None:
        if not self._interval_active:
            self._full_refresh()
            return
        if torch.cuda.current_stream(self.device) != self.stream:
            raise ValueError("graph replay must stay on its original CUDA stream")
        if torch.is_autocast_enabled():
            raise ValueError("decision graph intervals require CUDA autocast disabled")
        if interval_backend_signature() != self._interval_backend:
            raise RuntimeError("numerical backend changed during a frozen collection interval")

    @torch.no_grad()
    def begin_interval(self) -> None:
        """Validate once; the actor's storage and structure stay fixed until end_interval()."""
        if self._interval_active:
            raise RuntimeError("nested collection intervals are unsupported")
        self._full_refresh()
        self._interval_backend = interval_backend_signature()
        self._interval_active = True
        self.stats["intervals"] += 1

    def end_interval(self) -> None:
        self._interval_active = False
        self._interval_backend = None

    # -- shared buffers ---------------------------------------------------------

    def _eligible(self, inputs: DecisionInputs, encoded: Tensor | None) -> bool:
        streams = inputs.streams
        if not (encoded is not None and encoded.dtype == torch.float32 and encoded.ndim == 3
                and inputs.one_decision_per_stream and inputs.match_groups is None
                and inputs.style is None and inputs.obs_mask_prob is None
                and inputs.round_index is not None and streams is not None
                and streams.pos_seat is not None and streams.pos_round is not None
                and encoded.shape[0] == inputs.decisions and len(inputs.cand) > 0
                and encoded.shape[1] > 0
                and streams.pos_seat.shape[1] >= encoded.shape[1]
                and streams.pos_round.shape[1] >= encoded.shape[1]):
            return False
        kv = streams.decoder_kv
        return kv is None or (self.actor.private_decoder is not None
                              and kv.shape[2] == inputs.decisions
                              and kv.shape[4] == encoded.shape[1])

    def _layout(self, inputs: DecisionInputs, encoded: Tensor) -> tuple:
        streams, kv = inputs.streams, inputs.streams.decoder_kv
        return (inputs.obs.dtype, inputs.obs.shape[1], inputs.cand.dtype, inputs.cand.shape[1],
                streams.pos_seat.dtype, streams.pos_round.dtype, inputs.seat.dtype,
                inputs.prefix.dtype, inputs.round_index.dtype,
                None if kv is None else (kv.dtype, kv.shape[0], kv.shape[1], kv.shape[3],
                                         kv.shape[5]),
                encoded.shape[2])

    def _reserve(self, inputs: DecisionInputs, encoded: Tensor, rows: int, span: int) -> None:
        layout = self._layout(inputs, encoded)
        if (layout == self.layout and rows <= self.rows_capacity
                and span <= self.span_capacity):
            return
        if self.buffers and layout == self.layout:
            # Grow in larger steps: histories lengthen over the first steps.
            if rows > self.rows_capacity:
                rows = row_bucket(max(rows, 2 * self.rows_capacity) - 1)
            rows = max(rows, self.rows_capacity)
            if span > self.span_capacity:
                span = span_bucket(max(span, int(1.5 * self.span_capacity)))
            span = max(span, self.span_capacity)
        if self.buffers:
            self.stats["reallocations"] += 1
        self._reset_graphs()
        self.buffers = {}
        torch.cuda.synchronize(self.device)
        streams, kv, device = inputs.streams, inputs.streams.decoder_kv, self.device
        cands = candidate_bucket(self.max_candidates)
        b = dict(
            obs=torch.zeros((rows, inputs.obs.shape[1]), dtype=inputs.obs.dtype, device=device),
            seat=torch.zeros(rows, dtype=inputs.seat.dtype, device=device),
            prefix=torch.zeros(rows, dtype=inputs.prefix.dtype, device=device),
            round_index=torch.zeros(rows, dtype=inputs.round_index.dtype, device=device),
            pos_seat=torch.zeros((rows, span), dtype=streams.pos_seat.dtype, device=device),
            pos_round=torch.zeros((rows, span), dtype=streams.pos_round.dtype, device=device),
            match_index=torch.arange(rows, dtype=torch.long, device=device),
            state=torch.zeros((rows, self.actor.config.state_width), dtype=torch.float32,
                              device=device),
            cand=torch.zeros((cands, inputs.cand.shape[1]), dtype=inputs.cand.dtype,
                             device=device),
            cand_rows=torch.zeros(cands, dtype=torch.long, device=device),
        )
        if kv is not None:
            # The paged cache hands out [layers, 2, B, heads, S, depth] as a
            # permuted view of [B, S, layers, 2, heads, depth]; keep that layout.
            layers, _, _, heads, _, depth = kv.shape
            b["decoder_kv"] = torch.zeros((rows, span, layers, 2, heads, depth), dtype=kv.dtype,
                                          device=device).permute(2, 3, 0, 4, 1, 5)
        else:
            b["encoded"] = torch.zeros((rows, span, encoded.shape[2]), dtype=encoded.dtype,
                                       device=device)
        self.buffers, self.layout = b, layout
        self.rows_capacity, self.span_capacity = rows, span

    def _fill(self, inputs: DecisionInputs, encoded: Tensor, cands: int, rows: int) -> None:
        b, streams = self.buffers, inputs.streams
        n, span, count = inputs.decisions, encoded.shape[1], len(inputs.cand)
        b["obs"][:n].copy_(inputs.obs)
        b["seat"][:n].copy_(inputs.seat)
        b["prefix"][:n].copy_(inputs.prefix)
        b["round_index"][:n].copy_(inputs.round_index)
        b["pos_seat"][:n, :span].copy_(streams.pos_seat[:, :span])
        b["pos_round"][:n, :span].copy_(streams.pos_round[:, :span])
        if "decoder_kv" in b:
            b["decoder_kv"][:, :, :n, :, :span].copy_(streams.decoder_kv)
        else:
            b["encoded"][:n, :span].copy_(encoded)
        b["cand"][:count].copy_(inputs.cand)
        b["cand_rows"][:count].copy_(inputs.rows)
        # Padding candidates belong to the spare last row of this bucket.
        b["cand_rows"][count:cands].fill_(rows - 1)

    # -- the two forward pieces -------------------------------------------------

    def _state_forward(self, rows: int, span: int) -> None:
        """Decision states of the first ``rows`` buffer rows into ``buffers['state']``."""
        b, actor = self.buffers, self.actor
        kv = b.get("decoder_kv")
        if kv is not None:
            kv = kv[:, :, :rows, :, :span]
            # The decoder reads only the memory's shape when K/V are cached.
            encoded = b["state"].new_zeros(()).expand(rows, span, actor.config.width)
        else:
            encoded = b["encoded"][:rows, :span]
        streams = StreamBatch(tokens=None, rounds=None, phases=None, lengths=None,
                              pos_seat=b["pos_seat"][:rows, :span],
                              pos_round=b["pos_round"][:rows, :span], decoder_kv=kv)
        inputs = DecisionInputs(streams=streams, match_index=b["match_index"][:rows],
                                prefix=b["prefix"][:rows], obs=b["obs"][:rows],
                                seat=b["seat"][:rows], cand=b["cand"][:0], offsets=None,
                                one_decision_per_stream=True,
                                round_index=b["round_index"][:rows])
        b["state"][:rows].copy_(actor.decision_states(encoded, inputs))

    def _candidate_forward(self, rows: int, cands: int) -> Tensor:
        """Log-probabilities ``[cands]`` of the first ``cands`` buffer candidates."""
        b = self.buffers
        cand_rows = b["cand_rows"][:cands]
        logits = self.actor.candidate_logits(b["state"][:rows], b["cand"][:cands], None,
                                             rows=cand_rows, obs=b["obs"][:rows])
        return segment_log_softmax(logits, cand_rows, rows)

    # -- inference --------------------------------------------------------------

    @torch.no_grad()
    def log_probs(self, inputs: DecisionInputs, encoded: Tensor | None) -> Tensor:
        """FP32 log-probability of every candidate, ``[len(inputs.cand)]``."""
        self._refresh()
        self.stats["calls"] += 1
        if not self._eligible(inputs, encoded):
            self.stats["ineligible"] += 1
            return self.actor.candidate_log_probs(inputs, encoded=encoded)
        count = len(inputs.cand)
        if count > self.max_candidates:
            self.stats["oversized"] += 1
            return self.actor.candidate_log_probs(inputs, encoded=encoded)
        rows, span, cands = (row_bucket(inputs.decisions), span_bucket(encoded.shape[1]),
                             candidate_bucket(count))
        self._reserve(inputs, encoded, rows, span)
        self._fill(inputs, encoded, cands, rows)
        self._run(("state", rows, span), lambda: self._state_forward(rows, span))
        out = self._run(("cand", rows, cands), lambda: self._candidate_forward(rows, cands))
        return out[:count]

    def _run(self, key: tuple, forward: Callable[[], Tensor | None]) -> Tensor | None:
        entry = self.entries.get(key)
        if entry is not None:
            self.stats["hits"] += 1
            self.entries.move_to_end(key)
            entry.graph.replay()
            return entry.output
        self.stats["misses"] += 1
        seen = self.observed.pop(key, 0) + 1
        self.observed[key] = seen
        while len(self.observed) > 4 * self.max_entries:
            self.observed.popitem(last=False)
        if seen < self.admit_after:
            self.stats["admission_fallbacks"] += 1
            return forward()
        while len(self.entries) >= self.max_entries:
            self._evict()
        entry = self._capture(forward)
        self.entries[key] = entry
        self.observed.pop(key, None)
        self.stats["captures"] += 1
        return entry.output

    def _capture(self, forward: Callable[[], Tensor | None]) -> _Entry:
        # Warm-up writes the same buffers the graph will; their values are
        # recomputed by the replay below.
        self.side.wait_stream(self.stream)
        with torch.cuda.stream(self.side):
            for _ in range(self.warmup):
                forward()
        self.stream.wait_stream(self.side)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=self.pool, stream=self.side):
                output = forward()
            graph.replay()
        except Exception:
            torch.cuda.synchronize(self.device)
            graph.reset()
            raise
        return _Entry(graph, output, storage_references(self.actor))
