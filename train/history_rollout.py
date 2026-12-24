"""Vector rollout for the Borel 1 and 2 history actor.

``HistoryCollector`` drains public events and finished rounds before collecting
the current batch of pending decisions. It lets the seat's assigned policy
choose play moves and uses the engine's fixed tribute heuristic by default.
With ``tribute_policy="learned"`` the policy also chooses exchange cards when
it has more than one candidate.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterator, Sequence
import time

import gd
import numpy as np
import torch

# Preserve the rollout API for the history learner, evaluators and diagnostics.
from train.common.buffer import (  # noqa: F401
    EXCHANGE_PHASES, HIDDEN_DIM, PLAY_PHASE, ROW_FIELDS, TRAINING_FIELDS,
    MatchEventStore, SequenceRolloutBuffer, TrainingBatch, Trajectory,
    balance_full_batches, compute_gae, ragged_index,
)
from train.common.inputs import DecisionInputs, StreamBatch
from train.history_decoder import POS_ROUND_LIMIT
from train.history_model import HistoryActor, require_history_actor
from train.history_snapshot_layout import LAYOUT_FIELDS
from train.history_transfers import download_tensors as _download_tensors, feature_rows, upload_arrays
from train.public_history import PublicStream

LEARNER = 0     # policy identity of the collecting learner in a seat assignment
NUM_SEATS = 4


SeatPolicy = Callable[[int, int], Sequence[int]]


def all_learner(env_id: int, match_id: int) -> Sequence[int]:
    """Default seat assignment: current-policy copies in all four seats."""
    return (LEARNER,) * NUM_SEATS


# CollectStats fields written only in profile mode (timings and call shapes);
# everything else must be identical with profiling on and off.
PROFILE_STATS = ("phase_seconds", "group_phase_seconds", "policy_call_rows",
                 "candidate_stats")


@dataclass
class CollectStats:
    steps: int = 0
    decisions: int = 0          # pending rows stepped (all seats, all phases)
    learner_rows: int = 0       # rows stored for PPO
    rounds: int = 0
    matches: int = 0
    team0_return: float = 0.0   # sum of seat_return[0] over finished rounds (zero-sum: team 1 is its negative)
    gain: float = 0.0           # sum of RoundResult.gain (levels won) over finished rounds
    prefix_sum: int = 0
    prefix_max: int = 0
    # Route A only: positions the private decoder reads per learner row
    # (summaries of finished rounds plus the current round's events).
    effective_prefix_sum: int = 0
    effective_prefix_max: int = 0
    phase_seconds: dict[str, float] = field(default_factory=dict)
    # Profile mode only: the per-call phases split by identity group ("learner",
    # "snapshot"), a histogram {rows per policy call: calls} per group, and
    # candidate/snapshot-padding totals under the real training distribution.
    group_phase_seconds: dict[str, dict[str, float]] = field(default_factory=dict)
    policy_call_rows: dict[str, dict[int, int]] = field(default_factory=dict)
    candidate_stats: dict[str, int] = field(default_factory=dict)
    policy_batches: int = 0

    @property
    def mean_prefix(self) -> float:
        return self.prefix_sum / self.learner_rows if self.learner_rows else 0.0

    @property
    def mean_effective_prefix(self) -> float:
        return self.effective_prefix_sum / self.learner_rows if self.learner_rows else 0.0


@dataclass
class _PolicyBatch:
    identity: int
    rows: np.ndarray
    keys: list[tuple[int, int]]
    streams: list[PublicStream]
    one_decision_per_stream: bool
    max_candidates: int


@dataclass
class _StepRows:
    """One vector step's pending rows as host arrays (collector-internal)."""
    env_id: np.ndarray
    match_id: np.ndarray
    round_index: np.ndarray
    seat: np.ndarray
    phase: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray
    obs: np.ndarray
    cand: np.ndarray
    hidden: np.ndarray
    choices: np.ndarray           # engine greedy choice, replaced on play rows
    logp: np.ndarray
    prefix: np.ndarray            # public tokens each row may read
    identities: np.ndarray        # policy identity of each row's seat
    acting: np.ndarray | None = None   # learner play rows: stored for PPO
    policy: np.ndarray | None = None   # rows a policy chooses (all identities)
    rule_choice: np.ndarray | None = None   # learned tribute: greedy_choice before replacement
    effective_prefix: np.ndarray | None = None  # length of the compact round context
    top_log_probs: np.ndarray | None = None  # branch points: learner rows' two best [n, 2]
    cand_probs: np.ndarray | None = None     # VRPO: learner rows' full candidate probabilities [sum_k]


@dataclass
class _StepPlan:
    """Identity groups of one step and their inputs in upload order."""
    groups: list[_PolicyBatch] = field(default_factory=list)   # own actor call each
    merged: list[_PolicyBatch] = field(default_factory=list)   # one merged snapshot call
    host_fields: list[np.ndarray] = field(default_factory=list)
    layout: Any = None
    merged_actors: list[HistoryActor] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)


class _PhaseTimer:
    """Profile mode: synchronized wall time per phase (and per identity group)."""

    def __init__(self, stats: CollectStats, device: torch.device, enabled: bool) -> None:
        self.stats, self.device, self.enabled = stats, device, enabled
        self.stamp = time.perf_counter() if enabled else 0.0

    def __call__(self, name: str, group: str | None = None) -> None:
        if not self.enabled:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        phases = self.stats.phase_seconds
        phases[name] = phases.get(name, 0.0) + now - self.stamp
        if group is not None:
            split = self.stats.group_phase_seconds.setdefault(group, {})
            split[name] = split.get(name, 0.0) + now - self.stamp
        self.stamp = now


class HistoryCollector:
    """Vector rollout of the history actor, tribute by the engine's rule
    (``tribute_policy="heuristic"``) or by the policies (``"learned"``).

    ``env`` must have been built with ``log_public_actions=True`` and a
    ``log_env_limit`` covering every environment; ``reset()`` is called once,
    lazily, on the first step. ``seat_policy(env_id, match_id)`` records the
    policy identity of each seat when a match starts; only rows of the
    ``LEARNER`` identity are stored. ``resolve_policy`` supplies frozen history
    actors for the other identities; missing identities fail explicitly.
    Every identity samples with ``HistoryActor.act``; with ``snapshot_greedy``
    frozen snapshot seats take its argmax instead: they then play their highest-scored candidate, draw nothing from
    the generator, and their stored log-probability is that candidate's.
    ``reuse_cache_lengths`` reuses uploaded prefixes for matching KV metadata;
    disable it to compare against the original separate lengths upload.
    ``batch_snapshot_policies`` (opt-in) evaluates all non-learner identities'
    play rows of a vector step in one merged actor call over stacked head
    weights (``train.history_snapshot_batch``). Each identity's public KV cache
    still encodes its own streams; the learner's call, rows and sampling are
    unchanged. Snapshot uniforms are
    drawn per identity in identity order after the learner, as before, so the
    generator advances identically; snapshot log-probabilities carry FP32
    reduction-order noise (acceptance tier 2). It may be switched between
    ``collect`` calls. ``batch_snapshot_encoder`` (opt-in, with the merged
    call and ``paged_cache``) also encodes those identities' public streams in
    one pass per step over stacked encoder weights
    (``train.history_paged_cache.merged_encode``), again tier 2 on snapshot
    seats only by default. ``joint_learner`` optionally includes the learner
    in that batch (also tier 2). It uses its own slot, KV entries and draws,
    including when the snapshot seats play greedily.
    ``prefill_learner_cache`` (opt-in, with the KV cache) rebuilds
    the learner's public cache for every current match at the start of
    ``collect`` in one batched pass per prefill chunk; without it each stream
    is rebuilt by the first step whose learner row reads it, in passes of its
    own. Same function of the same tokens in different batches: FP32
    reduction-order noise on learner seats (tier 2).
    """

    def __init__(self, env: Any, actor: HistoryActor, store: MatchEventStore,
                 buffer: SequenceRolloutBuffer, generator: torch.Generator | None = None,
                 device: str | torch.device = "cpu", seat_policy: SeatPolicy = all_learner,
                 record_choices: bool = False,
                 resolve_policy: Callable[[int], HistoryActor] | None = None,
                 assignment_log: Callable[[dict], None] | None = None,
                 identity_update: Callable[[int], int] | None = None,
                 kv_cache: bool = False, profile: bool = False,
                 reuse_cache_lengths: bool = True,
                 batch_snapshot_policies: bool = False,
                 paged_cache: bool = False,
                 batch_snapshot_encoder: bool = False,
                 joint_learner: bool = False,
                 grouped_router: bool = False,
                 page_span: bool = False,
                 prefill_learner_cache: bool = False, triton_paged_attention: bool = False,
                 decoder_kv_cache: bool = False, compact_snapshot_kv: bool = False,
                 snapshot_decoder_kv_cache: bool = False,
                 factor_scorer_input: bool = False,
                 candidate_router_triton: bool = False,
                 snapshot_greedy: bool = False,
                 tribute_policy: str = "heuristic", *,
                 grouped_graph: bool = False,
                 reserve_slots: bool = False,
                 short_graph: bool = False,
                 fused_readout: bool = False,
                 fused_residual: bool = False,
                 live_norm: bool = False,
                 grouped_tiles: bool = False,
                 rank_graph: bool = False,
                 early_ranks: bool = False,
                 append_graph: bool = False,
                 host_bytes: bool = False,
                 decoder_graph: bool = False, compact_context: bool = False,
                 router_columns: bool = False, summary_graph: bool = False,
                 summary_pages: bool = False) -> None:
        require_history_actor(actor)
        if tribute_policy not in ("heuristic", "learned"):
            raise ValueError("tribute_policy must be 'heuristic' or 'learned'")
        # "learned": every identity's policy also chooses Tribute/BackTribute cards
        # when it has two or more candidates, and the learner's such rows are PPO
        # rows. A single forced candidate keeps greedy_choice (0) and is not stored.
        self.tribute_policy = tribute_policy
        self.host_bytes = host_bytes
        self.env = env
        self.actor = actor
        self.store = store
        self.buffer = buffer
        self.generator = generator
        self.device = torch.device(device)
        self.seat_policy = seat_policy
        self.resolve_policy = resolve_policy
        self.assignment_log = assignment_log
        # Critic seat input (critic_seat_identity): per match, the update each seat's
        # frozen snapshot was taken at, -1 for the learner. Kept for the two previous
        # matches of an environment as well, whose rows can still await the learner.
        self.identity_update = identity_update
        self.seat_updates: dict[tuple[int, int], np.ndarray] = {}
        self.seat_lookup_misses = 0
        if actor.config.candidate_router_rounds > 0:
            if factor_scorer_input:
                raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
        self.round_summary = actor.config.round_summary_tokens > 0
        # Per environment, summaries replace the same public prefix for every seat of a round.
        self._round_offset: dict[int, tuple[PublicStream, int, int, int]] = {}
        if self.round_summary:
            if batch_snapshot_policies and not kv_cache:
                raise ValueError("merged snapshot inference of a round-summary actor needs "
                                 "the rollout KV cache")
        if paged_cache and not kv_cache:
            raise ValueError("the paged KV cache requires the KV cache")
        if batch_snapshot_encoder and not paged_cache:
            raise ValueError("merged snapshot encoding requires the paged KV cache")
        if page_span and not paged_cache:
            raise ValueError("page-padded spans require the paged KV cache")
        if prefill_learner_cache and not kv_cache:
            raise ValueError("learner cache prefill requires the KV cache")
        self.prefill_learner_cache = bool(prefill_learner_cache)
        self.kv_cache = kv_cache
        self.reuse_cache_lengths = reuse_cache_lengths
        self.paged_cache = paged_cache
        self.kv_pool = None             # shared by the snapshot identities' paged caches
        self.learner_pool = None        # the learner's own pages, returned before each learn
        self.batch_snapshot_encoder = bool(batch_snapshot_encoder)
        if joint_learner and not (batch_snapshot_encoder and batch_snapshot_policies and
                                  kv_cache and decoder_kv_cache == snapshot_decoder_kv_cache):
            raise ValueError("joint_learner needs merged, paged inference with matching decoder caches")
        self.joint_learner = bool(joint_learner)
        self.grouped_router = bool(grouped_router)
        self.grouped_graph = bool(grouped_graph)
        if reserve_slots and not grouped_graph:
            raise ValueError("reserve_slots needs the grouped CUDA graph")
        self.reserve_slots = bool(reserve_slots)
        self.short_graph = bool(short_graph)
        self.fused_readout = bool(fused_readout)
        self.fused_residual = bool(fused_residual)
        self.live_norm = bool(live_norm)
        if short_graph and not grouped_graph:
            raise ValueError("short_graph needs grouped_graph")
        self.grouped_tiles = bool(grouped_tiles)
        if grouped_tiles and not grouped_router:
            raise ValueError("grouped_tiles needs grouped inference")
        self.router_columns = bool(router_columns)
        if router_columns and not grouped_router:
            raise ValueError("router_columns needs grouped inference")
        self.summary_graph = bool(summary_graph)
        if summary_graph and not (grouped_router and batch_snapshot_encoder
                                  and actor.config.round_summary_tokens):
            raise ValueError("summary_graph needs grouped public round summaries")
        self.summary_pages = bool(summary_pages)
        if summary_pages:
            from train.history_summary_pages import require_page_stack
            if not summary_graph or not snapshot_decoder_kv_cache:
                raise ValueError("summary_pages needs the summary graph and snapshot decoder cache")
            require_page_stack(self.device)
        self.rank_graph = bool(rank_graph)
        if early_ranks and not (rank_graph and batch_snapshot_encoder and kv_cache and paged_cache
                                and snapshot_decoder_kv_cache and actor.config.private_decoder_layers
                                and actor.config.grid_layers):
            raise ValueError("early_ranks requires the rank graph and merged decoder and grid pages")
        self.early_ranks = bool(early_ranks)
        self.decoder_graph = bool(decoder_graph)
        if decoder_graph and not (grouped_router and batch_snapshot_encoder
                                  and snapshot_decoder_kv_cache and actor.config.round_summary_tokens):
            raise ValueError("decoder_graph needs grouped round-summary decoder pages")
        self.append_graph = bool(append_graph)
        if append_graph and not (grouped_router and batch_snapshot_encoder and triton_paged_attention):
            raise ValueError("append_graph needs the grouped Triton paged encoder")
        if rank_graph and not (grouped_router and actor.config.private_rank_layers):
            raise ValueError("rank_graph needs grouped rank inference")
        if grouped_graph and not (grouped_router and actor.config.grid_layers
                                  and actor.config.private_decoder_layers):
            raise ValueError("grouped_graph needs grouped grid inference and a private decoder")
        if grouped_router and not (batch_snapshot_policies and candidate_router_triton):
            raise ValueError("grouped_router requires merged inference and Triton router attention")
        self.page_span = bool(page_span)
        self.compact_context = bool(compact_context)
        if compact_context and not (triton_paged_attention and actor.config.round_summary_tokens == 4
                                    and actor.config.max_rounds == 16):
            raise ValueError("compact_context needs Triton pages and 16 x 4 summaries")
        self.triton_paged_attention = triton_paged_attention
        self.decoder_kv_cache = decoder_kv_cache
        # The snapshot identities' shared pool also stores their decoders' K/V
        # projections, appended with each new public position (opt-in).
        self.snapshot_decoder_kv_cache = bool(snapshot_decoder_kv_cache)
        self.compact_snapshot_kv = compact_snapshot_kv
        self.factor_scorer_input = bool(factor_scorer_input)
        self.candidate_router_triton = bool(candidate_router_triton)
        self.snapshot_greedy = bool(snapshot_greedy)
        if self.candidate_router_triton:
            if actor.config.candidate_router_rounds == 0:
                raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
            from train.history_candidate_router import require_router_triton
            require_router_triton(
                self.device, actor.bos.dtype,
                actor.config.candidate_router_slots,
                actor.config.candidate_router_width // actor.config.candidate_router_heads,
            )
        if (self.grouped_router and torch.backends.cuda.matmul.allow_tf32
                and torch.cuda.get_device_capability(self.device)[0] < 8):
            raise RuntimeError("TF32 grouped projections require NVIDIA Ampere or newer")
        if triton_paged_attention:
            from train.history_paged_attention import require_triton
            if not paged_cache:
                raise ValueError("Triton paged attention requires a paged cache")
            require_triton(self.device, actor.bos.dtype, actor.config.width // actor.config.heads)
        if (decoder_kv_cache or snapshot_decoder_kv_cache) and not (
                paged_cache and actor.private_decoder is not None):
            raise ValueError("decoder K/V cache requires a paged cache and private decoder")
        if compact_snapshot_kv and actor.private_decoder is None:
            raise ValueError("compact snapshot K/V requires a private decoder")
        self.batch_snapshot_policies = bool(batch_snapshot_policies)
        self.snapshot_heads = None      # stacked snapshot heads, created on first merged step
        self.shared_router = None       # optional IPC projection table, only in the DDP collector
        if self.batch_snapshot_policies:
            from train.history_snapshot_weights import validate_actor
            validate_actor(actor)
        self.profile = profile
        self.caches = {}
        self._frozen_stack: ExitStack | None = None
        self._frozen_caches: set = set()
        # Whether this collection has compared a trusted learner slot with the live weights.
        self._learner_slot_checked = False
        self.policy_decisions: dict[int, int] = {}
        self.assignments: dict[tuple[int, int], np.ndarray] = {}
        self._assignments_changed = False
        self.results: list[Any] = []            # RoundResults drained by the last collect()
        self.choice_log: list[np.ndarray] | None = [] if record_choices else None
        self.started = False
        self.version = 0
        # Branch learning: ``observe(collector, rows, first_buffer_row)`` sees every
        # step's rows before env.step (train.history_branch.BranchSampler); None is off.
        self.branch_sampler = None
        # Online VRPO: store every learner row's full candidate probability table.
        self.store_cand_probs = False

    def cache_metrics(self) -> dict:
        metrics = dict(bytes=sum(c.bytes for c in self.caches.values()),
                       entries=sum(len(c.entries) for c in self.caches.values()),
                       encoded_tokens=sum(c.encoded_tokens for c in self.caches.values()),
                       rebuilds=sum(c.rebuilds for c in self.caches.values()),
                       appends=sum(c.appends for c in self.caches.values()))
        pools = [pool for pool in (self.kv_pool, self.learner_pool) if pool is not None]
        if pools:
            metrics.update(pool_reserved_bytes=sum(pool.reserved_bytes for pool in pools),
                           pool_used_pages=sum(pool.used_pages for pool in pools),
                           pool_pages=sum(pool.pages for pool in pools),
                           pool_grows=sum(pool.grows for pool in pools))
        if self.triton_paged_attention:
            metrics["paged_attention_kernel_calls"] = sum(
                cache.attention_kernel_calls for cache in self.caches.values())
        if self.compact_context:
            metrics["compact_context_calls"] = sum(
                cache.compact_context_calls for cache in self.caches.values())
        return metrics

    def invalidate_learner_cache(self) -> None:
        # Fused Adam can change parameters without advancing Tensor._version.
        # Drop the stacked learner copy too, retaining all frozen opponents.
        if self.joint_learner and self.snapshot_heads is not None:
            self.snapshot_heads.slots.pop(LEARNER, None)
        # Release before PPO allocates activations; rebuild with updated weights.
        if LEARNER in self.caches:
            self.caches[LEARNER].clear()
        if self.learner_pool is not None:
            self.learner_pool.reset()

    def _prune_caches(self) -> None:
        active = {}
        for key, seats in self.assignments.items():
            for identity in set(seats.tolist()):
                active.setdefault(identity, set()).add(key)
        for identity in list(self.caches):
            if identity not in active:
                self.caches.pop(identity).clear()   # paged caches return their pages
            else:
                self.caches[identity].prune(active[identity])
        if self.snapshot_heads is not None:
            self.snapshot_heads.retain(set(active) if self.joint_learner else set(active) - {LEARNER})

    def _check_learner_slot(self, trusted) -> None:
        """Refuse to play with a stacked learner copy that the weights have left behind.

        ``trusted`` is the slot record before this collection's first lookup. A
        rewritten slot is current by construction. One that was kept rests on a
        parameter signature that fused Adam does not change, so compare its
        contents once per collection: playing with the previous weights while
        learning on the new ones is otherwise silent.
        """
        heads = self.snapshot_heads
        if trusted is None or heads.slots.get(LEARNER) is not trusted:
            return
        stale = heads.stale(LEARNER, self.actor)
        if stale:
            heads.slots.pop(LEARNER, None)
            raise RuntimeError(
                f"the learner's stacked inference weights are stale ({len(stale)} tensors, "
                f"first {stale[0]!r}): its parameters changed without "
                "invalidate_learner_cache(), so its cached inference state is out of date")

    def snapshot_head_metrics(self) -> dict:
        return self.snapshot_heads.metrics() if self.snapshot_heads is not None else {}

    def _cache(self, identity: int, actor: HistoryActor):
        from train.history_inference import BatchedHistoryCache
        cache = self.caches.get(int(identity))
        if cache is None or cache.actor is not actor:
            if cache is not None:
                cache.clear()
            # Paged K/V storage uses Torch attention or the optional Triton backend.
            if self.paged_cache:
                from train.history_paged_cache import KVPagePool, PagedHistoryCache
                # Merged attention indexes one physical page pool. Entries
                # and invalidation remain separate for every identity.
                separate = int(identity) == LEARNER and not self.joint_learner
                name = "learner_pool" if separate else "kv_pool"
                if getattr(self, name) is None:
                    cached = (self.decoder_kv_cache if int(identity) == LEARNER
                              else self.snapshot_decoder_kv_cache)
                    layers = actor.config.private_decoder_layers if cached else 0
                    setattr(self, name, KVPagePool.for_actor(actor, decoder_layers=layers,
                                                             device=self.device))
                # Pages live on the rollout device even when a merged-encoded
                # snapshot's actor stays on the CPU (its stacked copy encodes).
                cache = PagedHistoryCache(actor, getattr(self, name), page_span=self.page_span,
                                          attention_backend="triton" if self.triton_paged_attention else None,
                                          compact_context=self.compact_context,
                                          device=self.device)
            else:
                cache = BatchedHistoryCache(actor)
            self.caches[int(identity)] = cache
        if self._frozen_stack is not None and cache not in self._frozen_caches:
            self._frozen_stack.enter_context(cache.frozen_weights())
            self._frozen_caches.add(cache)
        return cache

    @contextmanager
    def frozen_weights(self):
        """Trainer-owned scope: weights stay fixed until collection finishes.

        Register caches lazily, including newly encountered snapshot identities.
        Retain exit checks for caches pruned or replaced during collection.
        Custom collectors need not enter this scope: their policy callbacks may
        still mutate weights between steps, with ordinary per-encode checks.
        """
        if self._frozen_stack is not None:
            raise RuntimeError("nested frozen-weight collection is unsupported")
        try:
            with ExitStack() as stack:
                self._frozen_stack = stack
                yield self
        finally:
            self._frozen_stack = None
            self._frozen_caches.clear()

    @torch.no_grad()
    def _prefill_learner(self, stats: CollectStats) -> None:
        """Encode every current match with a learner seat up to its drained
        events, all streams together. Events still pending in the engine are
        appended by the steps, as always."""
        mark = _PhaseTimer(stats, self.device, self.profile)
        keys = [key for key, seats in self.assignments.items()
                if (seats == LEARNER).any() and key in self.store.streams]
        if keys:
            streams = [self.store.streams[key] for key in keys]
            # Only prefill through the last observed event. A decision starting
            # a new round will advance the entry normally, even with no events.
            rounds = ([int(s.rounds[s.prefix - 1]) if s.prefix else 0 for s in streams]
                      if self.round_summary else None)
            self._cache(LEARNER, self.actor).prefill(keys, streams, rounds)
        mark("learner_prefill", "learner")

    def transfer_metrics(self) -> dict:
        return {str(identity): dict(cache.copy_stats) for identity, cache in self.caches.items()
                if hasattr(cache, "copy_stats")}

    def assignment(self, env_id: int, match_id: int) -> np.ndarray:
        key = (int(env_id), int(match_id))
        seats = self.assignments.get(key)
        if seats is None:
            seats = np.asarray(list(self.seat_policy(*key)), np.int64)
            if seats.shape != (NUM_SEATS,):
                raise ValueError("a seat assignment names four policies")
            if (seats < 0).any():
                raise ValueError("negative policy identity")
            if (seats != LEARNER).any() and self.resolve_policy is None:
                raise NotImplementedError("snapshot seats require a policy resolver")
            for identity in set(seats.tolist()) - {LEARNER}:
                if not isinstance(self.resolve_policy(identity), HistoryActor):
                    raise TypeError("training seats require a HistoryActor")
            seats.setflags(write=False)
            self.assignments[key] = seats
            self._assignments_changed = True
            if self.assignment_log is not None:
                self.assignment_log(dict(event="assignment", env=key[0], match=key[1],
                                         version=self.version, seats=seats.tolist()))
            stale = [k for k in self.assignments if k[0] == key[0] and k[1] < key[1]]
            for k in stale:
                del self.assignments[k]
            if self.identity_update is not None:
                self.seat_updates[key] = np.asarray(
                    [-1 if identity == LEARNER else int(self.identity_update(identity))
                     for identity in seats.tolist()], np.int64)
                older = sorted(k for k in self.seat_updates if k[0] == key[0] and k[1] < key[1])
                for k in older[:-2]:
                    del self.seat_updates[k]
        return seats

    def seat_features(self, env: np.ndarray, match: np.ndarray, seat: np.ndarray,
                      version: np.ndarray) -> np.ndarray:
        """The critic's seat input (``train.history_candidates.seat_features``) of
        stored rows. A match this collector no longer knows reads as all-learner
        and is counted in ``seat_lookup_misses``."""
        from train.history_candidates import seat_features
        learner = np.full(NUM_SEATS, -1, np.int64)
        updates = np.empty((len(seat), NUM_SEATS), np.int64)
        for i, key in enumerate(zip(np.asarray(env).tolist(), np.asarray(match).tolist())):
            found = self.seat_updates.get(key)
            if found is None:
                self.seat_lookup_misses += 1
                found = learner
            updates[i] = found
        return seat_features(seat, version, updates)

    @torch.no_grad()
    def _encode_streams(self, group: _PolicyBatch, actor: HistoryActor,
                        uploaded_prefix: torch.Tensor, prefix: np.ndarray,
                        decoder_kv: bool = True, round_index: np.ndarray | None = None
                        ) -> tuple[StreamBatch, torch.Tensor | None]:
        """A group's public streams: ``(metadata, encoded)`` through the KV cache,
        or the raw ``StreamBatch`` and ``None`` without it. ``decoder_kv=False``
        leaves cached decoder K/V in the pages (the merged step reads it there).
        A round-summary actor's cache returns compact contexts and needs the
        step's ``round_index`` (one decision per stream)."""
        if not self.kv_cache:
            return StreamBatch.from_streams(group.streams, self.device), None
        lengths_hint = {}
        if self.round_summary:
            lengths_hint["decision_rounds"] = round_index[group.rows].tolist()
        elif self.reuse_cache_lengths and group.one_decision_per_stream:
            # With distinct keys, insertion order makes decision rows and
            # streams identical. Check the original host values before reusing
            # the prefix upload as stream metadata.
            host_lengths = tuple(prefix[group.rows].tolist())
            if host_lengths == tuple(stream.prefix for stream in group.streams):
                lengths_hint = dict(preuploaded_lengths=uploaded_prefix,
                                    host_lengths=host_lengths)
        if not decoder_kv:
            lengths_hint["decoder_kv"] = False
        return self._cache(group.identity, actor).encode(group.keys, group.streams,
                                                         **lengths_hint)

    @torch.no_grad()
    def _merged_snapshot_step(self, plan: _StepPlan, fields: dict[str, torch.Tensor],
                              prefix: np.ndarray, mark: _PhaseTimer,
                              round_index: np.ndarray | None = None):
        """Per-identity public encodes into one padded memory (or one merged
        encode), then one merged actor call and one Gumbel-max draw per row
        (uniforms per identity)."""
        from train.history_snapshot_batch import merged_greedy, merged_log_probs, merged_sample
        layout, groups, actors = plan.layout, plan.merged, plan.merged_actors
        width = self.actor.config.width
        need_pos = self.actor.config.private_decoder_layers > 0
        # Snapshot decoder K/V cached in the shared pool (snapshot_decoder_kv_cache):
        # read per layer from the pages instead of projected from memory each step.
        cached_kv = need_pos and self.kv_cache and self.paged_cache and self.snapshot_decoder_kv_cache
        has_grid = self.actor.config.grid_layers > 0
        cached_grid_kv = has_grid and cached_kv
        need_memory = not (cached_kv and (not has_grid or cached_grid_kv))
        decoder_kv = grid_kv = None
        memory = None
        pos_seat = pos_round = None
        pos_limit = POS_ROUND_LIMIT if self.round_summary else self.actor.config.max_rounds
        load_public = None
        if self.batch_snapshot_encoder and self.kv_cache:
            from train.history_paged_cache import merged_encode
            parts = [(self._cache(group.identity, actor), group.keys, group.streams, slot)
                     for group, actor, slot in zip(groups, actors, plan.slots)]
            rounds = (np.concatenate([round_index[group.rows] for group in groups]).tolist()
                      if self.round_summary else None)
            if self.early_ranks:
                # Bind only the original public inputs. The private outputs
                # never leave the scoring call or enter the public page pool.
                encode = partial(merged_encode, parts, self.snapshot_heads, layout.length,
                                 return_pos=need_pos, return_decoder_kv=cached_kv, rounds=rounds,
                                 grouped=self.grouped_router, return_grid_kv=cached_grid_kv,
                                 need_memory=need_memory)

                def load_public():
                    mark("private_ranks", "snapshot")
                    encoded = encode()
                    mark("public_cache_or_collation", "snapshot")
                    return encoded
            else:
                encoded = merged_encode(parts, self.snapshot_heads, layout.length,
                                        return_pos=need_pos, return_decoder_kv=cached_kv,
                                        rounds=rounds, grouped=self.grouped_router,
                                        return_grid_kv=cached_grid_kv, need_memory=need_memory)
                if cached_grid_kv:
                    memory, pos_seat, pos_round, decoder_kv, grid_kv = encoded
                elif cached_kv:
                    memory, pos_seat, pos_round, decoder_kv = encoded
                elif need_pos:
                    memory, pos_seat, pos_round = encoded
                else:
                    memory = encoded
                mark("public_cache_or_collation", "snapshot")
            groups = ()     # merged encoding owns all public streams
        if groups and need_pos:
            from train.history_decoder import extract_stream_pos
        for group, actor, (begin, end), (first, last) in zip(
                groups, actors, layout.group_rows, layout.group_streams):
            stream_batch, encoded = self._encode_streams(group, actor, fields["prefix"][begin:end],
                                                         prefix, decoder_kv=not cached_kv,
                                                         round_index=round_index)
            if encoded is None:
                encoded = actor.encode_batch(stream_batch)
            if encoded.dtype != torch.float32 or encoded.shape[0] != last - first:
                raise ValueError("merged snapshot inference needs FP32 memory, one row per stream")
            if memory is None:
                memory = encoded.new_zeros(layout.streams, layout.length, width)
            span = min(layout.length, encoded.shape[1])
            memory[first:last, :span].copy_(encoded[:, :span])
            if need_pos:
                if pos_seat is None:
                    pos_seat = torch.zeros((layout.streams, layout.length), dtype=torch.uint8,
                                           device=memory.device)
                    pos_round = torch.zeros((layout.streams, layout.length), dtype=torch.uint8,
                                            device=memory.device)
                ps_g, pr_g = extract_stream_pos(
                    stream_batch, encoded.shape[1], pos_limit, memory.device
                )
                pos_seat[first:last, :span].copy_(ps_g[:, :span].to(torch.uint8))
                pos_round[first:last, :span].copy_(pr_g[:, :span].to(torch.uint8))
            del encoded
            mark("public_cache_or_collation", "snapshot")
        if cached_kv and decoder_kv is None and load_public is None:
            # Per-identity encodes: every snapshot cache shares kv_pool, so one
            # page gather covers all streams, in layout (identity) order.
            cache = self.caches[groups[0].identity]
            entries = [self.caches[group.identity].entries[key]
                       for group in groups for key in group.keys]
            decoder_kv = cache.decoder_kv_rows(entries, memory.shape[1],
                                               **({"composed": True} if self.round_summary else {}))
            if cached_grid_kv:
                grid_kv = cache.grid_kv_rows(decoder_kv)
            mark("public_cache_or_collation", "snapshot")
        if need_pos:
            log_probs = merged_log_probs(
                self.snapshot_heads, layout, fields, memory,
                pos_seat=pos_seat, pos_round=pos_round, group_slots=plan.slots,
                compact_kv=self.compact_snapshot_kv, decoder_kv=decoder_kv, grid_kv=grid_kv,
                load_public=load_public,
                factor_scorer_input=self.factor_scorer_input,
                candidate_router_triton=self.candidate_router_triton,
                grid_review_four_warps=has_grid and self.actor.grid.review_four_warps,
                grid_review_shared=has_grid and self.actor.grid.review_shared,
                tiled_feedback=self.grouped_router and self.actor.candidate_router.tiled_feedback,
                split_report=self.grouped_router and self.actor.candidate_router.split_report,
                grouped_graph=self.grouped_graph,
                short_graph=self.short_graph,
                fused_readout=self.fused_readout,
                fused_residual=self.fused_residual,
                live_norm=self.live_norm,
                grouped_tiles=self.grouped_tiles,
                rank_graph=self.rank_graph,
                grouped_router=self.grouped_router,
                return_logits=self.snapshot_greedy,
            )
        else:
            log_probs = merged_log_probs(
                self.snapshot_heads, layout, fields, memory,
                group_slots=plan.slots,
                factor_scorer_input=self.factor_scorer_input,
                candidate_router_triton=self.candidate_router_triton,
                tiled_feedback=self.grouped_router and self.actor.candidate_router.tiled_feedback,
                split_report=self.grouped_router and self.actor.candidate_router.split_report,
                grouped_router=self.grouped_router,
                return_logits=self.snapshot_greedy,
            )
        if self.snapshot_greedy:
            # Same rule as HistoryActor.act(greedy=True): wide-trunk and router
            # actors take the argmax of logits, the others of log-probabilities.
            log_probs, logits = log_probs
            scores = logits if (self.snapshot_heads.config.private_hidden
                                or self.snapshot_heads.config.candidate_router_rounds > 0) else log_probs
            # Identities are nonnegative and the groups are sorted. Only
            # the first group can be the learner, which always samples.
            first = plan.merged[0]
            width = first.max_candidates if first.identity == LEARNER else 0
            choice, chosen_logp = merged_greedy(log_probs, scores, layout, fields,
                                                learner_width=width, generator=self.generator)
        else:
            choice, chosen_logp = merged_sample(log_probs, layout, fields, self.generator)
        mark("actor_and_sampling", "snapshot")
        return choice, chosen_logp.float()

    # -- one vector step, in phases ---------------------------------------------

    def _drain(self, stats: CollectStats) -> None:
        """Contract order: public events, then ended rounds (before this batch's rows)."""
        # A store subclass may override ingest; the batched drain bypasses it, so it
        # is used only for the plain store (and environments that provide it).
        drain_batch = (getattr(self.env, "drain_public_batch", None)
                       if type(self.store) is MatchEventStore else None)
        if callable(drain_batch):
            self.store.ingest_batch(drain_batch())
        else:
            self.store.ingest(self.env.drain_public_actions())
        results = self.env.drain_finished_rounds()
        self.buffer.finish_rounds(results)
        for r in results:
            self.results.append(r)
            stats.rounds += 1
            stats.matches += int(r.match_winner >= 0)
            stats.team0_return += float(r.seat_return[0])
            stats.gain += float(r.gain)

    def _read_rows(self, batch) -> _StepRows:
        """The pending rows as host arrays, with each row's policy identity and prefix."""
        n = int(batch.rows)
        if not n:
            raise RuntimeError("environment produced no pending decisions")
        offsets = np.asarray(batch.offsets, np.int64)
        # These two binary fields already travel to the actor and replay as
        # bytes. Packing before either gather avoids both FP32 intermediates.
        dtype = np.uint8 if self.host_bytes else None
        rows = _StepRows(
            env_id=np.asarray(batch.env_id, np.int64), match_id=np.asarray(batch.match_id, np.int64),
            round_index=np.asarray(batch.round_index, np.int64),
            seat=np.asarray(batch.seat, np.int64), phase=np.asarray(batch.phase, np.int64),
            offsets=offsets, counts=offsets[1:] - offsets[:-1], obs=np.asarray(batch.obs, dtype=dtype),
            cand=np.asarray(batch.cand, dtype=dtype), hidden=np.asarray(batch.hidden_counts),
            choices=np.array(batch.greedy_choice, dtype=np.int32, copy=True),
            logp=np.zeros(n, np.float32),
            prefix=np.zeros(n, np.int64), identities=np.zeros(n, np.int64))
        cfg = self.actor.config
        if self.round_summary:
            rows.effective_prefix = np.empty(n, np.int64)
        for i in range(n):
            env, match = int(rows.env_id[i]), int(rows.match_id[i])
            seats = self.assignment(env, match)
            rows.identities[i] = seats[rows.seat[i]]
            stream = self.store.stream(env, match)
            rows.prefix[i] = stream.prefix
            if self.round_summary:
                rnd = int(rows.round_index[i])
                cached = self._round_offset.get(env)
                if (cached is None or cached[0] is not stream or cached[1] != stream.generation
                        or cached[2] != rnd):
                    start = int(np.searchsorted(stream.rounds, rnd))
                    summaries = min(rnd, cfg.max_rounds) * cfg.round_summary_tokens
                    cached = self._round_offset[env] = (stream, stream.generation, rnd, summaries - start)
                rows.effective_prefix[i] = stream.prefix + cached[3]
        rows.policy = self._policy_rows(rows.phase, rows.counts)
        rows.acting = (rows.identities == LEARNER) & rows.policy
        if self.tribute_policy == "learned":
            rows.rule_choice = rows.choices.copy()
        if (self.kv_cache or self.snapshot_heads is not None) and self._assignments_changed:
            self._prune_caches()
            self._assignments_changed = False
        return rows

    def _policy_rows(self, phase: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Rows a policy chooses: Play rows, plus exchange rows with a real choice
        when tributes are learned. Other rows execute the engine's greedy_choice."""
        play = phase == PLAY_PHASE
        if self.tribute_policy == "learned":
            play = play | (counts > 1)
        return play

    def _plan(self, r: _StepRows) -> _StepPlan:
        """Policy rows (Play, and multi-candidate exchange rows with learned
        tribute) grouped by policy identity (learner first), their host inputs
        in upload order, and the merged snapshot layout if that path is on."""
        plan = _StepPlan()
        play = r.policy if r.policy is not None else self._policy_rows(r.phase, r.counts)
        for identity in np.unique(r.identities[play]):
            rows = np.flatnonzero((r.identities == identity) & play)
            keys = list(zip(r.env_id[rows].tolist(), r.match_id[rows].tolist()))
            unique = list(dict.fromkeys(keys))
            streams = [self.store.stream(*k) for k in unique]
            group = _PolicyBatch(int(identity), rows, unique, streams,
                                 len(keys) == len(unique), int(r.counts[rows].max()))
            if self.round_summary and not group.one_decision_per_stream:
                raise ValueError("round summaries need one decision per match in a vector step")
            if self.batch_snapshot_policies and (identity != LEARNER or self.joint_learner):
                plan.merged.append(group)
                continue
            if group.one_decision_per_stream:
                # Distinct keys keep first-row order: row i reads stream i.
                match_index = np.arange(len(keys), dtype=np.int64)
            else:
                index = {key: i for i, key in enumerate(unique)}
                match_index = np.asarray([index[k] for k in keys], np.int64)
            counts = r.counts[rows]
            local = np.concatenate(([0], np.cumsum(counts)))
            cand_rows = np.repeat(np.arange(len(rows), dtype=np.int64), counts)
            src = (r.offsets[rows] - local[:-1])[cand_rows] + np.arange(len(cand_rows))
            plan.groups.append(group)
            plan.host_fields.extend((
                match_index, r.prefix[rows],
                feature_rows(r.obs, rows), r.seat[rows],
                feature_rows(r.cand, src), local, cand_rows, r.round_index[rows]))
        if plan.merged:
            from train.history_snapshot_layout import decoder_extra_arrays, merged_layout
            from train.history_snapshot_weights import SnapshotHeads
            if self.snapshot_heads is None:
                self.snapshot_heads = SnapshotHeads(encoder=self.batch_snapshot_encoder,
                                                    reserve_slots=self.reserve_slots,
                                                    shared_router=self.shared_router,
                                                    append_graph=self.append_graph,
                                                    decoder_graph=self.decoder_graph,
                                                    router_columns=self.router_columns,
                                                    summary_graph=self.summary_graph,
                                                    summary_pages=self.summary_pages,
                                                    device=self.device)
            if self._frozen_stack is not None and self.snapshot_heads not in self._frozen_caches:
                # Check each slot's weights once per frozen collection, not per step.
                self._frozen_stack.enter_context(self.snapshot_heads.frozen_interval())
                self._frozen_caches.add(self.snapshot_heads)
            plan.merged_actors = [self.actor if g.identity == LEARNER else self.resolve_policy(g.identity)
                                  for g in plan.merged]
            check = (self.joint_learner and not self._learner_slot_checked
                     and any(g.identity == LEARNER for g in plan.merged))
            trusted = self.snapshot_heads.slots.get(LEARNER) if check else None
            plan.slots = [self.snapshot_heads.slot(g.identity, actor)
                          for g, actor in zip(plan.merged, plan.merged_actors)]
            if check:
                self._learner_slot_checked = True
                self._check_learner_slot(trusted)
            plan.layout = merged_layout(
                plan.merged, plan.slots, r.prefix, r.obs, r.seat, r.cand,
                r.offsets, r.counts, r.env_id, r.match_id,
                padded_candidates=self.actor.config.candidate_router_rounds == 0,
                context_prefix=r.effective_prefix,
            )
            plan.host_fields.extend(plan.layout.arrays)
            if self.actor.config.private_decoder_layers > 0:
                plan.host_fields.extend(decoder_extra_arrays(
                    plan.layout, plan.slots, r.round_index, r.effective_prefix))
        return plan

    def _infer_group(self, group: _PolicyBatch, fields, r: _StepRows, stats: CollectStats,
                     mark: _PhaseTimer) -> tuple:
        """One identity's encode, actor call and sampling; the tensors to download."""
        identity = group.identity
        label = "learner" if identity == LEARNER else "snapshot"
        actor = self.actor if identity == LEARNER else self.resolve_policy(identity)
        stream_batch, encoded = self._encode_streams(group, actor, fields[1], r.prefix,
                                                     round_index=r.round_index)
        mark("public_cache_or_collation", label)
        inputs = DecisionInputs(
            streams=stream_batch,
            match_index=fields[0], prefix=fields[1], obs=fields[2], seat=fields[3],
            cand=fields[4], offsets=fields[5], candidate_rows=fields[6],
            one_decision_per_stream=group.one_decision_per_stream,
            round_index=fields[7])
        # The learner's seats sample (their rows are the training data); snapshot
        # seats sample too, or take the argmax with ``snapshot_greedy``.
        need_table = identity == LEARNER and (self.branch_sampler is not None or self.store_cand_probs)
        tables = [] if need_table else None
        choice, chosen_logp = actor.act(inputs, self.generator,
                                        self.snapshot_greedy and identity != LEARNER,
                                        encoded=encoded, max_candidates=group.max_candidates,
                                        table_out=tables)
        downloads = (choice, chosen_logp.float())
        if tables:
            table = tables[0]
            if self.branch_sampler is not None:
                t2 = (torch.nn.functional.pad(table, (0, 2 - table.shape[1]), value=float("-inf"))
                      if table.shape[1] < 2 else table)
                downloads += (t2.topk(2, dim=1).values.float(),)
            if self.store_cand_probs:
                local = (torch.arange(len(inputs.cand), device=table.device)
                         - inputs.offsets[:-1][inputs.rows])
                downloads += (table[inputs.rows, local].exp().float(),)
        mark("actor_and_sampling", label)
        self._count_call(stats, label, [group])
        return downloads

    def _count_call(self, stats: CollectStats, label: str, groups: list[_PolicyBatch]) -> None:
        for group in groups:
            self.policy_decisions[group.identity] = (self.policy_decisions.get(group.identity, 0)
                                                     + len(group.rows))
        stats.policy_batches += 1
        if self.profile:
            size = sum(len(group.rows) for group in groups)
            sizes = stats.policy_call_rows.setdefault(label, {})
            sizes[size] = sizes.get(size, 0) + 1

    def _apply_downloads(self, pending: list, r: _StepRows, stats: CollectStats) -> None:
        # Policies do not depend on one another's actions until env.step().
        # Preserve their sampling order, then synchronize once for the whole
        # vector step instead of stalling after each identity's inference.
        tensors = tuple(t for _, _, group in pending for t in group)
        downloaded = _download_tensors(tensors, packed=self.device.type == "cuda")
        cursor = 0
        for identity, rows, tensors in pending:
            values = downloaded[cursor:cursor + len(tensors)]
            cursor += len(tensors)
            picked_choice, picked_logp = values[:2]
            if not np.isfinite(picked_logp).all():
                raise FloatingPointError("non-finite behaviour probability")
            r.choices[rows] = picked_choice.astype(np.int32)
            r.logp[rows] = picked_logp
            extra_i = 2
            if identity == LEARNER and self.branch_sampler is not None:
                if r.top_log_probs is None:
                    r.top_log_probs = np.full((len(r.choices), 2), -np.inf, np.float32)
                r.top_log_probs[rows] = values[extra_i]
                extra_i += 1
            if identity == LEARNER and self.store_cand_probs:
                probs = values[extra_i]
                if not np.isfinite(probs).all():
                    raise FloatingPointError("non-finite behaviour candidate probability")
                if r.cand_probs is None:
                    r.cand_probs = np.zeros(len(r.cand), np.float32)
                dst = ragged_index(r.offsets[rows], r.counts[rows])
                r.cand_probs[dst] = probs

    def _store(self, r: _StepRows, stats: CollectStats) -> None:
        if ((r.choices < 0) | (r.choices >= r.counts)).any():
            raise ValueError("a choice lies outside its candidate list")
        stored = self.buffer.add_step(
            keep=r.acting, env_id=r.env_id, match_id=r.match_id, round_index=r.round_index,
            seat=r.seat, phase=r.phase, obs=r.obs, hidden=r.hidden, cand=r.cand,
            offsets=r.offsets, chosen=r.choices, logp=r.logp, prefix=r.prefix,
            version=self.version, rule_choice=r.rule_choice, cand_probs=r.cand_probs)
        if stored:
            rows = np.flatnonzero(r.acting)
            stats.learner_rows += stored
            stats.prefix_sum += int(r.prefix[rows].sum())
            stats.prefix_max = max(stats.prefix_max, int(r.prefix[rows].max()))
            if self.round_summary:
                effective = r.effective_prefix[rows]
                stats.effective_prefix_sum += int(effective.sum())
                stats.effective_prefix_max = max(stats.effective_prefix_max, int(effective.max()))
        if self.choice_log is not None:
            self.choice_log.append(r.choices.copy())

    def _record_candidate_stats(self, stats: CollectStats, r: _StepRows,
                                plan: _StepPlan) -> None:
        cs = stats.candidate_stats
        play = r.policy if r.policy is not None else self._policy_rows(r.phase, r.counts)
        for prefix, mask in (("learner", r.acting),
                             ("snapshot", play & (r.identities != LEARNER))):
            counts = r.counts[mask]
            if counts.size:
                gt100 = counts > 100
                cs[f"{prefix}_decisions"] = cs.get(f"{prefix}_decisions", 0) + int(counts.size)
                cs[f"{prefix}_candidates"] = cs.get(f"{prefix}_candidates", 0) + int(counts.sum())
                cs[f"{prefix}_max_candidates"] = max(cs.get(f"{prefix}_max_candidates", 0),
                                                     int(counts.max()))
                cs[f"{prefix}_decisions_gt_100"] = (cs.get(f"{prefix}_decisions_gt_100", 0)
                                                    + int(gt100.sum()))
                cs[f"{prefix}_candidates_gt_100"] = (cs.get(f"{prefix}_candidates_gt_100", 0)
                                                     + int(counts[gt100].sum()))
        if plan.layout is not None:
            layout = plan.layout
            cs["snapshot_merged_steps"] = cs.get("snapshot_merged_steps", 0) + 1
            cs["snapshot_active_slots_sum"] = (cs.get("snapshot_active_slots_sum", 0)
                                               + len(plan.merged))
            cs["snapshot_slot_span_sum"] = cs.get("snapshot_slot_span_sum", 0) + int(layout.slots)
            cs["snapshot_real_rows"] = cs.get("snapshot_real_rows", 0) + len(layout.rows)
            cs["snapshot_padded_rows"] = (cs.get("snapshot_padded_rows", 0)
                                          + int(layout.slots * layout.rows_per_slot))
            cs["snapshot_real_candidates"] = (cs.get("snapshot_real_candidates", 0)
                                              + int(r.counts[layout.rows].sum()))
            padded = (int(r.counts[layout.rows].sum())
                      if self.actor.config.candidate_router_rounds > 0
                      else int(layout.slots * layout.cands_per_slot))
            cs["snapshot_padded_candidates"] = cs.get("snapshot_padded_candidates", 0) + padded

    def step(self, stats: CollectStats | None = None) -> int:
        """One vector step. Returns the number of pending rows stepped."""
        stats = stats if stats is not None else CollectStats()
        mark = _PhaseTimer(stats, self.device, self.profile)
        if not self.started:
            self.env.reset()
            self.started = True
        batch = self.env.pending()
        mark("env_pending")
        self._drain(stats)
        mark("events_and_rounds")
        rows = self._read_rows(batch)
        mark("metadata_and_assignment")
        plan = self._plan(rows)
        mark("input_indexing")
        # All groups' decision inputs are known before inference. One aligned
        # upload preserves group/row order and avoids seven transfers per group.
        uploaded = upload_arrays(plan.host_fields, self.device)
        mark("decision_upload")
        pending = [(group.identity, group.rows,
                    self._infer_group(group, uploaded[8 * i:8 * (i + 1)], rows, stats, mark))
                   for i, group in enumerate(plan.groups)]
        if plan.layout is not None:
            # The learner draws first, whether separate or in the first merged group.
            base = 8 * len(plan.groups)
            fields = dict(zip(LAYOUT_FIELDS, uploaded[base:base + len(LAYOUT_FIELDS)]))
            if self.actor.config.private_decoder_layers > 0:
                extra_base = base + len(LAYOUT_FIELDS)
                fields["round_index"] = uploaded[extra_base]
                fields["stream_pad"] = uploaded[extra_base + 1]
                if self.round_summary:
                    fields["eff_prefix"] = uploaded[extra_base + 2]
            downloads = self._merged_snapshot_step(plan, fields, rows.prefix, mark,
                                                   rows.round_index)
            pending.append((-1, plan.layout.rows, downloads))
            self._count_call(stats, "snapshot", plan.merged)
        self._apply_downloads(pending, rows, stats)
        mark("decision_download")
        first_row = len(self.buffer)
        self._store(rows, stats)
        if self.profile:
            # Before the mark, so its cost is counted in a phase.
            self._record_candidate_stats(stats, rows, plan)
        mark("buffer_and_counters")
        if self.branch_sampler is not None:
            self.branch_sampler.observe(self, rows, first_row)
            mark("branch_points")
        self.env.step(rows.choices)
        mark("env_step")
        stats.steps += 1
        stats.decisions += len(rows.choices)
        return len(rows.choices)

    def collect(self, steps: int, version: int | None = None) -> CollectStats:
        """``steps`` vector steps; ``version`` tags the stored rows' policy."""
        if version is not None:
            self.version = int(version)
        self.results.clear()
        self._learner_slot_checked = False
        stats = CollectStats()
        if self.batch_snapshot_encoder and not self.paged_cache:
            raise ValueError("merged snapshot encoding requires the paged KV cache")
        if (not self.batch_snapshot_policies or (self.snapshot_heads is not None and
                                                 self.snapshot_heads.encoder != self.batch_snapshot_encoder)):
            self.snapshot_heads = None      # switched off or re-laid out: release the stacked copy
        if self.batch_snapshot_policies:
            if self.snapshot_heads is None:
                from train.history_snapshot_weights import validate_actor, validate_encoder
                validate_actor(self.actor)
                if self.batch_snapshot_encoder:
                    validate_encoder(self.actor)
        if self.prefill_learner_cache:
            if not self.kv_cache:
                raise ValueError("learner cache prefill requires the KV cache")
            self._prefill_learner(stats)
        for _ in range(int(steps)):
            self.step(stats)
        return stats
