"""Vector rollout for the Borel 1 and 2 history actor.

``HistoryCollector`` drains public events and finished rounds before collecting
the current batch of pending decisions. It lets the seat's assigned policy
choose play moves and uses the engine's fixed tribute heuristic by default.
With ``tribute_policy="learned"`` the policy also chooses exchange cards when
it has more than one candidate.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np
import torch

# Preserve the rollout API for the history learner, evaluators and diagnostics.
from train.common.async_env import AsyncVecEnv
from train.common.buffer import (  # noqa: F401
    EXCHANGE_PHASES, HIDDEN_DIM, PLAY_PHASE, ROW_FIELDS, TRAINING_FIELDS,
    MatchEventStore, SequenceRolloutBuffer, TrainingBatch, Trajectory,
    balance_full_batches, compute_gae, ragged_index,
)
from train.history_graph_pool import GraphPool
from train.history_model import HistoryActor, require_history_actor
from train.history_transfers import download_tensors as _download_tensors, upload_arrays
from train.public_history import PublicStream
from train.rollout import inference, planning
from train.rollout.cache import begin_collection, make_cache
from train.rollout.metrics import CollectStats, PhaseTimer, record_candidates
from train.rollout.planning import StepRows
from train.rollout.seats import SeatPolicy, all_learner, start_match, LEARNER
from train.rollout.validation import validate_collector

# Existing kits build synthetic batches or profile via the original module.
from train.common.inputs import DecisionInputs as DecisionInputs, StreamBatch as StreamBatch
from train.history_snapshot_layout import LAYOUT_FIELDS as LAYOUT_FIELDS
from train.rollout.metrics import PROFILE_STATS as PROFILE_STATS
from train.rollout.planning import PolicyBatch as _PolicyBatch, StepPlan as _StepPlan  # noqa: F401
from train.rollout.seats import NUM_SEATS as NUM_SEATS

if TYPE_CHECKING:
    from train.history_inference import BatchedHistoryCache
    from train.history_paged_cache import KVPagePool
    from train.history_snapshot_weights import SnapshotHeads


_PhaseTimer = PhaseTimer
_StepRows = StepRows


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
        self.assignments: dict[tuple[int, int], np.ndarray] = {}
        self._assignments_changed = False
        self.seat_updates: dict[tuple[int, int], np.ndarray] = {}
        self.seat_lookup_misses = 0
        self.caches: dict[int, BatchedHistoryCache] = {}
        self.kv_pool: KVPagePool | None = None
        self.learner_pool: KVPagePool | None = None
        self.graph_pool = GraphPool()
        self.snapshot_heads: SnapshotHeads | None = None
        self._frozen_stack: ExitStack | None = None
        self._frozen_caches: set = set()
        self._learner_slot_checked = False
        self.shared_router = None       # optional IPC projection table, only in DDP
        self.profile = profile
        self.round_summary = actor.config.round_summary_tokens > 0
        # Per environment, summaries replace the same public prefix for every seat of a round.
        self._round_offset: dict[int, tuple[PublicStream, int, int, int]] = {}

        self.prefill_learner_cache = bool(prefill_learner_cache)
        self.kv_cache = kv_cache
        self.reuse_cache_lengths = reuse_cache_lengths
        self.paged_cache = paged_cache
        self.batch_snapshot_encoder = bool(batch_snapshot_encoder)
        self.joint_learner = bool(joint_learner)
        self.grouped_router = bool(grouped_router)
        self.grouped_graph = bool(grouped_graph)
        self.reserve_slots = bool(reserve_slots)
        self.short_graph = bool(short_graph)
        self.fused_readout = bool(fused_readout)
        self.fused_residual = bool(fused_residual)
        self.live_norm = bool(live_norm)
        self.grouped_tiles = bool(grouped_tiles)
        self.router_columns = bool(router_columns)
        self.summary_graph = bool(summary_graph)
        self.summary_pages = bool(summary_pages)
        self.rank_graph = bool(rank_graph)
        self.early_ranks = bool(early_ranks)
        self.decoder_graph = bool(decoder_graph)
        self.append_graph = bool(append_graph)
        self.page_span = bool(page_span)
        self.compact_context = bool(compact_context)
        self.triton_paged_attention = triton_paged_attention
        self.decoder_kv_cache = decoder_kv_cache
        self.snapshot_decoder_kv_cache = bool(snapshot_decoder_kv_cache)
        self.compact_snapshot_kv = compact_snapshot_kv
        self.factor_scorer_input = bool(factor_scorer_input)
        self.candidate_router_triton = bool(candidate_router_triton)
        self.snapshot_greedy = bool(snapshot_greedy)
        self.batch_snapshot_policies = bool(batch_snapshot_policies)
        validate_collector(self)

        self.policy_decisions: dict[int, int] = {}
        self.results: list[Any] = []            # RoundResults drained by the last collect()
        self.choice_log: list[np.ndarray] | None = [] if record_choices else None
        self.started = False
        self.version = 0
        # Branch learning: ``observe(collector, rows, first_buffer_row)`` sees every
        # step's rows before env.step (train.history_branch.BranchSampler); None is off.
        self.branch_sampler = None
        self.paired = None
        # Online VRPO: store every learner row's full candidate probability table.
        self.static_buffer: SequenceRolloutBuffer | None = None
        self.store_cand_probs = False

    def assignment(self, env_id: int, match_id: int) -> np.ndarray:
        key = (int(env_id), int(match_id))
        seats = self.assignments.get(key)
        return start_match(self, key) if seats is None else seats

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

    def _cache(self, identity: int, actor: HistoryActor) -> BatchedHistoryCache:
        identity = int(identity)
        cache = self.caches.get(identity)
        if cache is None or cache.actor is not actor:
            if cache is not None:
                cache.clear()
            cache = make_cache(self, identity, actor)
            self.caches[identity] = cache
        if self._frozen_stack is not None and cache not in self._frozen_caches:
            self._frozen_stack.enter_context(cache.frozen_weights())
            self._frozen_caches.add(cache)
        return cache

    def _prune_caches(self) -> None:
        active = {}
        for key, seats in self.assignments.items():
            for identity in set(seats.tolist()):
                active.setdefault(identity, set()).add(key)
        for identity in list(self.caches):
            if identity not in active:
                self.caches.pop(identity).clear()  # paged caches return their pages
            else:
                self.caches[identity].prune(active[identity])
        if self.snapshot_heads is not None:
            self.snapshot_heads.retain(set(active) if self.joint_learner else set(active) - {LEARNER})

    def cache_metrics(self) -> dict:
        metrics = dict(
            bytes=sum(c.bytes for c in self.caches.values()),
            entries=sum(len(c.entries) for c in self.caches.values()),
            encoded_tokens=sum(c.encoded_tokens for c in self.caches.values()),
            rebuilds=sum(c.rebuilds for c in self.caches.values()),
            appends=sum(c.appends for c in self.caches.values()),
        )
        pools = [pool for pool in (self.kv_pool, self.learner_pool) if pool is not None]
        if pools:
            metrics.update(
                pool_reserved_bytes=sum(pool.reserved_bytes for pool in pools),
                pool_used_pages=sum(pool.used_pages for pool in pools),
                pool_pages=sum(pool.pages for pool in pools),
                pool_grows=sum(pool.grows for pool in pools),
            )
        if self.triton_paged_attention:
            metrics["paged_attention_kernel_calls"] = sum(
                cache.attention_kernel_calls for cache in self.caches.values()
            )
        if self.compact_context:
            metrics["compact_context_calls"] = sum(
                cache.compact_context_calls for cache in self.caches.values()
            )
        return metrics

    def snapshot_head_metrics(self) -> dict:
        return self.snapshot_heads.metrics() if self.snapshot_heads is not None else {}

    def transfer_metrics(self) -> dict:
        return {
            str(identity): dict(cache.copy_stats)
            for identity, cache in self.caches.items()
            if hasattr(cache, "copy_stats")
        }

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

    @contextmanager
    def frozen_weights(self) -> Iterator[HistoryCollector]:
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
        if self.static_buffer is not None:
            self.static_buffer.finish_rounds(results)
        for r in results:
            self.results.append(r)
            stats.rounds += 1
            stats.matches += int(r.match_winner >= 0)
            stats.team0_return += float(r.seat_return[0])
            stats.gain += float(r.gain)

    def _apply_downloads(self, pending: list, r: StepRows, stats: CollectStats) -> None:
        # Policies do not depend on one another's actions until env.step().
        # Preserve their sampling order, then synchronize once for the whole
        # vector step instead of stalling after each identity's inference.
        tensors = tuple(t for _, _, group in pending for t in group)
        downloaded = iter(_download_tensors(tensors, packed=self.device.type == "cuda"))
        for identity, rows, _ in pending:
            picked_choice, picked_logp = next(downloaded), next(downloaded)
            if not np.isfinite(picked_logp).all():
                raise FloatingPointError("non-finite behaviour probability")
            r.choices[rows] = picked_choice.astype(np.int32)
            r.logp[rows] = picked_logp
            if identity != LEARNER:
                continue
            if self.branch_sampler is not None:
                if r.top_log_probs is None:
                    r.top_log_probs = np.full((len(r.choices), 2), -np.inf, np.float32)
                r.top_log_probs[rows] = next(downloaded)
            if self.store_cand_probs:
                probs = next(downloaded)
                if not np.isfinite(probs).all():
                    raise FloatingPointError("non-finite behaviour candidate probability")
                if r.cand_probs is None:
                    r.cand_probs = np.zeros(len(r.cand), np.float32)
                dst = ragged_index(r.offsets[rows], r.counts[rows])
                r.cand_probs[dst] = probs

    def _store(self, r: StepRows, stats: CollectStats) -> None:
        if ((r.choices < 0) | (r.choices >= r.counts)).any():
            raise ValueError("a choice lies outside its candidate list")
        if self.static_buffer is not None:
            # One zero-width placeholder per row reuses the public-prefix packer.
            # No snapshot actions, probabilities or candidate features are retained.
            n = len(r.seat)
            self.static_buffer.add_step(
                keep=(r.identities != LEARNER) & (r.phase == PLAY_PHASE),
                env_id=r.env_id, match_id=r.match_id, round_index=r.round_index,
                seat=r.seat, phase=r.phase, obs=r.obs, hidden=r.hidden,
                cand=np.empty((n, 0), np.uint8), offsets=np.arange(n + 1),
                chosen=np.zeros(n, np.int64), logp=np.zeros(n, np.float32),
                prefix=r.prefix, version=self.version)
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

    def step(self, stats: CollectStats | None = None) -> int:
        """One vector step. Returns the number of pending rows stepped."""
        stats = stats if stats is not None else CollectStats()
        mark = PhaseTimer(stats, self.device, self.profile)
        if not self.started:
            self.env.reset()
            self.started = True
        batch = self.env.pending()
        mark("env_pending")
        self._drain(stats)
        mark("events_and_rounds")
        rows = planning.read_rows(self, batch)
        if (self.kv_cache or self.snapshot_heads is not None) and self._assignments_changed:
            self._prune_caches()
            self._assignments_changed = False
        mark("metadata_and_assignment")
        if self.paired is not None:
            self.paired.select(self, rows)
        plan = planning.plan_step(self, rows)
        mark("input_indexing")
        # All groups' decision inputs are known before inference. One aligned
        # upload preserves group/row order without a transfer per field.
        if isinstance(self.env, AsyncVecEnv):
            uploaded = upload_arrays(plan.host_fields, self.device, pinned=True)
        else:
            uploaded = upload_arrays(plan.host_fields, self.device)
        mark("decision_upload")
        pending = inference.infer(self, plan, uploaded, rows.prefix, rows.round_index, stats, mark)
        if isinstance(self.env, AsyncVecEnv):
            self.env.dispatch()
        self._apply_downloads(pending, rows, stats)
        mark("decision_download")
        first_row = len(self.buffer)
        self._store(rows, stats)
        if self.profile:
            # Before the mark, so its cost is counted in a phase.
            record_candidates(stats, rows, plan, router=self.actor.config.candidate_router_rounds > 0)
        mark("buffer_and_counters")
        if self.branch_sampler is not None:
            self.branch_sampler.observe(self, rows, first_row)
            mark("branch_points")
        if isinstance(self.env, AsyncVecEnv):
            self.env.step(rows.choices, defer=self.device.type == "cuda")
        else:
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
        stats = CollectStats()
        banks = self.env.num_banks if isinstance(self.env, AsyncVecEnv) else 1
        try:
            begin_collection(self, stats)
            for _ in range(int(steps) * banks):
                self.step(stats)
            if isinstance(self.env, AsyncVecEnv):
                self.env.flush()
                stats.steps //= banks
        except BaseException:
            self.close()
            raise
        return stats

    def close(self) -> None:
        if isinstance(self.env, AsyncVecEnv):
            self.env.close()
