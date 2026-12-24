"""Cache lifetimes and stacked weight slots for one vector collector.

The actors and execution switches belong to the collection session. A cache
does not own the session. Each policy has independent entries,
even when their public K/V pages share storage.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch

from train.rollout.metrics import CollectStats, PhaseTimer
from train.rollout.seats import LEARNER

if TYPE_CHECKING:
    from train.history_inference import BatchedHistoryCache
    from train.history_model import HistoryActor
    from train.history_paged_cache import KVPagePool
    from train.history_snapshot_weights import SnapshotHeads
    from train.history_rollout import HistoryCollector
    from train.rollout.planning import PolicyBatch


class RolloutCaches:
    """Own the public caches, shared pools and frozen-weight checks."""

    def __init__(self) -> None:
        self.caches: dict[int, BatchedHistoryCache] = {}
        self.kv_pool: KVPagePool | None = None
        self.learner_pool: KVPagePool | None = None
        self.snapshot_heads: SnapshotHeads | None = None
        self._frozen_stack: ExitStack | None = None
        self._frozen_caches: set = set()
        self._learner_slot_checked = False

    def metrics(self, rollout: HistoryCollector) -> dict:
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
        if rollout.triton_paged_attention:
            metrics["paged_attention_kernel_calls"] = sum(
                cache.attention_kernel_calls for cache in self.caches.values()
            )
        if rollout.compact_context:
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

    def invalidate_learner(self, joint_learner: bool) -> None:
        # Fused Adam can change parameters without advancing Tensor._version.
        # Drop the stacked learner copy too, retaining all frozen opponents.
        if joint_learner and self.snapshot_heads is not None:
            self.snapshot_heads.slots.pop(LEARNER, None)
        # Release before PPO allocates activations; rebuild with updated weights.
        if LEARNER in self.caches:
            self.caches[LEARNER].clear()
        if self.learner_pool is not None:
            self.learner_pool.reset()

    def prune(self, assignments: dict[tuple[int, int], np.ndarray], joint_learner: bool) -> None:
        active = {}
        for key, seats in assignments.items():
            for identity in set(seats.tolist()):
                active.setdefault(identity, set()).add(key)
        for identity in list(self.caches):
            if identity not in active:
                self.caches.pop(identity).clear()  # paged caches return their pages
            else:
                self.caches[identity].prune(active[identity])
        if self.snapshot_heads is not None:
            self.snapshot_heads.retain(set(active) if joint_learner else set(active) - {LEARNER})

    def _check_learner_slot(self, trusted, actor: HistoryActor) -> None:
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
        stale = heads.stale(LEARNER, actor)
        if stale:
            heads.slots.pop(LEARNER, None)
            raise RuntimeError(
                f"the learner's stacked inference weights are stale ({len(stale)} tensors, "
                f"first {stale[0]!r}): its parameters changed without "
                "invalidate_learner_cache(), so its cached inference state is out of date"
            )

    def get(self, rollout: HistoryCollector, identity: int, actor: HistoryActor) -> BatchedHistoryCache:
        from train.history_inference import BatchedHistoryCache

        cache = self.caches.get(int(identity))
        if cache is None or cache.actor is not actor:
            if cache is not None:
                cache.clear()
            # Paged K/V storage uses Torch attention or the optional Triton backend.
            if rollout.paged_cache:
                from train.history_paged_cache import KVPagePool, PagedHistoryCache

                # Merged attention indexes one physical page pool. Entries
                # and invalidation remain separate for every identity.
                separate = int(identity) == LEARNER and not rollout.joint_learner
                name = "learner_pool" if separate else "kv_pool"
                if getattr(self, name) is None:
                    cached = (
                        rollout.decoder_kv_cache
                        if int(identity) == LEARNER
                        else rollout.snapshot_decoder_kv_cache
                    )
                    layers = actor.config.private_decoder_layers if cached else 0
                    setattr(
                        self,
                        name,
                        KVPagePool.for_actor(actor, decoder_layers=layers, device=rollout.device),
                    )
                # Pages live on the rollout device even when a merged-encoded
                # snapshot's actor stays on the CPU (its stacked copy encodes).
                cache = PagedHistoryCache(
                    actor,
                    getattr(self, name),
                    page_span=rollout.page_span,
                    attention_backend="triton" if rollout.triton_paged_attention else None,
                    compact_context=rollout.compact_context,
                    device=rollout.device,
                )
            else:
                cache = BatchedHistoryCache(actor)
            self.caches[int(identity)] = cache
        if self._frozen_stack is not None and cache not in self._frozen_caches:
            self._frozen_stack.enter_context(cache.frozen_weights())
            self._frozen_caches.add(cache)
        return cache

    @contextmanager
    def frozen_weights(self, rollout: HistoryCollector) -> Iterator[HistoryCollector]:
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
                yield rollout
        finally:
            self._frozen_stack = None
            self._frozen_caches.clear()

    def snapshot_slots(
        self, rollout: HistoryCollector, groups: list[PolicyBatch]
    ) -> tuple[list[HistoryActor], list[int]]:
        """Bind each group to its actor and weight slot in sampling order."""
        from train.history_snapshot_weights import SnapshotHeads

        if self.snapshot_heads is None:
            self.snapshot_heads = SnapshotHeads(
                encoder=rollout.batch_snapshot_encoder,
                reserve_slots=rollout.reserve_slots,
                shared_router=rollout.shared_router,
                append_graph=rollout.append_graph,
                decoder_graph=rollout.decoder_graph,
                router_columns=rollout.router_columns,
                summary_graph=rollout.summary_graph,
                summary_pages=rollout.summary_pages,
                device=rollout.device,
            )
        if self._frozen_stack is not None and self.snapshot_heads not in self._frozen_caches:
            # Check each slot's weights once per frozen collection, not per step.
            self._frozen_stack.enter_context(self.snapshot_heads.frozen_interval())
            self._frozen_caches.add(self.snapshot_heads)
        actors = [
            rollout.actor if g.identity == LEARNER else rollout.resolve_policy(g.identity) for g in groups
        ]
        check = (
            rollout.joint_learner
            and not self._learner_slot_checked
            and any(g.identity == LEARNER for g in groups)
        )
        trusted = self.snapshot_heads.slots.get(LEARNER) if check else None
        slots = [self.snapshot_heads.slot(g.identity, actor) for g, actor in zip(groups, actors)]
        if check:
            self._learner_slot_checked = True
            self._check_learner_slot(trusted, rollout.actor)
        return actors, slots

    @torch.no_grad()
    def _prefill_learner(self, rollout: HistoryCollector, stats: CollectStats) -> None:
        """Encode every current match with a learner seat up to its drained
        events, all streams together. Events still pending in the engine are
        appended by the steps, as always."""
        mark = PhaseTimer(stats, rollout.device, rollout.profile)
        keys = [
            key
            for key, seats in rollout.assignments.items()
            if (seats == LEARNER).any() and key in rollout.store.streams
        ]
        if keys:
            streams = [rollout.store.streams[key] for key in keys]
            # Only prefill through the last observed event. A decision starting
            # a new round will advance the entry normally, even with no events.
            rounds = (
                [int(s.rounds[s.prefix - 1]) if s.prefix else 0 for s in streams]
                if rollout.round_summary
                else None
            )
            self.get(rollout, LEARNER, rollout.actor).prefill(keys, streams, rounds)
        mark("learner_prefill", "learner")

    def begin_collection(self, rollout: HistoryCollector, stats: CollectStats) -> None:
        """Apply any layout switches made between collections before sampling."""
        self._learner_slot_checked = False
        if rollout.batch_snapshot_encoder and not rollout.paged_cache:
            raise ValueError("merged snapshot encoding requires the paged KV cache")
        if not rollout.batch_snapshot_policies or (
            self.snapshot_heads is not None
            and self.snapshot_heads.encoder != rollout.batch_snapshot_encoder
        ):
            self.snapshot_heads = None  # switched off or re-laid out: release the stacked copy
        if rollout.batch_snapshot_policies:
            if self.snapshot_heads is None:
                from train.history_snapshot_weights import validate_actor, validate_encoder

                validate_actor(rollout.actor)
                if rollout.batch_snapshot_encoder:
                    validate_encoder(rollout.actor)
        if rollout.prefill_learner_cache:
            if not rollout.kv_cache:
                raise ValueError("learner cache prefill requires the KV cache")
            self._prefill_learner(rollout, stats)
