"""Cache lifetimes and stacked weight slots for one vector collector.

The actors and execution switches belong to the collection session. A cache
does not own the session. Each policy has independent entries,
even when their public K/V pages share storage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from train.rollout.metrics import CollectStats, PhaseTimer
from train.rollout.seats import LEARNER

if TYPE_CHECKING:
    from train.history_inference import BatchedHistoryCache
    from train.history_model import HistoryActor
    from train.history_rollout import HistoryCollector
    from train.rollout.planning import PolicyBatch


def make_cache(rollout: HistoryCollector, identity: int, actor: HistoryActor) -> BatchedHistoryCache:
    """All merged identities share one pool. A separate learner can release its own."""
    if not rollout.paged_cache:
        from train.history_inference import BatchedHistoryCache

        return BatchedHistoryCache(actor)
    from train.history_paged_cache import KVPagePool, PagedHistoryCache

    learner = identity == LEARNER
    separate = learner and not rollout.joint_learner
    pool = rollout.learner_pool if separate else rollout.kv_pool
    if pool is None:
        cached = rollout.decoder_kv_cache if learner else rollout.snapshot_decoder_kv_cache
        layers = actor.config.private_decoder_layers if cached else 0
        # Offloaded snapshots have CPU weights but append with their stacked device copy.
        pool = KVPagePool.for_actor(actor, decoder_layers=layers, device=rollout.device)
        if separate:
            rollout.learner_pool = pool
        else:
            rollout.kv_pool = pool
    return PagedHistoryCache(
        actor, pool, page_span=rollout.page_span, device=rollout.device,
        attention_backend="triton" if rollout.triton_paged_attention else None,
        compact_context=rollout.compact_context,
    )


def _check_learner_slot(heads, trusted, actor: HistoryActor) -> None:
    """Refuse to play with a stacked learner copy that the weights have left behind.

    ``trusted`` is the slot record before this collection's first lookup. A
    rewritten slot is current by construction. One that was kept rests on a
    parameter signature that fused Adam does not change, so compare its
    contents once per collection: playing with the previous weights while
    learning on the new ones is otherwise silent.
    """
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


def snapshot_slots(
    rollout: HistoryCollector, groups: list[PolicyBatch]
) -> tuple[list[HistoryActor], list[int]]:
    """Bind each group to its actor and weight slot in sampling order."""
    from train.history_snapshot_weights import SnapshotHeads

    if rollout.snapshot_heads is None:
        rollout.snapshot_heads = SnapshotHeads(
            graph_pool=rollout.graph_pool,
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
    if rollout._frozen_stack is not None and rollout.snapshot_heads not in rollout._frozen_caches:
        # Check each slot's weights once per frozen collection, not per step.
        rollout._frozen_stack.enter_context(rollout.snapshot_heads.frozen_interval())
        rollout._frozen_caches.add(rollout.snapshot_heads)
    actors = [
        rollout.actor if g.identity == LEARNER else rollout.resolve_policy(g.identity) for g in groups
    ]
    check = (
        rollout.joint_learner
        and not rollout._learner_slot_checked
        and any(g.identity == LEARNER for g in groups)
    )
    trusted = rollout.snapshot_heads.slots.get(LEARNER) if check else None
    slots = [rollout.snapshot_heads.slot(g.identity, actor) for g, actor in zip(groups, actors)]
    if check:
        rollout._learner_slot_checked = True
        _check_learner_slot(rollout.snapshot_heads, trusted, rollout.actor)
    return actors, slots


@torch.no_grad()
def _prefill_learner(rollout: HistoryCollector, stats: CollectStats) -> None:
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
        cache = rollout._cache(LEARNER, rollout.actor)
        width = 128 if getattr(rollout.env, "num_banks", 1) > 1 else len(keys)
        for start in range(0, len(keys), width):
            part = slice(start, start + width)
            cache.prefill(keys[part], streams[part], rounds[part] if rounds is not None else None)
    mark("learner_prefill", "learner")


def begin_collection(rollout: HistoryCollector, stats: CollectStats) -> None:
    """Apply any layout switches made between collections before sampling."""
    rollout._learner_slot_checked = False
    if rollout.batch_snapshot_encoder and not rollout.paged_cache:
        raise ValueError("merged snapshot encoding requires the paged KV cache")
    if not rollout.batch_snapshot_policies or (
        rollout.snapshot_heads is not None
        and rollout.snapshot_heads.encoder != rollout.batch_snapshot_encoder
    ):
        rollout.snapshot_heads = None  # switched off or re-laid out: release the stacked copy
    if rollout.batch_snapshot_policies:
        if rollout.snapshot_heads is None:
            from train.history_snapshot_weights import validate_actor, validate_encoder

            validate_actor(rollout.actor)
            if rollout.batch_snapshot_encoder:
                validate_encoder(rollout.actor)
    if rollout.prefill_learner_cache:
        if not rollout.kv_cache:
            raise ValueError("learner cache prefill requires the KV cache")
        _prefill_learner(rollout, stats)
