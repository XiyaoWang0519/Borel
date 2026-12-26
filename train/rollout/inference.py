"""Evaluate a planned step without access to the buffer's target arrays.

Separate groups consume their rows in policy order, followed by the merged
snapshot call. Nothing waits for a device download between policy calls.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from train.common.inputs import DecisionInputs, StreamBatch
from train.history_decoder import POS_ROUND_LIMIT
from train.rollout.metrics import CollectStats, PhaseTimer, count_call
from train.rollout.planning import GROUP_FIELDS, PolicyBatch, StepPlan
from train.rollout.seats import LEARNER

if TYPE_CHECKING:
    from train.history_model import HistoryActor
    from train.history_rollout import HistoryCollector


@torch.no_grad()
def _encode_streams(
    collector: HistoryCollector,
    group: PolicyBatch,
    actor: HistoryActor,
    uploaded_prefix: torch.Tensor,
    prefix: np.ndarray,
    decoder_kv: bool = True,
    round_index: np.ndarray | None = None,
) -> tuple[StreamBatch, torch.Tensor | None]:
    """A group's public streams: ``(metadata, encoded)`` through the KV cache,
    or the raw ``StreamBatch`` and ``None`` without it. ``decoder_kv=False``
    leaves cached decoder K/V in the pages (the merged step reads it there).
    A round-summary actor's cache returns compact contexts and needs the
    step's ``round_index`` (one decision per stream)."""
    if not collector.kv_cache:
        return StreamBatch.from_streams(group.streams, collector.device), None
    lengths_hint = {}
    if collector.round_summary:
        lengths_hint["decision_rounds"] = round_index[group.rows].tolist()
    elif collector.reuse_cache_lengths and group.one_decision_per_stream:
        # With distinct keys, insertion order makes decision rows and
        # streams identical. Check the original host values before reusing
        # the prefix upload as stream metadata.
        host_lengths = tuple(prefix[group.rows].tolist())
        if host_lengths == tuple(stream.prefix for stream in group.streams):
            lengths_hint = dict(preuploaded_lengths=uploaded_prefix, host_lengths=host_lengths)
    if not decoder_kv:
        lengths_hint["decoder_kv"] = False
    return collector._cache(group.identity, actor).encode(group.keys, group.streams, **lengths_hint)


def _infer_group(
    collector: HistoryCollector,
    group: PolicyBatch,
    fields: Sequence[torch.Tensor],
    prefix: np.ndarray,
    round_index: np.ndarray,
    stats: CollectStats,
    mark: PhaseTimer,
) -> tuple[torch.Tensor, ...]:
    """One identity's encode, actor call and sampling; the tensors to download."""
    identity = group.identity
    label = "learner" if identity == LEARNER else "snapshot"
    actor = collector.actor if identity == LEARNER else collector.resolve_policy(identity)
    matches, prefixes, obs, seat, cand, offsets, candidate_rows, rounds = fields
    stream_batch, encoded = _encode_streams(
        collector, group, actor, prefixes, prefix, round_index=round_index
    )
    mark("public_cache_or_collation", label)
    inputs = DecisionInputs(
        streams=stream_batch,
        match_index=matches,
        prefix=prefixes,
        obs=obs,
        seat=seat,
        cand=cand,
        offsets=offsets,
        candidate_rows=candidate_rows,
        one_decision_per_stream=group.one_decision_per_stream,
        round_index=rounds,
    )
    # The learner's seats sample (their rows are the training data); snapshot
    # seats sample too, or take the argmax with ``snapshot_greedy``.
    need_table = identity == LEARNER and (
        collector.branch_sampler is not None or collector.store_cand_probs
    )
    tables = [] if need_table else None
    if identity != LEARNER and collector.snapshot_greedy and collector.actor.config.q_cv:
        from train.model import select_actions
        logits, _ = actor.score_candidates(inputs, encoded)
        choice = select_actions(logits, inputs.offsets)
        mark("actor_and_sampling", label)
        count_call(stats, label, [group], collector.policy_decisions, collector.profile)
        return choice, logits.new_zeros(len(choice))
    choice, chosen_logp = actor.act(
        inputs,
        collector.generator,
        collector.snapshot_greedy and identity != LEARNER,
        encoded=encoded,
        max_candidates=group.max_candidates,
        table_out=tables,
    )
    downloads = (choice, chosen_logp.float())
    if tables:
        table = tables[0]
        if collector.branch_sampler is not None:
            t2 = (
                torch.nn.functional.pad(table, (0, 2 - table.shape[1]), value=float("-inf"))
                if table.shape[1] < 2
                else table
            )
            downloads += (t2.topk(2, dim=1).values.float(),)
        if collector.store_cand_probs:
            local = torch.arange(len(inputs.cand), device=table.device) - inputs.offsets[:-1][inputs.rows]
            downloads += (table[inputs.rows, local].exp().float(),)
    mark("actor_and_sampling", label)
    count_call(stats, label, [group], collector.policy_decisions, collector.profile)
    return downloads


def _public_context(
    collector: HistoryCollector,
    plan: StepPlan,
    fields: dict[str, torch.Tensor],
    prefix: np.ndarray,
    mark: PhaseTimer,
    round_index: np.ndarray,
) -> tuple:
    """Read each group's public streams, sharing page gathers where possible."""
    layout, groups, actors = plan.layout, plan.merged, plan.merged_actors
    need_pos = collector.actor.config.private_decoder_layers > 0
    # Snapshot decoder K/V cached in the shared pool (snapshot_decoder_kv_cache):
    # read per layer from the pages instead of projected from memory each step.
    cached_kv = (
        need_pos and collector.kv_cache and collector.paged_cache and collector.snapshot_decoder_kv_cache
    )
    cached_grid_kv = cached_kv and collector.actor.config.grid_layers > 0
    memory = pos_seat = pos_round = decoder_kv = grid_kv = None
    if collector.batch_snapshot_encoder and collector.kv_cache:
        from train.history_paged_cache import merged_encode

        parts = [
            (collector._cache(group.identity, actor), group.keys, group.streams, slot)
            for group, actor, slot in zip(groups, actors, plan.slots)
        ]
        rounds = round_index[layout.rows].tolist() if collector.round_summary else None
        # Early rank inference delays this same public-only call until the private
        # projection is queued. No private outputs enter the page pool.
        encode = partial(
            merged_encode, parts, collector.snapshot_heads, layout.length,
            return_pos=need_pos, return_decoder_kv=cached_kv, rounds=rounds,
            grouped=collector.grouped_router, return_grid_kv=cached_grid_kv, need_memory=not cached_kv,
        )
        load_public = None
        if collector.early_ranks:
            def load_public():
                mark("private_ranks", "snapshot")
                encoded = encode()
                mark("public_cache_or_collation", "snapshot")
                return encoded
        else:
            encoded = encode()
            if cached_grid_kv:
                memory, pos_seat, pos_round, decoder_kv, grid_kv = encoded
            elif cached_kv:
                memory, pos_seat, pos_round, decoder_kv = encoded
            elif need_pos:
                memory, pos_seat, pos_round = encoded
            else:
                memory = encoded
            mark("public_cache_or_collation", "snapshot")
        return memory, pos_seat, pos_round, decoder_kv, grid_kv, load_public

    # Separate encodes write their disjoint slices of the same stream layout.
    if need_pos:
        from train.history_decoder import extract_stream_pos

        pos_limit = POS_ROUND_LIMIT if collector.round_summary else collector.actor.config.max_rounds
    for group, actor, (begin, end), (first, last) in zip(
        groups, actors, layout.group_rows, layout.group_streams
    ):
        stream_batch, encoded = _encode_streams(
            collector,
            group,
            actor,
            fields["prefix"][begin:end],
            prefix,
            decoder_kv=not cached_kv,
            round_index=round_index,
        )
        if encoded is None:
            encoded = actor.encode_batch(stream_batch)
        if encoded.dtype != torch.float32 or encoded.shape[0] != last - first:
            raise ValueError("merged snapshot inference needs FP32 memory, one row per stream")
        if memory is None:
            memory = encoded.new_zeros(layout.streams, layout.length, collector.actor.config.width)
        span = min(layout.length, encoded.shape[1])
        memory[first:last, :span].copy_(encoded[:, :span])
        if need_pos:
            if pos_seat is None:
                pos_seat = torch.zeros(
                    (layout.streams, layout.length), dtype=torch.uint8, device=memory.device
                )
                pos_round = torch.zeros(
                    (layout.streams, layout.length), dtype=torch.uint8, device=memory.device
                )
            ps_g, pr_g = extract_stream_pos(stream_batch, encoded.shape[1], pos_limit, memory.device)
            pos_seat[first:last, :span].copy_(ps_g[:, :span].to(torch.uint8))
            pos_round[first:last, :span].copy_(pr_g[:, :span].to(torch.uint8))
        del encoded
        mark("public_cache_or_collation", "snapshot")
    if cached_kv:
        # Per-identity encodes: every snapshot cache shares kv_pool, so one
        # page gather covers all streams, in layout (identity) order.
        cache = collector.caches[groups[0].identity]
        entries = [collector.caches[group.identity].entries[key] for group in groups for key in group.keys]
        decoder_kv = cache.decoder_kv_rows(
            entries, memory.shape[1], **({"composed": True} if collector.round_summary else {})
        )
        if cached_grid_kv:
            grid_kv = cache.grid_kv_rows(decoder_kv)
        mark("public_cache_or_collation", "snapshot")
    return memory, pos_seat, pos_round, decoder_kv, grid_kv, None


@torch.no_grad()
def _merged_snapshot_step(
    collector: HistoryCollector,
    plan: StepPlan,
    fields: dict[str, torch.Tensor],
    prefix: np.ndarray,
    mark: PhaseTimer,
    round_index: np.ndarray,
) -> tuple[torch.Tensor, ...]:
    """Score merged policies. A learner sharing this call still samples first."""
    from train.history_snapshot_batch import merged_greedy, merged_log_probs, merged_sample

    layout = plan.layout
    memory, pos_seat, pos_round, decoder_kv, grid_kv, load_public = _public_context(
        collector, plan, fields, prefix, mark, round_index
    )
    has_grid = collector.actor.config.grid_layers > 0
    need_pos = collector.actor.config.private_decoder_layers > 0
    learner_only = collector.snapshot_greedy and collector.store_cand_probs
    log_probs = merged_log_probs(
        collector.snapshot_heads,
        layout,
        fields,
        memory,
        pos_seat=pos_seat,
        pos_round=pos_round,
        group_slots=plan.slots,
        decoder_kv=decoder_kv,
        grid_kv=grid_kv,
        load_public=load_public,
        factor_scorer_input=collector.factor_scorer_input,
        candidate_router_triton=collector.candidate_router_triton,
        tiled_feedback=collector.grouped_router and collector.actor.candidate_router.tiled_feedback,
        split_report=collector.grouped_router and collector.actor.candidate_router.split_report,
        grouped_router=collector.grouped_router,
        return_logits=collector.snapshot_greedy, logits_only=learner_only,
        # Legacy scorers run without private positions or decoder acceleration.
        compact_kv=need_pos and collector.compact_snapshot_kv,
        grid_review_four_warps=need_pos and has_grid and collector.actor.grid.review_four_warps,
        grid_review_shared=need_pos and has_grid and collector.actor.grid.review_shared,
        grouped_graph=need_pos and collector.grouped_graph,
        short_graph=need_pos and collector.short_graph,
        fused_readout=need_pos and collector.fused_readout,
        fused_residual=need_pos and collector.fused_residual,
        live_norm=need_pos and collector.live_norm,
        grouped_tiles=need_pos and collector.grouped_tiles,
        rank_graph=need_pos and collector.rank_graph,
    )
    if collector.snapshot_greedy:
        if learner_only:
            from train.common.segments import segment_log_softmax

            logits = log_probs
            log_probs = torch.zeros_like(logits)
            if plan.merged[0].identity == LEARNER:
                end = layout.group_cands[0][1]
                log_probs[:end] = segment_log_softmax(
                    logits[:end], fields["cand_row"][:end], layout.group_rows[0][1])
        else:
            log_probs, logits = log_probs
        scores = logits if learner_only or collector.snapshot_heads.config.greedy_from_logits else log_probs
        # Identities are nonnegative and the groups are sorted. Only
        # the first group can be the learner, which always samples.
        first = plan.merged[0]
        width = first.max_candidates if first.identity == LEARNER else 0
        choice, chosen_logp = merged_greedy(
            log_probs, scores, layout, fields, learner_width=width, generator=collector.generator
        )
    else:
        choice, chosen_logp = merged_sample(log_probs, layout, fields, collector.generator)
    mark("actor_and_sampling", "snapshot")
    if collector.store_cand_probs and plan.merged[0].identity == LEARNER:
        return choice, chosen_logp.float(), log_probs[:layout.group_cands[0][1]].float().exp()
    return choice, chosen_logp.float()


def infer(
    collector: HistoryCollector,
    plan: StepPlan,
    uploaded: Sequence[torch.Tensor],
    prefix: np.ndarray,
    round_index: np.ndarray,
    stats: CollectStats,
    mark: PhaseTimer,
) -> list[tuple[int, np.ndarray, tuple[torch.Tensor, ...]]]:
    """Keep the learner's random draws before the merged opponents' draws."""
    pending = []
    for i, group in enumerate(plan.groups):
        start = i * GROUP_FIELDS
        fields = uploaded[start:start + GROUP_FIELDS]
        downloads = _infer_group(collector, group, fields, prefix, round_index, stats, mark)
        pending.append((group.identity, group.rows, downloads))
    if plan.layout is not None:
        merged = plan.merged_fields(uploaded)
        downloads = _merged_snapshot_step(collector, plan, merged, prefix, mark, round_index)
        if len(downloads) == 3:
            n = plan.layout.group_rows[0][1]
            pending.append((LEARNER, plan.layout.rows[:n],
                            (downloads[0][:n], downloads[1][:n], downloads[2])))
            if n < len(plan.layout.rows):
                pending.append((-1, plan.layout.rows[n:], (downloads[0][n:], downloads[1][n:])))
        else:
            pending.append((-1, plan.layout.rows, downloads))
        count_call(stats, "snapshot", plan.merged, collector.policy_decisions, collector.profile)
    return pending
