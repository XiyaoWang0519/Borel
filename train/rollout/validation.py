"""Constraints for stand-alone collectors, including device and model checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from train.history_rollout import HistoryCollector


def validate_collector(collector: HistoryCollector) -> None:
    """Check the actual actor and device even for callers outside the PPO CLI."""
    actor = collector.actor
    if actor.config.candidate_router_rounds > 0 and collector.factor_scorer_input:
        raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
    if collector.round_summary:
        if collector.batch_snapshot_policies and not collector.kv_cache:
            raise ValueError(
                "merged snapshot inference of a round-summary actor needs the rollout KV cache"
            )
    if collector.paged_cache and not collector.kv_cache:
        raise ValueError("the paged KV cache requires the KV cache")
    if collector.batch_snapshot_encoder and not collector.paged_cache:
        raise ValueError("merged snapshot encoding requires the paged KV cache")
    if collector.page_span and not collector.paged_cache:
        raise ValueError("page-padded spans require the paged KV cache")
    if collector.prefill_learner_cache and not collector.kv_cache:
        raise ValueError("learner cache prefill requires the KV cache")
    if collector.joint_learner and not (
        collector.batch_snapshot_encoder
        and collector.batch_snapshot_policies
        and collector.kv_cache
        and collector.decoder_kv_cache == collector.snapshot_decoder_kv_cache
    ):
        raise ValueError("joint_learner needs merged, paged inference with matching decoder caches")
    if collector.reserve_slots and not collector.grouped_graph:
        raise ValueError("reserve_slots needs the grouped CUDA graph")
    if collector.short_graph and not collector.grouped_graph:
        raise ValueError("short_graph needs grouped_graph")
    if collector.grouped_tiles and not collector.grouped_router:
        raise ValueError("grouped_tiles needs grouped inference")
    if collector.router_columns and not collector.grouped_router:
        raise ValueError("router_columns needs grouped inference")
    if collector.summary_graph and not (
        collector.grouped_router and collector.batch_snapshot_encoder and actor.config.round_summary_tokens
    ):
        raise ValueError("summary_graph needs grouped public round summaries")
    if collector.summary_pages:
        from train.history_summary_pages import require_page_stack

        if not collector.summary_graph or not collector.snapshot_decoder_kv_cache:
            raise ValueError("summary_pages needs the summary graph and snapshot decoder cache")
        require_page_stack(collector.device)
    if collector.early_ranks and not (
        collector.rank_graph
        and collector.batch_snapshot_encoder
        and collector.kv_cache
        and collector.paged_cache
        and collector.snapshot_decoder_kv_cache
        and actor.config.private_decoder_layers
        and actor.config.grid_layers
    ):
        raise ValueError("early_ranks requires the rank graph and merged decoder and grid pages")
    if collector.decoder_graph and not (
        collector.grouped_router
        and collector.batch_snapshot_encoder
        and collector.snapshot_decoder_kv_cache
        and actor.config.round_summary_tokens
    ):
        raise ValueError("decoder_graph needs grouped round-summary decoder pages")
    if collector.append_graph and not (
        collector.grouped_router and collector.batch_snapshot_encoder and collector.triton_paged_attention
    ):
        raise ValueError("append_graph needs the grouped Triton paged encoder")
    if collector.rank_graph and not (collector.grouped_router and actor.config.private_rank_layers):
        raise ValueError("rank_graph needs grouped rank inference")
    if collector.grouped_graph and not (
        collector.grouped_router and actor.config.grid_layers and actor.config.private_decoder_layers
    ):
        raise ValueError("grouped_graph needs grouped grid inference and a private decoder")
    if collector.grouped_router and not (
        collector.batch_snapshot_policies and collector.candidate_router_triton
    ):
        raise ValueError("grouped_router requires merged inference and Triton router attention")
    if collector.compact_context and not (
        collector.triton_paged_attention
        and actor.config.round_summary_tokens == 4
        and actor.config.max_rounds == 16
    ):
        raise ValueError("compact_context needs Triton pages and 16 x 4 summaries")
    _validate_kernels(collector)


def _validate_kernels(collector: HistoryCollector) -> None:
    actor = collector.actor
    if collector.candidate_router_triton:
        if actor.config.candidate_router_rounds == 0:
            raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
        from train.history_candidate_router import require_router_triton

        require_router_triton(
            collector.device,
            actor.bos.dtype,
            actor.config.candidate_router_slots,
            actor.config.candidate_router_width // actor.config.candidate_router_heads,
        )
    if (
        collector.grouped_router
        and torch.backends.cuda.matmul.allow_tf32
        and torch.cuda.get_device_capability(collector.device)[0] < 8
    ):
        raise RuntimeError("TF32 grouped projections require NVIDIA Ampere or newer")
    if collector.triton_paged_attention:
        from train.history_paged_attention import require_triton

        if not collector.paged_cache:
            raise ValueError("Triton paged attention requires a paged cache")
        require_triton(collector.device, actor.bos.dtype, actor.config.width // actor.config.heads)
    if (collector.decoder_kv_cache or collector.snapshot_decoder_kv_cache) and not (
        collector.paged_cache and actor.private_decoder is not None
    ):
        raise ValueError("decoder K/V cache requires a paged cache and private decoder")
    if collector.compact_snapshot_kv and actor.private_decoder is None:
        raise ValueError("compact snapshot K/V requires a private decoder")
    if collector.batch_snapshot_policies:
        from train.history_snapshot_weights import validate_actor

        validate_actor(actor)
