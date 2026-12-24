"""Constraints for stand-alone collectors, including device and model checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from train.config.validation import check_rollout

if TYPE_CHECKING:
    from train.history_rollout import HistoryCollector


def validate_collector(collector: HistoryCollector) -> None:
    """Check the actual actor and device even for callers outside the PPO CLI."""
    actor = collector.actor
    check_rollout(collector, actor.config)
    if collector.round_summary and collector.batch_snapshot_policies and not collector.kv_cache:
        raise ValueError("merged snapshot inference of a round-summary actor needs the rollout KV cache")
    if collector.joint_learner and not collector.batch_snapshot_policies:
        raise ValueError("joint_learner needs merged snapshot policies")
    if collector.summary_pages:
        from train.history_summary_pages import require_page_stack

        require_page_stack(collector.device)
    if collector.candidate_router_triton:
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
