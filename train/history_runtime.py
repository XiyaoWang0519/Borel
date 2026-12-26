"""Runtime assembly for the history PPO trainer."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from train.history_branch import BranchSampler
from train.history_learner_graphs import LearnerGraphs
from train.history_rollout import HistoryCollector

if TYPE_CHECKING:
    from train.common.critic import HistoryCritic
    from train.history_config import HistoryPPOConfig
    from train.history_model import HistoryActor
    from train.history_ppo import HistoryTrainer


def configure_actor(actor: HistoryActor, critic: HistoryCritic, config: HistoryPPOConfig,
                    device: torch.device) -> HistoryActor:
    """Move the actor to the device and configure kernels before graph setup."""
    # Dropout is zero, so train mode is the same policy as eval mode; staying
    # in train mode keeps the encoder on one kernel path for both the
    # sampling log-probabilities and the learner's recomputation.
    actor = actor.to(device).train()
    actor.causal_sdpa = config.causal_sdpa
    actor.batched_private_attention = config.rollout_batched_attention
    actor.wide_private_projection = config.rollout_wide_projection
    actor.batched_match_attention = config.learner_batched_attention
    actor.factor_scorer_input = config.factor_scorer_input
    if config.candidate_router_triton:
        from train.history_candidate_router import require_router_triton
        require_router_triton(
            device, actor.bos.dtype, actor.config.candidate_router_slots,
            actor.config.candidate_router_width // actor.config.candidate_router_heads,
        )
        actor.candidate_router_triton = True
        actor.candidate_router.tiled_feedback = config.candidate_tiled_feedback
        if config.candidate_split_report:
            from train.history_candidate_gate import require_gate_stack
            require_gate_stack(device, "candidate_split_report")
            actor.candidate_router.split_report = True
        actor.candidate_router.partials = config.learner_candidate_partials
        if actor.grid is not None:
            actor.grid.review_four_warps = config.grid_review_four_warps
            actor.grid.review_shared = config.grid_review_shared
            actor.grid.review_partials = config.learner_review_partials
            actor.grid.init_partials = config.learner_grid_init_partials
    if config.learner_small_attention:
        from train.history_small_attention import enable_small_attention
        enable_small_attention(device, actor, critic)
    if config.learner_candidate_gate:
        from train.history_candidate_gate import enable_candidate_gate
        enable_candidate_gate(device, actor.candidate_router)
    if config.learner_hidden_grad:
        from train.history_candidate_ffn import enable_hidden_grad
        enable_hidden_grad(device, actor.candidate_router)
    if config.learner_hidden_forward:
        from train.history_candidate_ffn import enable_hidden_forward
        enable_hidden_forward(device, actor.candidate_router)
    if config.rollout_fused_residual:
        from train.history_candidate_gate import require_gate_stack
        require_gate_stack(device, "rollout_fused_residual")
    if config.learner_parallel_norm or config.learner_head_grad or config.learner_head_stats:
        from train.history_parallel_norm import enable_parallel_norm
        enable_parallel_norm(device, actor, critic,
                             affine=config.learner_parallel_norm,
                             input_grad=config.learner_head_grad,
                             stats=config.learner_head_stats)
    return actor


def make_learner_graphs(cfg: HistoryPPOConfig, actor: HistoryActor,
                        device: torch.device) -> LearnerGraphs | None:
    """Prepare the optional replay blocks before the first backward pass."""
    if not cfg.learner_cuda_graphs:
        return None
    if device.type != "cuda":
        raise ValueError("learner_cuda_graphs requires a CUDA training device")
    matches = min(cfg.microbatch_matches or cfg.minibatch_matches, cfg.minibatch_matches)
    # Capture on the actor's device even for a single-process --device cuda:N.
    # PyTorch may reuse its first capture stream across graph invocations.
    with torch.cuda.device(device):
        stream = getattr(torch.cuda.graph, "default_capture_stream", None)
        if stream is not None and stream.device != actor.bos.device:
            import warnings
            warnings.warn("CUDA graph stream belongs to another GPU, using eager learning")
            return None
        return LearnerGraphs(actor, matches)


def make_collector(trainer: HistoryTrainer) -> HistoryCollector:
    """The rollout collector over this trainer's env, store and buffer."""
    config = trainer.config
    collector = HistoryCollector(
        trainer.env, trainer.actor, trainer.store, trainer.buffer,
        trainer.generator, trainer.device,
        seat_policy=trainer.population.assignment,
        resolve_policy=trainer.resolve_rollout_policy,
        assignment_log=trainer.population_event,
        identity_update=(trainer.identity_update
                         if trainer.critic.config.critic_seat_identity else None),
        profile=trainer.collection_profiled(),
        **config.collector_options(),
    )
    if config.branch_points:
        collector.branch_sampler = BranchSampler(config.branch_points,
                                                 config.branch_confident_share, (config.seed,))
    if config.snapshot_static_aux:
        from train.common.buffer import SequenceRolloutBuffer
        collector.static_buffer = SequenceRolloutBuffer()
    if config.vrpo or config.q_cv:
        collector.store_cand_probs = True
    return collector


def trim_cuda_cache(device: torch.device, adaptive: bool, point: str,
                    trims: dict[str, dict]) -> None:
    """Record CUDA allocator cache trimming at a collection or learner boundary."""
    begin = time.perf_counter()
    record = dict(reserved_before=0, allocated_before=0, reserved_after=0,
                  allocated_after=0)
    if device.type == "cuda":
        # Query device-wide headroom at the ordinary phase boundary.
        # Other processes on this GPU may own most of the reservation.
        if adaptive:
            free, total = torch.cuda.mem_get_info(device)
            skip = 5 * free > total
            record.update(free_before=free, device_total=total, skipped=skip)
            if skip:
                reserved = torch.cuda.memory_reserved(device)
                allocated = torch.cuda.memory_allocated(device)
                record.update(reserved_before=reserved, allocated_before=allocated,
                              reserved_after=reserved, allocated_after=allocated,
                              seconds=time.perf_counter() - begin)
                trims[point] = record
                return
        torch.cuda.synchronize(device)
        record.update(reserved_before=torch.cuda.memory_reserved(device),
                      allocated_before=torch.cuda.memory_allocated(device))
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        record.update(reserved_after=torch.cuda.memory_reserved(device),
                      allocated_after=torch.cuda.memory_allocated(device))
    record["seconds"] = time.perf_counter() - begin
    trims[point] = record
