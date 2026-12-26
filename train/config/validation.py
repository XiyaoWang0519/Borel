"""Validate a history PPO run before any model, engine or worker is started.

Keep the check order stable across CLI parsing, resume and Python callers.
"""
from __future__ import annotations

from dataclasses import fields
import math
import numbers
from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

from train.config.architecture import check_architecture, parse_aux_heads
from train.config.options import ARCHIVE_FILTERS, TRIBUTE_POLICIES, WILD_USAGES

if TYPE_CHECKING:
    from train.history_config import HistoryPPOConfig
    from train.history_policy_config import HistoryPolicyConfig
    from train.history_rollout import HistoryCollector


def validate_updates(cfg: Any) -> None:
    if type(cfg.compile_learner) is not bool or type(cfg.fused_layer_norm) is not bool:
        raise ValueError("compile_learner and fused_layer_norm require booleans")
    if (cfg.compile_learner or cfg.fused_layer_norm) and (cfg.amp_bf16 or cfg.fp8_ffn):
        raise ValueError("learner fusion and compilation require FP32 or TF32")
    if (cfg.compile_learner or cfg.fused_layer_norm) and getattr(cfg, "learner_cuda_graphs", False):
        raise ValueError("learner fusion and compilation require learner_cuda_graphs off")
    if (cfg.optimizer not in ("adam", "muon") or cfg.muon_ns_steps < 1
            or not 0 <= cfg.muon_momentum < 1
            or any(not math.isfinite(x) or x < 0 for x in (cfg.muon_lr, cfg.muon_weight_decay))
            or min(cfg.actor_epochs, cfg.critic_epochs, cfg.critic_replay_updates,
                   cfg.paired_branch_points) < 0):
        raise ValueError("invalid optimizer or epoch/replay settings")


def check_run(c: HistoryPPOConfig) -> None:
    for f in fields(c):
        value = getattr(c, f.name)
        if (isinstance(value, numbers.Real) and not isinstance(value, (bool, int))
                and not math.isfinite(value)):  # Real also covers NumPy scalars
            raise ValueError(f"{f.name} must be finite")
    from train.common.async_env import lane_count
    if lane_count(c.num_envs, c.rollout_lanes, c.rollout_async_env) > 1 and c.wild_usage != "all":
        raise ValueError("asynchronous rollout requires full wild usage")
    validate_updates(c)
    actor, critic = c.actor_epochs or c.epochs, c.critic_epochs or c.epochs
    if c.learner_adam_graph and (c.optimizer == "muon" or actor > critic):
        raise ValueError("Muon and actor-only updates require eager optimizer steps")
    if (c.vrpo or c.ddp_shared_adam) and (c.critic_replay_updates or critic > actor):
        raise ValueError("critic-only rows require a state-value critic and unshared optimizer state")
    check_architecture(c)
    _check_training_kernels(c)
    _check_router_and_grid(c)
    _check_run_options(c)
    check_rollout(SimpleNamespace(**c.collector_options()), c)
    _check_rollout_cache(c)
    _check_rollout_graphs(c)
    _check_batches_and_ppo(c)
    _check_population(c)
    aux_heads = _check_objectives(c)
    _check_branches_and_vrpo(c, aux_heads)


def _check_training_kernels(c: HistoryPPOConfig) -> None:
    if c.teaching_warmup_updates < 0:
        raise ValueError("teaching_warmup_updates must be nonnegative")
    if c.learner_adam_graph and not c.fused_adam:
        raise ValueError("learner_adam_graph requires fused_adam")
    if c.ddp_shared_adam and not c.learner_adam_graph:
        raise ValueError("ddp_shared_adam requires learner_adam_graph")
    if (c.ddp_shared_router or c.ddp_shared_snapshots) and not (
            c.rollout_grouped_router and c.rollout_joint_learner and c.rollout_router_columns
            and c.candidate_router_width == 384):
        raise ValueError("ddp_shared_router / ddp_shared_snapshots require the joint grouped "
                         "FP32 router with 384-wide columns")
    if c.ddp_shared_snapshots and not c.batch_snapshot_encoder:
        raise ValueError("ddp_shared_snapshots requires batch_snapshot_encoder")
    if c.ddp_shared_adam and c.learner_cuda_graphs:
        raise ValueError("ddp_shared_adam changes parameter addresses inside learner_cuda_graphs")
    if (c.learner_head_grad or c.learner_head_stats) and c.tf32:
        raise ValueError("learner_head_grad and learner_head_stats require IEEE FP32")
    if c.learner_small_attention and c.tf32:
        raise ValueError("learner_small_attention requires IEEE FP32")
    if c.ddp_overlap_router and (
            c.candidate_router_width != 384 or c.candidate_router_rounds != 4
            or c.learner_cuda_graphs):
        raise ValueError("ddp_overlap_router needs the four-round 384-wide FP32 router "
                         "without learner_cuda_graphs")
    if c.learner_candidate_gate and (not c.candidate_router_rounds
                                        or c.candidate_router_width != 384):
        raise ValueError("learner_candidate_gate requires the 384-wide FP32 candidate router")
    if (c.learner_hidden_grad or c.learner_hidden_forward) and (
            not c.candidate_router_rounds or c.candidate_router_width != 384
            or c.negative_slope != .01):
        raise ValueError("learner_hidden_grad and learner_hidden_forward require the 384-wide "
                         "FP32 candidate router with negative_slope=0.01")


def _check_router_and_grid(c: HistoryPPOConfig) -> None:
    fp32_router = (
        c.candidate_router_triton
        and (c.candidate_router_slots, c.candidate_router_heads, c.candidate_router_width) == (8, 8, 384)
    )
    if c.learner_candidate_partials and not fp32_router:
        raise ValueError("learner_candidate_partials requires the FP32 "
                         "Triton router with 8 slots, 8 heads and width 384")
    for option in ("candidate_tiled_feedback", "candidate_split_report"):
        if getattr(c, option) and not (fp32_router and c.rollout_grouped_router):
            raise ValueError(f"{option} requires the grouped FP32 "
                             "Triton router with 8 slots, 8 heads and width 384")
    if c.learner_grid_init_partials and not (
            c.candidate_router_triton and c.grid_layers and c.grid_width == 128):
        raise ValueError("learner_grid_init_partials requires width-128 grid Triton attention")
    if (c.grid_review_four_warps or c.grid_review_shared or c.learner_review_partials) and not (
            c.candidate_router_triton and c.grid_layers and c.grid_reviews
            and c.grid_width == 128):
        raise ValueError("grid_review_four_warps, grid_review_shared and learner_review_partials require "
                         "candidate_router_triton and width-128 grid reviews")


def _check_run_options(c: HistoryPPOConfig) -> None:
    if c.checkpoint_overlap and not c.checkpoint_copy:
        raise ValueError("checkpoint_overlap requires checkpoint_copy")
    if c.profile_collection_warmup < 0:
        raise ValueError('profile_collection_warmup must not be negative')
    if c.wild_usage not in WILD_USAGES:
        raise ValueError(f"wild_usage must be one of {WILD_USAGES}")
    if c.tribute_policy not in TRIBUTE_POLICIES:
        raise ValueError(f"tribute_policy must be one of {TRIBUTE_POLICIES}")


def check_rollout(r: HistoryCollector | SimpleNamespace, model: HistoryPPOConfig | HistoryPolicyConfig) -> None:
    """Shared dependencies, using the same option names as the collector constructor."""
    if r.candidate_router_triton and not model.candidate_router_rounds:
        raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
    if r.factor_scorer_input and model.candidate_router_rounds:
        raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
    if r.paged_cache and not r.kv_cache:
        raise ValueError("rollout_paged_cache requires rollout_kv_cache")
    if r.triton_paged_attention and not r.paged_cache:
        raise ValueError("Triton paged attention requires rollout_paged_cache")
    if r.compact_context and not (
            r.triton_paged_attention and model.round_summary_tokens == 4 and model.max_rounds == 16):
        raise ValueError("rollout_compact_context requires Triton pages and 16 x 4 summaries")
    if r.page_span and not r.paged_cache:
        raise ValueError("rollout_page_span requires rollout_paged_cache")
    if r.prefill_learner_cache and not r.kv_cache:
        raise ValueError("rollout_prefill_learner_cache requires the match-keyed rollout_kv_cache")
    if r.batch_snapshot_encoder and not r.paged_cache:
        raise ValueError("batch_snapshot_encoder requires rollout_paged_cache")
    if r.grouped_router and not (r.batch_snapshot_policies and r.candidate_router_triton):
        raise ValueError("rollout_grouped_router needs batch_snapshot_policies, candidate_router_triton")
    if r.grouped_tiles and not r.grouped_router:
        raise ValueError("rollout_grouped_tiles needs grouped inference")
    if r.router_columns and not r.grouped_router:
        raise ValueError("rollout_router_columns needs grouped inference")
    if r.summary_graph and not (r.grouped_router and r.batch_snapshot_encoder and model.round_summary_tokens):
        raise ValueError("rollout_summary_graph needs grouped public round summaries")
    if r.summary_pages and not (r.summary_graph and r.snapshot_decoder_kv_cache):
        raise ValueError("rollout_summary_pages needs the summary graph and snapshot decoder cache")
    if r.decoder_graph and not (r.grouped_router and r.batch_snapshot_encoder
                                and r.snapshot_decoder_kv_cache and model.round_summary_tokens):
        raise ValueError("rollout_decoder_graph needs grouped round-summary decoder pages")
    if r.append_graph and not (r.grouped_router and r.batch_snapshot_encoder and r.triton_paged_attention):
        raise ValueError("rollout_append_graph needs the grouped Triton paged encoder")
    if r.rank_graph and not (r.grouped_router and model.private_rank_layers):
        raise ValueError("rollout_rank_graph needs grouped rank inference")
    if r.early_ranks and not (r.rank_graph and r.batch_snapshot_encoder and r.snapshot_decoder_kv_cache
                              and model.private_decoder_layers and model.grid_layers):
        raise ValueError("rollout_early_ranks requires the rank graph and merged decoder and grid pages")
    if r.reserve_slots and not r.grouped_graph:
        raise ValueError("rollout_reserve_slots requires rollout_grouped_graph")
    if r.short_graph and not r.grouped_graph:
        raise ValueError("rollout_short_graph requires rollout_grouped_graph")
    if r.grouped_graph and not (r.grouped_router and model.grid_layers and model.private_decoder_layers):
        raise ValueError("rollout_grouped_graph needs grouped grid inference and a private decoder")
    if r.joint_learner and not (r.batch_snapshot_encoder and r.decoder_kv_cache == r.snapshot_decoder_kv_cache):
        raise ValueError("rollout_joint_learner needs batch_snapshot_encoder and matching decoder KV cache settings")


def _check_rollout_cache(c: HistoryPPOConfig) -> None:
    if ((c.rollout_decoder_kv_cache or c.rollout_snapshot_decoder_kv_cache)
            and not (c.rollout_paged_cache and c.private_decoder_layers)):
        raise ValueError("decoder K/V cache requires rollout_paged_cache and a private decoder")
    if c.rollout_compact_snapshot_kv and not (c.private_decoder_layers and
                                                 c.batch_snapshot_policies):
        raise ValueError("compact snapshot K/V requires merged snapshot policies and a private decoder")
    if c.batch_snapshot_encoder and not c.batch_snapshot_policies:
        raise ValueError("batch_snapshot_encoder requires merged snapshot policies")
    if c.rollout_adaptive_trim and (c.rollout_trim_cuda_cache is False or (
            c.rollout_trim_cuda_cache is None and not c.batch_snapshot_policies)):
        raise ValueError("rollout_adaptive_trim requires CUDA allocator trims to be enabled")
    if c.ddp_coordinated_trim and not c.rollout_adaptive_trim:
        raise ValueError("ddp_coordinated_trim requires rollout_adaptive_trim")


def _check_rollout_graphs(c: HistoryPPOConfig) -> None:
    if c.rollout_grouped_tiles and not (
            c.candidate_router_width == 384
            and c.candidate_router_slots == 8):
        raise ValueError("rollout_grouped_tiles requires 384-wide grouped FP32 inference")
    if c.rollout_router_columns and not (
            c.candidate_router_width == 384
            and c.candidate_router_slots == 8 and c.candidate_router_heads == 8):
        raise ValueError("rollout_router_columns requires the grouped FP32 Borel 2 router")
    if c.rollout_summary_graph and not (
            c.round_summary_tokens == 4 and c.round_summary_layers == 2
            and c.max_rounds == 16 and c.width == 128 and c.heads == 8
            and c.negative_slope == .01):
        raise ValueError("rollout_summary_graph needs grouped Borel 2 summaries")
    if c.rollout_summary_pages and not (
            c.private_decoder_layers == 3 and c.grid_layers and c.grid_width == 128):
        raise ValueError("rollout_summary_pages needs the Borel 2 summary graph and decoder pages")
    if c.rollout_decoder_graph and not (
            c.private_decoder_layers == 3 and c.private_query_slots == 4
            and c.round_summary_tokens == 4 and c.max_rounds == 16
            and c.width == 128 and c.heads == 8 and c.negative_slope == .01
            and c.private_hidden == 1024 and c.trunk_hidden == 2048):
        raise ValueError("rollout_decoder_graph needs grouped Borel 2 decoder pages")
    if c.rollout_append_graph and not (
            c.rollout_snapshot_decoder_kv_cache
            and c.grid_layers):
        raise ValueError("rollout_append_graph requires grouped paged grid inference")
    if c.rollout_rank_graph and not (
            c.private_rank_layers == 4
            and c.private_rank_width == 192 and c.private_rank_heads == 8
            and c.private_hidden == 1024):
        raise ValueError("rollout_rank_graph needs grouped Borel 2 rank inference")
    if c.rollout_live_norm and not c.rollout_grouped_graph:
        raise ValueError("rollout_live_norm requires rollout_grouped_graph")
    if c.rollout_fused_residual and not (c.rollout_grouped_graph
                                            and c.candidate_router_width == 384
                                            and c.candidate_router_rounds == 4):
        raise ValueError("rollout_fused_residual requires a grouped graph with four 384-wide rounds")
    if c.rollout_fused_readout and not (
            c.rollout_grouped_graph and c.candidate_rank_readout
            and c.candidate_router_width == 384):
        raise ValueError("rollout_fused_readout requires a grouped graph and 384-wide rank readout")
    if c.rollout_grouped_graph and c.grid_width > 128:
        raise ValueError("rollout_grouped_graph requires rollout_grouped_router, "
                         "a private decoder, grid width <= 128")
    if c.rollout_wide_projection and not c.rollout_batched_attention:
        raise ValueError('rollout_wide_projection requires rollout_batched_attention')


def _check_batches_and_ppo(c: HistoryPPOConfig) -> None:
    if c.learner_cuda_graphs and not (
            c.private_rank_layers and c.round_summary_tokens and c.causal_sdpa):
        raise ValueError("learner_cuda_graphs needs a rank encoder, round summaries and causal_sdpa")
    if c.learner_length_groups < 0:
        raise ValueError("learner_length_groups must not be negative")
    if min(c.num_envs, c.steps_per_update, c.epochs, c.minibatch_matches,
           c.checkpoint_updates) <= 0:
        raise ValueError("environment, step, epoch, minibatch and checkpoint counts "
                         "must be positive")
    if c.balance_candidates and (
            c.microbatch_candidates <= 0 or 0 < c.microbatch_matches < c.minibatch_matches):
        raise ValueError("balance_candidates needs a positive candidate target and "
                         "room for a full minibatch of matches")
    if c.microbatch_adaptive and c.microbatch_candidates <= 0:
        raise ValueError("microbatch_adaptive requires a positive microbatch_candidates budget")
    if c.microbatch_candidates < 0:
        raise ValueError("microbatch_candidates must not be negative")
    if c.microbatch_matches < 0:
        raise ValueError("microbatch_matches must not be negative")
    if not 0 < c.gamma <= 1 or not 0 <= c.gae_lambda <= 1:
        raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
    if c.lr <= 0 or c.clip <= 0 or c.entropy < 0:
        raise ValueError("lr and clip must be positive; entropy must not be negative")


def _check_population(c: HistoryPPOConfig) -> None:
    if (c.snapshot_updates < 0 or c.population_recent < 1
            or not 0 <= c.snapshot_probability <= 1
            or c.population_archive_every < 0 or c.population_archive_size < 1
            or not 0 <= c.population_archive_share <= 1):
        raise ValueError("invalid population schedule")
    if c.population_archive_filter not in ARCHIVE_FILTERS:
        raise ValueError(f"population_archive_filter must be one of {ARCHIVE_FILTERS}")
    if not 0 <= c.population_archive_min_tv <= 1:
        raise ValueError("population_archive_min_tv must be finite and in [0, 1]")
    if c.population_archive_max_age_updates < 0:
        raise ValueError("population_archive_max_age_updates must not be negative")
    if c.population_behavior_probe_rows < 1:
        raise ValueError("population_behavior_probe_rows must be positive")


def _check_objectives(c: HistoryPPOConfig) -> tuple[str, ...]:
    if c.response_coef < 0:
        raise ValueError("response_coef must be finite and nonnegative")
    if c.response_mode != "none" and c.response_coef == 0:
        raise ValueError("prediction arms require a positive response_coef")
    if c.learner_chosen_response and c.response_mode != "auxiliary":
        raise ValueError("learner_chosen_response needs the auxiliary response mode")
    aux_heads = parse_aux_heads(c.aux_heads)
    if c.aux_coef < 0 or c.aux_warmup_updates < 0:
        raise ValueError("aux_coef must be finite and nonnegative; aux_warmup_updates >= 0")
    if c.aux_heads and c.aux_coef == 0:
        raise ValueError("auxiliary heads require a positive aux_coef")
    if c.can_beat_candidates < 1:
        raise ValueError("can_beat_candidates must be positive")
    if not (0.0 < c.entropy_floor <= 1.0):
        raise ValueError("entropy_floor must lie in (0, 1] (1 is off)")
    if not (0.0 <= c.entropy_clear_low < c.entropy_clear_high <= 1.0):
        raise ValueError("entropy_clear_low < entropy_clear_high, both in [0, 1], required")
    if not (0 <= c.entropy_tighten_start <= c.entropy_tighten_end):
        raise ValueError("0 <= entropy_tighten_start <= entropy_tighten_end required")
    if c.entropy_relax_period < 0 or not 0.0 <= c.entropy_relax_share <= 1.0:
        raise ValueError("entropy_relax_period >= 0 and entropy_relax_share in [0, 1] required")
    if c.entropy_relax_period and c.entropy_floor == 1.0:
        raise ValueError("entropy_relax_period relaxes a tightened entropy weight: it needs "
                         "entropy_floor < 1")
    if not 0.0 <= c.solo_learner_share <= 1.0:
        raise ValueError("solo_learner_share must lie in [0, 1]")
    return aux_heads


def _check_branches_and_vrpo(c: HistoryPPOConfig, aux_heads: tuple[str, ...]) -> None:
    if c.branch_points < 0 or c.branch_candidates < 2:
        raise ValueError("branch_points must not be negative; branch_candidates >= 2")
    if not 0.0 <= c.branch_confident_share <= 1.0:
        raise ValueError("branch_confident_share must lie in [0, 1]")
    if not math.isfinite(c.branch_coef) or c.branch_coef < 0 or c.branch_warmup_updates < 0:
        raise ValueError("branch_coef must be finite and nonnegative; branch_warmup_updates >= 0")
    if c.branch_points:
        if "branch" not in aux_heads:
            raise ValueError("branch_points needs the branch head (--aux-heads ...,branch)")
        if c.tribute_policy != "heuristic":
            raise ValueError("branch learning does not support tribute_policy=learned yet")
        if c.rollout_joint_learner:
            raise ValueError("branch learning needs the learner's own actor call; "
                             "rollout_joint_learner is not supported")
    if c.q_cv_frozen_lag != 1:
        raise ValueError("q_cv_frozen_lag only supports 1")
    if not c.q_cv and (c.q_cv_auto_alpha or c.q_cv_alpha_current or c.q_cv_alpha_future != 1):
        raise ValueError("Q calibration and coefficients require q_cv")
    if c.q_cv and (not c.snapshot_greedy or c.tribute_policy != "heuristic" or c.wild_usage != "all"):
        raise ValueError("q_cv requires --snapshot-greedy, heuristic tribute and all wild usages")
    if c.snapshot_static_aux_weight < 0:
        raise ValueError("snapshot_static_aux_weight must be nonnegative")
    if c.snapshot_static_aux and not {"belief", "rank_count"}.intersection(aux_heads):
        raise ValueError("snapshot_static_aux needs belief or rank_count")
    if c.vrpo:
        if not c.snapshot_greedy:
            raise ValueError("vrpo requires --snapshot-greedy")
        if c.tribute_policy != "heuristic":
            raise ValueError("vrpo requires tribute_policy=heuristic")
        if c.rollout_joint_learner:
            raise ValueError("vrpo needs the learner's own actor call; "
                             "rollout_joint_learner is not supported")
