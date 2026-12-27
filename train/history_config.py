"""Run configuration and CLI for cold-start history PPO.

Every run option is one ``HistoryPPOConfig`` field declared with ``_opt``: its
default, help text and choices, whether ``--resume-set`` may change it
(``resume``) and whether it reaches the stored architecture (``policy``).
``build_parser``, ``RESUME_OVERRIDES``, ``parse_resume_overrides`` and
``HistoryPPOConfig.policy_config`` are generated from those declarations. Field
``foo_bar`` is the flag ``--foo-bar``; a ``bool`` field is a switch that is off
by default.

The configuration can be parsed with just the standard library. Architecture
and run checks live in ``train.config``. The engine and the policy class are
loaded on demand.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields
from typing import Any, TYPE_CHECKING

from train.config.architecture import (
    AUX_HEADS as _AUX_HEADS,
    PRIVATE_OBS_MODES as _PRIVATE_OBS_MODES,
    RESPONSE_MODES as _RESPONSE_MODES,
    check_architecture as check_architecture,
)
from train.config.compatibility import (
    RETIRED_OPTIONS as RETIRED_OPTIONS,
    RETIRED_SETTINGS as RETIRED_SETTINGS,
    RETIRED_SWITCHES as RETIRED_SWITCHES,
    check_retired_options,
)
from train.config.options import (
    ARCHIVE_FILTERS as _ARCHIVE_FILTERS,
    DEFAULT_BEHAVIOR_PROBE_ROWS,
    DEFAULT_BEHAVIOR_PROBE_SEED,
    REWARD_SEMANTICS as REWARD_SEMANTICS,
    TRIBUTE_POLICIES,
    WILD_USAGES as _WILD_USAGES,
    reward_semantics as reward_semantics,
)
from train.config.validation import check_run

if TYPE_CHECKING:
    from train.history_policy_config import HistoryPolicyConfig


def _opt(default: Any, help: str | None = None, *, resume: bool = False,
         policy: bool | str = False, choices: tuple | None = None, cli: bool = True,
         quiet: bool = False, kw_only: bool = False,
         collector: bool = False, runtime: bool = False) -> Any:
    """Declare a ``HistoryPPOConfig`` option.

    ``resume``: ``--resume-set`` may change it on a resumed run.
    ``policy``: copied into ``policy_config()``; a field name instead of True
    copies it only while that field is nonzero.
    ``collector``: forward to HistoryCollector without the rollout_ prefix.
    ``runtime``: allow the segment launcher and speed comparators to vary this
    execution option while retaining their fixed recipe.
    ``cli``: False when another parser adds the flag (``history_ddp``).
    ``quiet``: left out of the stored configuration (``config_dict``) while at
    its default, so a run that does not use it stores exactly the keys it stored
    before the option existed. Borel 2 options (December 2026) are quiet.
    """
    return field(default=default, kw_only=kw_only, metadata=dict(
        help=help, resume=resume, policy=policy, choices=choices, cli=cli, quiet=quiet,
        collector=collector, runtime=runtime))


def _runtime_switch(help: str, *, collector: bool = False) -> Any:
    """Keep opt-in execution switches out of the original positional signature."""
    return _opt(False, help, resume=True, quiet=True, kw_only=True, runtime=True, collector=collector)


def config_dict(config: Any) -> dict[str, Any]:
    """``asdict(config)`` without the quiet options that are at their default
    (``from_payload`` fills them back in)."""
    from dataclasses import asdict

    record = asdict(config)
    for f in fields(config):
        if f.metadata.get("quiet") and record[f.name] == f.default:
            del record[f.name]
    return record


# Notes on numerics in the help texts. "Tier 2": FP32 throughout, but the
# reduction order differs from the reference path, so results agree within
# float noise, not bitwise; "snapshot seats only" leaves learner rows bitwise.
@dataclass
class HistoryPPOConfig:
    # ---- architecture (HistoryPolicyConfig) ----
    width: int = _opt(64, policy=True)
    layers: int = _opt(2, policy=True)
    heads: int = _opt(4, policy=True)
    max_rounds: int = _opt(16, policy=True)
    response_mode: str = _opt("none", policy=True, choices=_RESPONSE_MODES)
    response_coef: float = _opt(0.1)
    aux_heads: str = _opt(
        "", f"auxiliary heads on the shared encoder, a comma-separated subset of "
            f"{','.join(_AUX_HEADS)} (train/history_aux.py). A resume may add heads to a "
            "trained lineage: the policy is unchanged, only the new heads start fresh",
        policy=True, resume=True)
    aux_coef: float = _opt(0.1, "weight of the summed auxiliary losses in the actor loss",
                           resume=True)
    aux_warmup_updates: int = _opt(
        0, "ramp the auxiliary weight linearly over this many updates from the heads' "
           "insertion (0: full weight at once)", resume=True)
    branch_points: int = _opt(
        0, "branch learning (train/history_branch.py): learner Play decisions per update "
           "played on from a few candidates, all four seats greedy to the round end; "
           "0 is off. Needs the branch head (--aux-heads ...,branch)",
        resume=True, quiet=True)
    branch_candidates: int = _opt(
        4, "branch learning: candidates per point, the highest-scored and the executed one "
           "included", resume=True, quiet=True)
    branch_confident_share: float = _opt(
        0.2, "branch learning: share of the points drawn among confident decisions (top "
             "probability at least 0.9); the rest among hesitant ones (top two within 0.2)",
        resume=True, quiet=True)
    branch_coef: float = _opt(
        0.05, "branch learning: weight of the branch value loss in the actor loss (0: the "
              "branches are played and recorded, nothing is learned from them)",
        resume=True, quiet=True)
    branch_warmup_updates: int = _opt(
        20, "branch learning: ramp branch_coef linearly over this many updates from the "
            "update branching started", resume=True, quiet=True)
    can_beat_candidates: int = _opt(
        4, "can_beat head: candidates labelled per Play row, the executed one and the "
           "most probable others (passes never)", resume=True, quiet=True)
    # Exploration schedule (Borel 2 component 5, train/history_exploration.py): the
    # entropy bonus weighted per decision; the stored logp stays the sampling law's.
    entropy_floor: float = _opt(
        1.0, "exploration schedule: lowest per-decision weight of the entropy bonus, for a "
             "decision whose top probability reaches entropy_clear_high at the end of the "
             "tightening (in (0, 1]; 1 is off: every weight is 1, the global --entropy)",
        resume=True, quiet=True)
    entropy_clear_low: float = _opt(
        0.5, "exploration schedule: top probability up to which a decision keeps weight 1",
        resume=True, quiet=True)
    entropy_clear_high: float = _opt(
        0.9, "exploration schedule: top probability from which a decision takes the floor",
        resume=True, quiet=True)
    entropy_tighten_start: int = _opt(
        200_000_000, "exploration schedule: decisions (all processes, checkpoint total) before "
                     "the tightening starts", resume=True, quiet=True)
    entropy_tighten_end: int = _opt(
        1_000_000_000, "exploration schedule: decisions at which the tightening is complete",
        resume=True, quiet=True)
    entropy_relax_period: int = _opt(
        0, "exploration schedule: updates per relaxation window; in each window a share of "
           "the tables (entropy_relax_share, drawn from seed, rank, window and table) keep "
           "weight 1 (0: off)", resume=True, quiet=True)
    entropy_relax_share: float = _opt(
        0.2, "exploration schedule: share of tables relaxed in each window", resume=True,
        quiet=True)
    solo_learner_share: float = _opt(
        0.0, "exploration schedule: share of new tables with one current-model seat and "
             "three snapshot seats (when snapshots exist; 0 draws nothing extra)",
        resume=True, quiet=True)
    private_decoder_layers: int = _opt(
        0, "layers in the relative-position private cross-decoder (0: legacy)", policy=True)
    private_query_slots: int = _opt(
        1, "query slots per decision in PrivateCrossDecoder (1: single slot)", policy=True)
    round_summary_tokens: int = _opt(
        0, "route A (train/history_round_summary.py): summary vectors per finished round "
           "(a positive multiple of 4, 4 recommended); the current round stays a raw event "
           "stream (0: whole-match history); needs --private-decoder-layers >= 1; fresh "
           "lineages only", policy=True)
    round_summary_layers: int = _opt(
        2, "layers of the round summarizer when --round-summary-tokens is positive",
        policy=True)
    private_rank_layers: int = _opt(
        0, "15-rank structured private frontend (train/history_rank_encoder.py): layers of "
           "16 x 16 attention over 15 rank drawers and one global drawer (0: private MLP); "
           "needs --private-hidden > 0; fresh lineages only", policy="private_rank_layers")
    private_rank_width: int = _opt(192, "width of each rank-field drawer token",
                                   policy="private_rank_layers")
    private_rank_heads: int = _opt(8, "attention heads of the rank-field layers",
                                   policy="private_rank_layers")
    candidate_rank_readout: bool = _opt(
        False, "add each candidate's rank tokens (weighted by its cards' ranks) to its router "
               "input; needs --private-rank-layers and --candidate-router-rounds",
        policy="private_rank_layers")
    grid_layers: int = _opt(0, "Borel 2 row/column layers (0 disables the grid)",
                            policy=True, quiet=True)
    grid_width: int = _opt(128, "width per grid slot", policy="grid_layers", quiet=True)
    grid_reviews: str = _opt("1,3", "comma-separated rounds after which to reread public history",
                             policy="grid_layers", quiet=True)
    critic_teaching: bool = _opt(False, "predict detached critic slots from the grid",
                                 policy=True, quiet=True)
    teaching_warmup_updates: int = _opt(100, "updates to ramp only critic teaching to 0.10",
                                       quiet=True)
    critic_rank_layers: int = _opt(
        0, "16-slot four-hand rank-field critic (train/history_critic.py): layers of "
           "16 x 16 attention over 15 rank drawers and one global drawer (0: flat MLP critic); "
           "training-only, fresh lineages only", policy="critic_rank_layers", quiet=True)
    critic_rank_width: int = _opt(
        256, "drawer width of the 16-slot rank-field critic (recommended: 256 with 4 layers, "
             "~4.4M params)", policy="critic_rank_layers", quiet=True)
    critic_rank_heads: int = _opt(
        8, "attention heads of the 16-slot rank-field critic",
        policy="critic_rank_layers", quiet=True)
    q_cv: bool = _opt(False, "frozen structured afterstate Q control variate",
                      policy=True, quiet=True, kw_only=True)
    q_cv_frozen_lag: int = _opt(1, "use the previous completed update's critic", quiet=True, kw_only=True)
    q_cv_alpha_future: float = _opt(1.0, "fixed future residual coefficient", quiet=True, kw_only=True)
    q_cv_alpha_current: float = _opt(0.0, "unclipped current-action control coefficient", quiet=True, kw_only=True)
    q_cv_auto_alpha: bool = _opt(False, "use held-out previous update calibration", quiet=True, kw_only=True)
    snapshot_static_aux_weight: float = _opt(1.0, "multiplier on scheduled static supervision", quiet=True, kw_only=True)
    snapshot_static_aux: bool = _opt(False, "train belief/count heads on snapshot play", quiet=True, kw_only=True)
    vrpo: bool = _opt(
        False, "online VRPO / Q-boosting (train/q_boost.py): add a candidate Q-head to the "
               "critic, store learner candidate probabilities and back up over both teams' "
               "learner rows per round; requires --snapshot-greedy and heuristic tribute; "
               "fresh lineages only", policy="vrpo", quiet=True)
    vrpo_q_width: int = _opt(
        256, "candidate Q-head projection width when --vrpo is on",
        policy="vrpo", quiet=True)
    critic_calibration: bool = _opt(
        False, "log pre-update state value errors against realized team net levels by own hand size",
        resume=True, quiet=True)
    private_obs_mode: str = _opt(
        "full", "actor observation mode: 'full' (legacy), 'card_counter', or "
                "'card_counter_tribute' (card_counter plus the public tribute exchanges and "
                "known tribute holdings)", policy=True, choices=_PRIVATE_OBS_MODES)
    # ---- rollout ----
    rollout_async_env: bool = _opt(False, "prefetch the next bank (two banks by default)",
                                   resume=True, quiet=True, kw_only=True)
    rollout_lanes: int = _opt(1, "split num_envs across asynchronous lanes of up to 128 rows",
                              resume=True, quiet=True, kw_only=True)
    num_envs: int = _opt(16, resume=True)
    num_threads: int = _opt(1, resume=True)
    steps_per_update: int = _opt(64)
    seed: int = _opt(0)
    wild_usage: str = _opt(
        "all", "canonical wild-card enumeration: 'all' (default) allows substituting a wild "
               "card for an owned natural card; 'minimal' restricts wild cards to genuine "
               "shortfalls. Changes move generation, hence the dynamics",
        resume=True, choices=_WILD_USAGES)
    tribute_policy: str = _opt(
        "heuristic", "who chooses tribute and back-tribute cards: 'heuristic' (default, the "
                     "engine's fixed rule; exchange rows never train) or 'learned' (the "
                     "policy chooses and its multi-candidate exchange rows are PPO rows). "
                     "Fixed for a lineage", choices=TRIBUTE_POLICIES, collector=True)
    causal_sdpa: bool = _opt(False)
    rollout_kv_cache: bool = _opt(
        False, "public-only KV cache, invalidated across learner updates", collector=True)
    rollout_batched_attention: bool = _opt(False)
    rollout_wide_projection: bool = _opt(
        False, "with --rollout-batched-attention: one q/out projection over all rows "
               "(FP32; reduction order differs, not bitwise)")
    learner_batched_attention: bool = _opt(
        False, "learner: all matches of a minibatch in one padded attention call (FP32; "
               "reduction order differs, not bitwise)")
    learner_length_groups: int = _opt(
        0, "learner: encode each minibatch in up to N length groups, each stream only as "
           "far as its rows read; same loss, far less padding (FP32; not bitwise)",
        resume=True)
    fused_layer_norm: bool = _runtime_switch("use Triton FP32 learner LayerNorm where supported")
    compile_learner: bool = _runtime_switch("compile whole learner stacks with dynamic shapes")
    fused_adam: bool = _opt(
        False, "use fused FP32 Adam on CUDA for both networks (not bitwise)", resume=True)
    learner_cuda_graphs: bool = _opt(
        False, "replay the rank encoder, public stream and round summary during PPO on CUDA "
               "with bounded padding and eager fallback", resume=True, runtime=True)
    learner_small_attention: bool = _runtime_switch(
        "ordered FP32 rank and board attention products during learning (SM89+)")
    learner_candidate_gate: bool = _runtime_switch(
        "fuse FP32 candidate FFN residuals and their gates during learning (SM89+)")
    learner_hidden_grad: bool = _runtime_switch(
        "fuse the FP32 candidate FFN hidden gradient with LeakyReLU (SM89+)")
    learner_hidden_forward: bool = _runtime_switch(
        "fuse the FP32 candidate FFN first projection, bias and LeakyReLU (SM89+)")
    learner_parallel_norm: bool = _runtime_switch(
        "parallel FP32 affine gradients for narrow Q/K LayerNorm in the rank encoders "
        "and candidate router (NVIDIA CUDA, Triton)")
    learner_head_grad: bool = _runtime_switch(
        "parallel IEEE FP32 input gradients for narrow Q/K LayerNorm on NVIDIA CUDA")
    learner_head_stats: bool = _runtime_switch(
        "parallel IEEE FP32 Welford statistics for narrow Q/K LayerNorm on NVIDIA CUDA")
    learner_chosen_response: bool = _opt(
        False, "learner, auxiliary response mode: run the response head on executed "
               "candidates only, the rows its loss reads; the policy still scores every "
               "candidate (FP32; not bitwise)", resume=True)
    factor_scorer_input: bool = _opt(
        False, "split the candidate scorer's first linear layer (and that of the "
               "all-candidate response head) into per-decision and per-candidate halves so "
               "shared state/context columns are projected once per decision (FP32; "
               "summation order differs)", resume=True, collector=True)
    candidate_router_triton: bool = _opt(
        False, "fused FP32 Triton report/feedback attention for candidate_router on NVIDIA "
               "CUDA (no 4D candidate expansion; deterministic)", resume=True, collector=True)
    candidate_tiled_feedback: bool = _runtime_switch(
        "parallelize feedback over groups of 16 legal candidates in the FP32 router")
    candidate_split_report: bool = _runtime_switch(
        "calculate 64-candidate report scores in parallel and combine in order")
    learner_candidate_partials: bool = _runtime_switch(
        "split FP32 router backward into candidate gradients and ordered board sums")
    grid_review_four_warps: bool = _runtime_switch(
        "use four warps per width-128 Triton seat review in collection and learning")
    grid_review_shared: bool = _runtime_switch(
        "compute FP32 query-key scores once for all four seats of a width-128 review")
    learner_review_partials: bool = _runtime_switch(
        "reuse width-128 Triton seat review derivatives across backward kernels")
    learner_grid_init_partials: bool = _runtime_switch(
        "reuse width-128 grid initialization probabilities and score derivatives")
    learner_prefetch: bool = _runtime_switch(
        "pack the next minibatch's first chunk after submitting backward")
    learner_reuse_labels: bool = _runtime_switch(
        "reuse finalized Play response and next-leader targets across PPO epochs")
    learner_adam_graph: bool = _runtime_switch(
        "replay fused FP32 Adam on CUDA after the usual gradient and finiteness checks")
    learner_clip_graph: bool = _runtime_switch(
        "replay FP32 gradient clipping and encoder norm metrics on CUDA")
    rollout_paged_cache: bool = _opt(
        False, "one shared page pool for the public KV cache (snapshots share it, the "
               "learner has its own): fixed operations per encode call (bitwise on CPU; "
               "tier 2 on CUDA)", resume=True, collector=True)
    rollout_triton_paged_attention: bool = _opt(
        False, "read public encoder K/V directly from pages with Triton on NVIDIA CUDA "
               "(FP32)", resume=True, collector=True)
    rollout_compact_context: bool = _runtime_switch(
        "compose public context row indices on CUDA from page ids and lengths", collector=True)
    rollout_decoder_kv_cache: bool = _opt(
        False, "cache the learner decoder's K/V alongside public rollout pages (tier 2)",
        resume=True, collector=True)
    rollout_snapshot_decoder_kv_cache: bool = _opt(
        False, "cache the snapshot seats' decoder K/V (kv_proj + k_norm, all decoder "
               "layers) in their shared rollout pages too, appended once per new public "
               "token instead of reprojected every step; more pool memory (FP32; snapshot "
               "seats' reduction order differs)", resume=True, collector=True)
    rollout_compact_snapshot_kv: bool = _opt(
        False, "project only occupied snapshot streams in the merged decoder", resume=True, collector=True)
    rollout_page_span: bool = _opt(
        False, "with --rollout-paged-cache: pad cache attention and decision memory to "
               "64-token pages, not powers of two (FP32; not bitwise)", resume=True, collector=True)
    rollout_prefill_learner_cache: bool = _opt(
        False, "rebuild the learner's public KV cache for all current matches at the start "
               "of each collection, one pass per chunk and round wave (FP32; "
               "learner seats' reduction order differs)", resume=True, collector=True)
    profile_collection: bool = _opt(
        False, "synchronized phase timings of collection (diagnostic only)", resume=True)
    profile_learn: bool = _opt(
        False, "synchronized wall time per learn phase (learn_phase_seconds)", resume=True)
    profile_collection_warmup: int = _opt(
        0, "with --profile-collection: unprofiled updates of this process before profiling "
           "starts (resident snapshots and histories need ~25 updates to reach steady "
           "state after a resume)", resume=True)
    batch_snapshot_policies: bool = _opt(
        False, "all snapshot identities' rows of a vector step in one merged actor call "
               "(train/history_snapshot_batch.py; same distribution; FP32, snapshot seats' "
               "reduction order differs)", resume=True, collector=True)
    batch_snapshot_encoder: bool = _opt(
        False, "with --batch-snapshot-policies and --rollout-paged-cache: encode all "
               "snapshot identities' public streams in one pass per step over stacked "
               "encoder weights (FP32; snapshot seats' reduction order differs)", resume=True, collector=True)
    rollout_joint_learner: bool = _opt(
        False, "include learner rows in the merged snapshot inference call (FP32 order "
               "may change, learner always samples)", resume=True, collector=True)
    rollout_grouped_router: bool = _opt(
        False, "group merged router and belief grid projections by identity and skip heavy "
               "padding in the rank encoder and Triton paged cache (IEEE FP32 by default, "
               "TF32 on NVIDIA Ampere or newer with --tf32)", resume=True, collector=True)
    rollout_host_bytes: bool = _runtime_switch(
        "pack binary pending observations and actions as bytes once per vector step", collector=True)
    rollout_grouped_graph: bool = _runtime_switch(
        "CUDA graph for the grouped belief grid and candidate router during collection", collector=True)
    rollout_reserve_slots: bool = _runtime_switch(
        "reserve at least 24 model slots to avoid repeated table and graph rebuilds", collector=True)
    rollout_short_graph: bool = _runtime_switch(
        "specialize the merged CUDA graph for batches of up to 5120 candidates", collector=True)
    rollout_fused_readout: bool = _runtime_switch(
        "fuse the five-rank gather and sum in the merged candidate CUDA graph", collector=True)
    rollout_fused_residual: bool = _runtime_switch(
        "combine candidate residuals and per-policy gates with grouped CUDA graph projections", collector=True)
    rollout_live_norm: bool = _runtime_switch(
        "skip LayerNorm blocks beyond the actual candidate count in the grouped graph", collector=True)
    rollout_grouped_tiles: bool = _runtime_switch(
        "wider FP32 grouped board and candidate projection tiles", collector=True)
    rollout_router_columns: bool = _runtime_switch(
        "store grouped 384-wide router projections with contiguous output columns", collector=True)
    rollout_summary_graph: bool = _runtime_switch(
        "replay completed public rounds with the original identity grouping on CUDA", collector=True)
    rollout_summary_pages: bool = _runtime_switch(
        "read and store completed public rounds directly in the page cache (SM89+)", collector=True)
    rollout_decoder_graph: bool = _runtime_switch(
        "compact the private decoder and trunk into a grouped FP32 CUDA graph", collector=True)
    rollout_rank_graph: bool = _runtime_switch(
        "CUDA graphs for the Borel 2 merged private rank encoder during collection", collector=True)
    rollout_early_ranks: bool = _runtime_switch(
        "enqueue this decision's private ranks before preparing its public history pages", collector=True)
    rollout_append_graph: bool = _runtime_switch(
        "CUDA graph for appending merged public events to paged history", collector=True)
    rollout_trim_cuda_cache: bool | None = _opt(
        None, "torch.cuda.empty_cache() after collect and after learn (allocator timing "
              "only; without it reserved memory only ratchets upward); auto follows "
              "--batch-snapshot-policies", resume=True, runtime=True)
    rollout_adaptive_trim: bool = _runtime_switch(
        "skip allocator trims while more than 20%% of device memory is free")
    amp_bf16: bool = _runtime_switch("use BF16 inputs for large projections")
    fast_masked_attention: bool = _runtime_switch("use tiled masked attention on CUDA")
    fp8_ffn: bool = _runtime_switch("use scaled FP8 candidate FFN on SM89+")
    tf32: bool = _opt(
        False, "let CUDA FP32 matmuls (cuBLAS) and cuDNN use TF32 Tensor Cores (default: "
               "IEEE FP32, matmul precision 'highest'; train.history_transfers."
               "configure_float32_precision). Recorded in the checkpoint and manifest; "
               "Also selects TF32 for grouped rollout projections. Other Triton kernels keep their "
               "own precision. Refused if NVIDIA_TF32_OVERRIDE disagrees. "
               "Same weights, different rounding from the switch on", resume=True)
    # ---- learner ----
    lr: float = _opt(3e-4)
    critic_lr: float | None = _opt(None, "critic learning rate (default: --lr)")
    clip: float = _opt(0.2)
    entropy: float = _opt(0.01)
    value_coef: float = _opt(1.0)
    epochs: int = _opt(2)
    minibatch_matches: int = _opt(4, resume=True)
    balance_candidates: bool = _opt(
        False, "swap whole matches between full, shuffled minibatches above the candidate "
               "target. Changes step membership, preserving every sample and step count",
        resume=True)
    microbatch_adaptive: bool = _runtime_switch(
        "split oversized matches at decision boundaries and normalize auxiliary losses per minibatch")
    microbatch_candidates: int = _opt(
        0, "target maximum legal candidates per learner microbatch. Keep whole matches "
           "unless --microbatch-adaptive is set. 0 disables the target", resume=True)
    microbatch_matches: int = _opt(
        0, "split each minibatch into match microbatches of at most this size to bound "
           "learner memory while keeping the same global minibatch and optimizer step "
           "(0: disabled)", resume=True)
    gamma: float = _opt(1.0)
    gae_lambda: float = _opt(0.95, resume=True)
    grad_clip: float = _opt(10.0)
    # ---- lifecycle and population ----
    updates: int = _opt(1)
    checkpoint_updates: int = _opt(1, resume=True)
    checkpoint_copy: bool = _runtime_switch(
        "make the numbered save an independent copy of the same latest checkpoint")
    checkpoint_overlap: bool = _runtime_switch(
        "stage periodic state on CPU and overlap its two durable files with one update")
    torch_threads: int = _opt(0, "0 leaves torch's default", resume=True)
    snapshot_updates: int = _opt(
        2, "updates between frozen snapshots (0 disables them, for isolated throughput "
           "sweeps). Changes dynamics", resume=True)
    population_archive_every: int = _opt(
        0, "archive a snapshot every N updates (0: only the recent snapshots)", resume=True)
    population_archive_size: int = _opt(16, resume=True)
    population_archive_share: float = _opt(0.5, resume=True)
    population_archive_filter: str = _opt(
        "thin", "archive admission rule: thin (default), strength_behavior, or nearest_pair",
        resume=True, choices=_ARCHIVE_FILTERS)
    population_archive_min_tv: float = _opt(
        0.05, "minimum probe total-variation distance for near-duplicate admission",
        resume=True)
    population_archive_max_age_updates: int = _opt(
        0, "evict archive members older than this many updates (0: unbounded)", resume=True)
    population_behavior_probe_rows: int = _opt(
        DEFAULT_BEHAVIOR_PROBE_ROWS, "number of stratified decisions in the archive behavior probe", resume=True)
    population_behavior_probe_seed: int = _opt(
        DEFAULT_BEHAVIOR_PROBE_SEED, "deterministic seed for generating the archive behavior probe", resume=True)
    population_recent: int = _opt(4, resume=True)
    snapshot_probability: float = _opt(0.5, resume=True)
    snapshot_greedy: bool = _opt(
        False, "frozen snapshot seats (opponents and partners) play their highest-scored "
               "candidate, as in evaluation, instead of sampling; the learner's seats still "
               "sample. Changes the training games, not the model", resume=True, collector=True)
    ddp_global_minibatch: bool = _opt(
        False, "normalize advantages and weight the loss over the union of the ranks' "
               "minibatches, as one minibatch would be", resume=True, cli=False)
    ddp_fused_local_sum: bool = _runtime_switch(
        "sum two to four IPC ranks per GPU in one pass, in rank order "
        "(Triton for three or four)")
    ddp_overlap_router: bool = _runtime_switch(
        "start the ordered IPC reduction of complete candidate-router gradients "
        "during the rest of backward (one or two GPUs)")
    ddp_shared_adam: bool = _runtime_switch(
        "apply a single synchronized Adam update per GPU with multiple IPC ranks")
    ddp_shared_snapshots: bool = _runtime_switch(
        "share the full frozen snapshot stack between IPC ranks on each GPU")
    ddp_shared_router: bool = _runtime_switch(
        "share immutable grouped router matrices across IPC ranks on the same GPU")
    ddp_coordinated_trim: bool = _runtime_switch(
        "ask one IPC rank per GPU to return idle memory after learning before "
        "trimming every rank on the same GPU (requires --rollout-adaptive-trim)")
    # ---- decision path and towers (HistoryPolicyConfig) ----
    private_hidden: int = _opt(0, "private decision width (0: legacy decision path)",
                               policy=True)
    private_layers: int = _opt(2, "private MLP depth when --private-hidden is positive",
                               policy=True)
    trunk_hidden: int = _opt(0, "hidden width of the residual decision trunk", policy=True)
    negative_slope: float = _opt(
        0.0, "slope of hidden units on negative inputs (0: ReLU; e.g. 0.01 keeps a gradient "
             "on units that would otherwise switch off; train/history_activation.py). A "
             "resume may change it: same weights, different function", policy=True,
        resume=True)
    hidden_norm: bool = _opt(
        False, "LayerNorm before each activation of the action scorer and the critic tower "
               "(new parameters: only for a run from random initialization)", policy=True)
    candidate_afterstate: bool = _opt(
        False, "score every candidate with the hand it would leave behind (new parameters: "
               "only for a run from random initialization)", policy=True)
    candidate_context: bool = _opt(
        False, "give every candidate the element-wise maximum of its decision's candidate "
               "features (new parameters: random initialization only)", policy=True)
    candidate_router_rounds: int = _opt(
        0, "candidate-board interaction rounds; the router replaces the legacy scorer "
           "(0: legacy scorer)", policy="candidate_router_rounds")
    candidate_router_width: int = _opt(256, "candidate-board interaction width",
                                       policy="candidate_router_rounds")
    candidate_router_heads: int = _opt(8, "attention heads per candidate-board interaction",
                                       policy="candidate_router_rounds")
    candidate_router_slots: int = _opt(8, "global board slots per decision",
                                       policy="candidate_router_rounds")
    critic_seat_identity: bool = _opt(
        False, "tell the critic which other seats are frozen snapshots and how old they are "
               "(new parameters: random initialization only)", policy=True)
    action_width: int = _opt(128, policy=True)
    fusion_width: int = _opt(128, policy=True)
    critic_width: int = _opt(256, policy=True)
    critic_layers: int = _opt(3, policy=True)

    optimizer: str = _opt("adam", choices=("adam", "muon"), quiet=True, kw_only=True)
    muon_lr: float = _opt(0.0, quiet=True, kw_only=True)
    muon_momentum: float = _opt(0.95, quiet=True, kw_only=True)
    muon_ns_steps: int = _opt(5, quiet=True, kw_only=True)
    muon_weight_decay: float = _opt(0.0, quiet=True, kw_only=True)
    actor_epochs: int = _opt(0, resume=True, quiet=True, kw_only=True)
    critic_epochs: int = _opt(0, resume=True, quiet=True, kw_only=True)
    critic_replay_updates: int = _opt(0, quiet=True, kw_only=True)
    paired_branch_points: int = _opt(0, quiet=True, kw_only=True)

    def __post_init__(self) -> None:
        check_run(self)

    def collector_options(self) -> dict[str, Any]:
        """Static rollout choices. The trainer supplies live objects and callbacks."""
        return {f.name.removeprefix("rollout_"): getattr(self, f.name)
                for f in fields(self) if f.metadata["collector"]}

    def policy_config(self) -> HistoryPolicyConfig:
        """The stored architecture: the fields declared with ``policy``."""
        from train.history_policy_config import HistoryPolicyConfig
        kwargs = {}
        for f in fields(self):
            gate = f.metadata["policy"]
            if gate is True or (gate and getattr(self, gate)):
                kwargs[f.name] = getattr(self, f.name)
        return HistoryPolicyConfig(**kwargs)

    def action_config(self):
        import gd

        cfg = gd.ActionConfig.full()
        cfg.wild_usage = (gd.WildUsage.Minimal if self.wild_usage == "minimal"
                          else gd.WildUsage.All)
        return cfg

    @classmethod
    def from_payload(cls, config: dict[str, Any], **overrides: Any) -> "HistoryPPOConfig":
        check_retired_options(config)
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in config.items() if k in names}
        values.update(overrides)
        return cls(**values)


# Resume contract: the stored configuration wins except for these keys (fields
# declared with ``resume``): batch layout over processes and threads, checkpoint
# cadence, population schedule, diagnostics, speed paths whose numerics are
# bitwise or tier 2, the TF32 switch, added auxiliary heads, and changes to
# training dynamics including gae_lambda, snapshot_probability, negative_slope and
# wild_usage. Architecture choices are never resumable.
RESUME_OVERRIDES = frozenset(f.name for f in fields(HistoryPPOConfig) if f.metadata["resume"])
# Narrower than resume overrides. Each caller also checks its recipe and precision.
RUNTIME_FLAGS = frozenset(f.name for f in fields(HistoryPPOConfig) if f.metadata["runtime"])
_SCALARS = {"int": int, "float": float, "float | None": float, "str": str}


def _truth(raw: str, *, optional: bool) -> bool | None:
    """``true``/``1`` and ``false``/``0``; with ``optional`` also ``auto``/``none`` -> None."""
    value = raw.lower()
    if optional and value in ("auto", "none"):
        return None
    if value not in ("true", "false", "1", "0"):
        raise ValueError("expected auto, true or false" if optional else "expected true or false")
    return value in ("true", "1")


def optional_bool(raw: str) -> bool | None:
    """``auto``/``none`` -> None, ``true``/``1`` -> True, ``false``/``0`` -> False."""
    try:
        return _truth(raw, optional=True)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parse_resume_overrides(items: list[str] | None) -> dict[str, Any]:
    """``KEY=VALUE`` strings to typed HistoryPPOConfig values."""
    types = {f.name: f.type for f in fields(HistoryPPOConfig)}
    values: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in RESUME_OVERRIDES:
            raise ValueError(f"--resume-set takes KEY=VALUE with KEY in {sorted(RESUME_OVERRIDES)}")
        kind = types[key]
        if kind.startswith("bool"):
            try:
                values[key] = _truth(raw, optional=kind == "bool | None")
            except ValueError:
                raise ValueError(f"{key} needs true/false") from None
        else:
            values[key] = _SCALARS[kind](raw)
    return values


# ---- CLI ------------------------------------------------------------------------

DIRECT_RESUME_FLAGS = frozenset({"actor_epochs", "critic_epochs", "snapshot_probability", "gae_lambda"})


class _ResumeOverride(argparse.Action):
    """Keep CLI defaults for fresh runs and track explicit values on resume."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._direct_overrides = getattr(namespace, "_direct_overrides", {}) | {self.dest: values}


def resume_overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    values = parse_resume_overrides(args.resume_set)
    explicit = dict(getattr(args, "_direct_overrides", {}))
    for key in ("compile_learner", "fused_layer_norm"):
        if getattr(args, key, False):
            explicit[key] = True
    for key, value in explicit.items():
        if key in values:
            raise ValueError(f"specify {key} only once on resume")
        values[key] = value
    return values


def add_config_argument(parser: argparse.ArgumentParser, name: str) -> None:
    """Add the flag of ``HistoryPPOConfig`` field ``name`` as declared."""
    f = next(f for f in fields(HistoryPPOConfig) if f.name == name)
    kwargs: dict[str, Any] = dict(default=f.default, help=f.metadata["help"])
    if name in DIRECT_RESUME_FLAGS:
        kwargs["action"] = _ResumeOverride
    if f.type == "bool":
        assert f.default is False, name
        kwargs["action"] = "store_true"
    elif f.type == "bool | None":
        kwargs.update(type=optional_bool, metavar="auto|true|false")
    elif f.type != "str":
        kwargs["type"] = _SCALARS[f.type]
    if f.metadata["choices"]:
        kwargs["choices"] = f.metadata["choices"]
    parser.add_argument("--" + name.replace("_", "-"), **kwargs)


# Fresh-run contract: CLI defaults and options populate HistoryPPOConfig.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cold-start PPO for the history Transformer player "
                    "(STAGE_C T2, DESIGN v0.6 8).")
    parser.add_argument("--output", required=True)
    for f in fields(HistoryPPOConfig):
        if f.metadata["cli"]:
            add_config_argument(parser, f.name)
    parser.add_argument("--obs-mask-warmup-updates", type=int, choices=(0,), default=0,
                        help="retired observation-mask warmup; accepted at 0 only, so "
                             "existing launch scripts keep working (masked actors always mask)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--allow-source-change", action="store_true",
                        help="resume under different trainer source (same engine and token schema)")
    parser.add_argument("--allow-engine-change", action="store_true",
                        help="resume although an engine file differs (includes "
                             "--allow-source-change; same token schema). You vouch that "
                             "game dynamics are unchanged; recorded as engine_changed")
    parser.add_argument("--resume-set", action="append", default=[], metavar="KEY=VALUE",
                        help="with --resume: change one of the RESUME_OVERRIDES fields "
                             "(recorded)")
    return parser


def config_from_args(args: argparse.Namespace) -> HistoryPPOConfig:
    names = {f.name for f in fields(HistoryPPOConfig)}
    return HistoryPPOConfig(**{k: v for k, v in vars(args).items() if k in names})
