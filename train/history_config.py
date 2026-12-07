"""Run configuration and CLI for cold-start history PPO.

Configuration validation and argument parsing use only the standard library.
The policy architecture is materialized lazily when a trainer requests it.
Auxiliary-head and habit names match ``train.history_aux`` and
``train.history_habit`` so this module does not import the training runtime.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import math
import numbers
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from train.history_model import HistoryPolicyConfig


# Same sets as train.history_aux.AUX_HEADS, train.history_habit,
# train.history_model.PRIVATE_QK_NORMS / PRIVATE_FUSIONS, and
# train.history_population.ARCHIVE_FILTERS / DEFAULT_BEHAVIOR_PROBE_*.
_AUX_HEADS = ("next", "belief", "outcome", "lead")
_STYLE_AXES = ("pass", "bomb", "lead_single")
_HABIT_VIEWS = ("full", "round", "oracle")
_PRIVATE_QK_NORMS = ("none", "query", "qk")
_PRIVATE_FUSIONS = ("sum", "split")
_PRIVATE_OBS_MODES = ("full", "private_only", "card_counter", "card_counter_tribute")
_WILD_USAGES = ("all", "minimal")
_ARCHIVE_FILTERS = ("thin", "strength_behavior", "nearest_pair")
_DEFAULT_BEHAVIOR_PROBE_ROWS = 128
_DEFAULT_BEHAVIOR_PROBE_SEED = 20261117


REWARD_SEMANTICS = {
    "reward": "RoundResult.seat_return[team], team = seat % 2, on the team's last stored "
              "row of the (env, team, round) trajectory; zero elsewhere",
    "terminal": "done at round end; no bootstrap across rounds (value past the last "
                "row is zero)",
    "values": "current HistoryCritic(obs, hidden_counts) at learn time",
    "trajectories": "completed rounds only; unfinished rounds carry over to the next update",
    "advantages": "GAE(gamma, gae_lambda), normalized per minibatch",
    "tribute": "engine greedy heuristic for Tribute/BackTribute rows; those rows are "
               "never PPO rows but their public exchange events are in the stream",
}


def _validate_aux_heads(spec: str) -> None:
    """Reject unknown auxiliary heads. Order is canonicalized when the policy is built."""
    names = [part.strip() for part in str(spec).split(",") if part.strip()]
    unknown = set(names) - set(_AUX_HEADS)
    if unknown:
        raise ValueError(f"unknown auxiliary heads {sorted(unknown)}; choose from {_AUX_HEADS}")


def parse_loop_steps(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse comma-separated K:weight pairs into a normalized depth distribution."""
    if not spec.strip():
        return ()
    steps = []
    seen = set()
    for item in spec.split(","):
        count, sep, raw_weight = item.partition(":")
        try:
            k = int(count)
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError("candidate_loop_steps takes K:weight pairs") from exc
        if not sep or k < 1 or k > 255 or not math.isfinite(weight) or weight <= 0:
            raise ValueError("candidate_loop_steps requires 1 <= K <= 255 and finite positive weights")
        if k in seen:
            raise ValueError("candidate_loop_steps must not repeat K")
        seen.add(k)
        steps.append((k, weight))
    # Scale first so even large finite weights cannot overflow their sum.
    scale = max(weight for _, weight in steps)
    total = math.fsum(weight / scale for _, weight in steps)
    return tuple((k, (weight / scale) / total) for k, weight in steps)


@dataclass
class HistoryPPOConfig:
    # architecture (HistoryPolicyConfig)
    width: int = 64
    layers: int = 2
    heads: int = 4
    window: int = 0
    max_rounds: int = 16
    response_mode: str = "none"
    response_coef: float = 0.1
    # Auxiliary heads on the shared encoder (train/history_aux.py): a subset of
    # "next", "belief", "outcome", "lead". Their summed loss enters the actor loss with
    # weight aux_coef, ramped linearly over aux_warmup_updates updates from the
    # update the heads were inserted (0: full weight at once). A resume may add
    # heads to a trained lineage (``--resume-set aux_heads=...``): the policy is
    # unchanged at insertion, only the new heads' weights are fresh.
    aux_heads: str = ""
    aux_coef: float = 0.1
    aux_warmup_updates: int = 0
    # Private cross-attention Q/K normalization (HistoryPolicyConfig.private_qk_norm):
    # a fresh-lineage A/B arm only; a resume cannot change it.
    private_qk_norm: str = "none"
    # Private-query/reader fusion (HistoryPolicyConfig.private_fusion): a
    # fresh-lineage/habit-init A/B arm only; a resume cannot change it.
    private_fusion: str = "sum"
    # Multi-layer relative-position private cross-decoder and public obs masking.
    private_decoder_layers: int = 0
    private_query_slots: int = 1
    # Route A (train/history_round_summary.py): the current round's full event stream
    # plus K summary vectors per earlier round (0: whole-match history). A positive
    # multiple of 4; a fresh-lineage architecture choice, never changed on resume.
    round_summary_tokens: int = 0
    round_summary_layers: int = 2
    # 15-rank structured private frontend (train/history_rank_encoder.py) and the
    # candidate rank readout: fresh-lineage architecture choices, never changed on
    # resume. 0 / False: the private MLP and the plain router input.
    private_rank_layers: int = 0
    private_rank_width: int = 192
    private_rank_heads: int = 8
    candidate_rank_readout: bool = False
    private_obs_mode: str = "full"
    obs_mask_warmup_updates: int = 0
    init_checkpoint: str = ""
    # rollout
    num_envs: int = 16
    num_threads: int = 1
    steps_per_update: int = 64
    seed: int = 0
    wild_usage: str = "all"              # canonical ActionConfig.wild_usage: all | minimal
    causal_sdpa: bool = False           # opt-in until same-device CUDA A/B acceptance
    rollout_kv_cache: bool = False      # public-only, invalidated across learner updates
    rollout_batched_attention: bool = False  # opt-in; target-device bitwise acceptance required
    rollout_wide_projection: bool = False  # with batched attention: one q/out GEMM; FP32, not bitwise
    rollout_private_graphs: bool = False  # bounded CUDA inference graphs; sampling stays eager
    # Bucketed CUDA graphs of the learner's whole decision forward (private
    # decoder included; train/history_decision_graphs.py). FP32, not bitwise.
    rollout_decision_graphs: bool = False
    learner_batched_attention: bool = False  # one padded attention call per minibatch; FP32, not bitwise
    # Learner encode in up to N length groups, each stream only as far as its rows
    # read (history_model.length_groups): same loss, far less padding; FP32, not bitwise.
    learner_length_groups: int = 0
    # Auxiliary response head on the executed candidates only (the only rows its
    # loss reads); the policy still scores every candidate. FP32, not bitwise.
    learner_chosen_response: bool = False
    # Split the scorer's first Linear(fused_width, fusion_width) into its
    # per-decision (state, optional candidate context) and per-candidate
    # (action) halves, avoiding repeated matmuls and [candidates, fused_width]
    # materialization. The auxiliary response head over every candidate gets
    # the same split. Same weights and FP32 math; summation order differs.
    factor_scorer_input: bool = False
    # Fused FP32 Triton report/feedback attention for candidate_router (CUDA only).
    candidate_router_triton: bool = False
    rollout_graph_budget_mb: int = 512
    rollout_graph_policy_budget_mb: int = 128  # per-policy cap inside the total budget
    rollout_triton_cache: bool = False  # lossless KV update/packing; requires Triton
    rollout_triton_min_batch: int = 1
    # Page pools for public KV, shared across snapshots and separate for the learner.
    rollout_paged_cache: bool = False
    rollout_triton_paged_attention: bool = False  # NVIDIA FP32 public encoder attention
    rollout_decoder_kv_cache: bool = False        # learner rollout decoder projections
    # The same for the frozen snapshot seats: their shared page pool also stores
    # each position's private-decoder K/V (kv_proj + k_norm, all decoder layers),
    # appended once per new public token instead of reprojected over the whole
    # history at every step. FP32, snapshot seats' reduction order only (tier 2);
    # seat assignment and sampling are unchanged. More pool memory (see TRAINING.md).
    rollout_snapshot_decoder_kv_cache: bool = False
    rollout_compact_snapshot_kv: bool = False     # project occupied snapshot streams
    # Paged cache: pad attention keys and the decision memory to the next 64-token
    # page instead of the next power of two. Tier 2 (FP32 reduction shapes change).
    rollout_page_span: bool = False
    # Rebuild the learner's public KV cache for every current match at the start
    # of each collection, all streams in one pass per prefill chunk, instead of
    # stream by stream as learner rows first read them. Tier 2 (learner seats'
    # FP32 reduction order: the same tokens are encoded in different batches).
    rollout_prefill_learner_cache: bool = False
    profile_collection: bool = False   # synchronized phase timings; diagnostic only
    profile_learn: bool = False        # the same for the PPO update's phases
    profile_collection_warmup: int = 0  # unprofiled updates of this process before profiling
    # All snapshot identities' play rows of a vector step in one merged actor call
    # (train/history_snapshot_batch.py): same distribution, FP32 reduction-order
    # noise on snapshot seats only; learner rows, sampling and generator unchanged.
    batch_snapshot_policies: bool = False
    # Diagnostic A/B inside one process: "N:on,M:off,..." blocks of this process's
    # updates; the last block's arm persists. Empty: batch_snapshot_policies throughout.
    batch_snapshot_policies_schedule: str = ""
    # With merged snapshot inference and the paged cache: those identities' public
    # streams are encoded in one pass per step over stacked encoder weights
    # (train/history_paged_cache.merged_encode); tier 2, snapshot seats only.
    batch_snapshot_encoder: bool = False
    # Release the CUDA caching allocator's free blocks (torch.cuda.empty_cache)
    # after collect and after learn. Allocator timing only; no numeric change.
    # None follows the update's merged-snapshot arm: with the arm on, no snapshot
    # private graphs are captured, so nothing else ever trims and each process's
    # reserved memory only ratchets upward.
    rollout_trim_cuda_cache: bool | None = None
    rollout_device: str | None = None  # None shares the learner device
    # FP32 matmul precision of the whole process (train.history_transfers.
    # configure_float32_precision): False is IEEE FP32 (cuBLAS/cuDNN TF32 off,
    # matmul precision "highest"); True lets CUDA matmuls use TF32 Tensor Cores.
    # Triton kernels keep their own input_precision. NVIDIA_TF32_OVERRIDE must
    # agree with it or the trainer refuses to start. Changes the numerics on CUDA.
    tf32: bool = False
    # learner
    lr: float = 3e-4
    critic_lr: float | None = None       # None: same as lr
    # Linear learning-rate decay: from update lr_decay_start (absolute, so restarts
    # land on the same schedule) over lr_decay_updates updates, both rates scale
    # to lr_final / lr and then stay there. lr_decay_updates 0: constant rates.
    lr_final: float = 0.0
    lr_decay_start: int = 0
    lr_decay_updates: int = 0
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 1.0
    epochs: int = 2
    minibatch_matches: int = 4
    # Split each minibatch into match microbatches of this size to bound learner
    # memory while keeping the same global minibatch and optimizer step (0: off).
    microbatch_matches: int = 0
    gamma: float = 1.0
    gae_lambda: float = 0.95
    grad_clip: float = 10.0
    normalize_advantages: bool = True
    # exploration floor, learner seats only: pi_b = (1 - eps) softmax(logits / T) + eps / n
    rollout_temperature: float = 1.0
    rollout_epsilon: float = 0.0
    behaviour_weight_cap: float = 1.0
    # lifecycle
    updates: int = 1
    checkpoint_updates: int = 1
    torch_threads: int = 0               # 0 leaves torch's default
    snapshot_updates: int = 2           # 0 disables for isolated throughput sweeps
    # historical opponent archive; 0 keeps only the recent snapshots
    population_archive_every: int = 0
    population_archive_size: int = 16
    population_archive_share: float = 0.5
    population_archive_filter: str = "thin"
    population_archive_min_tv: float = 0.05
    population_archive_max_age_updates: int = 0
    population_behavior_probe_rows: int = _DEFAULT_BEHAVIOR_PROBE_ROWS
    population_behavior_probe_seed: int = _DEFAULT_BEHAVIOR_PROBE_SEED
    population_recent: int = 4
    snapshot_probability: float = 0.5
    # Frozen snapshot seats (opponents and partners alike) play their
    # highest-scored candidate, as every seat does in evaluation, instead of
    # sampling from their policy. The learner's own seats still sample: their
    # rows are the training data. Changes the training games, not the model.
    snapshot_greedy: bool = False
    # data parallel (train/history_ddp.py): normalize advantages and weight the
    # loss over the union of the ranks' minibatches, as one minibatch would be
    ddp_global_minibatch: bool = False
    # Planted-habit diagnostic (train/history_habit.py; approved exceptions, never
    # the main lineage). habit_pack: frozen base checkpoint of the styled opponent
    # pack (empty: off). habit_init: checkpoint the learner continues from.
    habit_pack: str = ""
    habit_axis: str = "lead_single"
    habit_strength: float = 1.0
    habit_view: str = "full"            # full | round | oracle
    habit_init: str = ""
    # Decision-path dimensions and independent action / value towers.
    private_hidden: int = 0
    private_layers: int = 2
    trunk_hidden: int = 0
    # Slope of hidden units on negative inputs (0: ReLU). See train.history_activation.
    negative_slope: float = 0.0
    # LayerNorm before each activation of the action scorer and the critic tower.
    hidden_norm: bool = False
    # Candidate scoring inputs and the critic's seat input (train.history_candidates);
    # each adds parameters, so only for a run from random initialization.
    candidate_afterstate: bool = False
    candidate_context: bool = False
    # Candidate-board router replaces the legacy scorer when rounds > 0.
    candidate_router_rounds: int = 0
    candidate_router_width: int = 256
    candidate_router_heads: int = 8
    candidate_router_slots: int = 8
    candidate_share_rounds: bool = False
    # Learner-only depth sampling schedule for shared rounds; empty uses fixed depth.
    candidate_loop_steps: str = ""
    critic_seat_identity: bool = False
    action_width: int = 128
    fusion_width: int = 128
    critic_width: int = 256
    critic_layers: int = 3

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if (isinstance(value, numbers.Real) and not isinstance(value, (bool, int))
                    and not math.isfinite(value)):  # Real also covers NumPy scalars
                raise ValueError(f"{field.name} must be finite")
        if self.candidate_router_rounds < 0:
            raise ValueError("candidate_router_rounds must not be negative")
        if min(self.candidate_router_width, self.candidate_router_heads,
               self.candidate_router_slots) < 1:
            raise ValueError("candidate_router_width, candidate_router_heads and "
                             "candidate_router_slots must be positive")
        if self.candidate_router_width % self.candidate_router_heads:
            raise ValueError("candidate_router_width must be divisible by candidate_router_heads")
        if self.candidate_share_rounds and not self.candidate_router_rounds:
            raise ValueError("candidate_share_rounds requires candidate_router_rounds > 0")
        parse_loop_steps(self.candidate_loop_steps)
        if self.candidate_loop_steps and not (self.candidate_router_rounds > 0
                                              and self.candidate_share_rounds):
            raise ValueError("candidate_loop_steps requires candidate_router_rounds > 0 "
                             "and candidate_share_rounds")
        if self.candidate_router_triton and not self.candidate_router_rounds:
            raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
        if self.candidate_router_rounds > 0:
            if self.candidate_context:
                raise ValueError("candidate_router replaces candidate_context; disable candidate_context")
            if self.response_mode == "explicit":
                raise ValueError("candidate_router does not support explicit response_mode")
            if self.factor_scorer_input:
                raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
            if self.rollout_private_graphs:
                raise ValueError("rollout_private_graphs does not support candidate_router")
            if self.rollout_decision_graphs:
                raise ValueError("rollout_decision_graphs does not support candidate_router")
        if self.rollout_graph_budget_mb < 1 or self.rollout_graph_policy_budget_mb < 1:
            raise ValueError('rollout graph memory budget must be positive')
        if self.rollout_triton_min_batch < 1:
            raise ValueError('rollout Triton minimum batch must be positive')
        if self.profile_collection_warmup < 0:
            raise ValueError('profile_collection_warmup must not be negative')
        parse_arm_schedule(self.batch_snapshot_policies_schedule)
        if (self.batch_snapshot_policies or self.batch_snapshot_policies_schedule) and (
                self.window or self.response_mode == "explicit"):
            raise ValueError("batch_snapshot_policies requires full history and no explicit "
                             "response bridge")
        if (self.batch_snapshot_policies or self.batch_snapshot_policies_schedule) and (
                self.private_qk_norm != "none"):
            raise ValueError("batch_snapshot_policies does not implement private Q/K norms")
        if (self.batch_snapshot_policies or self.batch_snapshot_policies_schedule) and (
                self.private_fusion != "sum"):
            raise ValueError("batch_snapshot_policies does not implement the split "
                             "private fusion")
        if self.private_decoder_layers < 0:
            raise ValueError("private_decoder_layers must not be negative")
        if self.private_query_slots < 1:
            raise ValueError("private_query_slots must be positive")
        if self.private_obs_mode not in _PRIVATE_OBS_MODES:
            raise ValueError(f"private_obs_mode must be one of {_PRIVATE_OBS_MODES}")
        if self.wild_usage not in _WILD_USAGES:
            raise ValueError(f"wild_usage must be one of {_WILD_USAGES}")
        if self.private_query_slots > 1 and self.private_decoder_layers < 1:
            raise ValueError("private_query_slots > 1 requires private_decoder_layers >= 1")
        if self.private_decoder_layers > 0 and (
                self.window or self.private_qk_norm != "none" or self.private_fusion != "sum"):
            raise ValueError("private_decoder_layers requires window=0, private_qk_norm='none', "
                             "and private_fusion='sum'")
        if self.round_summary_tokens < 0 or self.round_summary_tokens % 4:
            raise ValueError("round_summary_tokens must be 0 or a positive multiple of 4")
        if self.round_summary_tokens > 0:
            if self.private_decoder_layers < 1:
                raise ValueError("round_summary_tokens > 0 requires private_decoder_layers >= 1")
            if self.round_summary_layers < 1:
                raise ValueError("round_summary_layers must be positive")
            for enabled, name in ((self.rollout_decision_graphs, "rollout_decision_graphs"),
                                  (self.rollout_triton_cache, "rollout_triton_cache"),
                                  (self.rollout_prefill_learner_cache,
                                   "rollout_prefill_learner_cache"),
                                  (self.habit_pack, "habit_pack")):
                if enabled:
                    raise ValueError(f"round_summary_tokens > 0 does not support {name}")
        if self.private_rank_layers < 0:
            raise ValueError("private_rank_layers must not be negative")
        if self.private_rank_layers > 0:
            if self.private_hidden < 1:
                raise ValueError("private_rank_layers > 0 requires private_hidden > 0")
            if min(self.private_rank_width, self.private_rank_heads) < 1 or (
                    self.private_rank_width % self.private_rank_heads):
                raise ValueError("private_rank_width and private_rank_heads must be positive, "
                                 "the width divisible by the heads")
            for enabled, name in ((self.rollout_private_graphs, "rollout_private_graphs"),
                                  (self.rollout_decision_graphs, "rollout_decision_graphs")):
                if enabled:
                    raise ValueError(f"private_rank_layers > 0 does not support {name}")
        if self.candidate_rank_readout and (self.private_rank_layers < 1
                                            or self.candidate_router_rounds < 1):
            raise ValueError("candidate_rank_readout requires private_rank_layers > 0 and "
                             "candidate_router_rounds > 0")
        if self.obs_mask_warmup_updates < 0:
            raise ValueError("obs_mask_warmup_updates must not be negative")
        if self.obs_mask_warmup_updates > 0 and self.private_obs_mode == "full":
            raise ValueError("obs_mask_warmup_updates > 0 requires private_obs_mode != 'full'")
        if self.rollout_private_graphs and (
                self.private_decoder_layers > 0 or self.private_obs_mode != "full"):
            raise ValueError("rollout_private_graphs does not support private_decoder_layers > 0 "
                             "or private_obs_mode != 'full'")
        if self.init_checkpoint and (self.habit_pack or self.habit_init):
            raise ValueError("init_checkpoint cannot be combined with habit_pack or habit_init")
        if (self.rollout_private_graphs or self.rollout_triton_cache
                or self.rollout_paged_cache) and not self.rollout_kv_cache:
            raise ValueError('KV cache layouts and CUDA rollout optimizations require rollout_kv_cache')
        if self.rollout_decision_graphs and (not self.rollout_paged_cache
                                             or self.rollout_private_graphs):
            raise ValueError("rollout_decision_graphs requires rollout_paged_cache and replaces "
                             "rollout_private_graphs")
        if self.rollout_triton_paged_attention and not self.rollout_paged_cache:
            raise ValueError("Triton paged attention requires rollout_paged_cache")
        if ((self.rollout_decoder_kv_cache or self.rollout_snapshot_decoder_kv_cache)
                and not (self.rollout_paged_cache and self.private_decoder_layers)):
            raise ValueError("decoder K/V cache requires rollout_paged_cache and a private decoder")
        if self.rollout_compact_snapshot_kv and not (self.private_decoder_layers and
                (self.batch_snapshot_policies or self.batch_snapshot_policies_schedule)):
            raise ValueError("compact snapshot K/V requires merged snapshot policies and a private decoder")
        if self.rollout_paged_cache and self.rollout_triton_cache:
            raise ValueError('rollout_paged_cache replaces rollout_triton_cache; choose one')
        if self.rollout_page_span and (not self.rollout_paged_cache
                                       or self.rollout_private_graphs):
            raise ValueError('rollout_page_span requires rollout_paged_cache and no private graphs')
        if self.rollout_prefill_learner_cache and (not self.rollout_kv_cache
                                                   or self.habit_view == "round"):
            raise ValueError('rollout_prefill_learner_cache requires the match-keyed '
                             'rollout_kv_cache')
        if self.batch_snapshot_encoder and not (
                self.rollout_paged_cache
                and (self.batch_snapshot_policies or self.batch_snapshot_policies_schedule)):
            raise ValueError('batch_snapshot_encoder requires rollout_paged_cache and merged '
                             'snapshot policies')
        if self.rollout_wide_projection and not self.rollout_batched_attention:
            raise ValueError('rollout_wide_projection requires rollout_batched_attention')
        if self.rollout_device not in (None, 'cpu', 'cuda'):
            raise ValueError('rollout_device must be cpu, cuda, or None')
        if self.learner_length_groups < 0 or (self.learner_length_groups and self.window):
            raise ValueError("learner_length_groups must not be negative and needs full history")
        if min(self.num_envs, self.steps_per_update, self.epochs, self.minibatch_matches,
               self.checkpoint_updates) <= 0:
            raise ValueError("environment, step, epoch, minibatch and checkpoint counts "
                             "must be positive")
        if self.microbatch_matches < 0:
            raise ValueError("microbatch_matches must not be negative")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if self.lr <= 0 or self.clip <= 0 or self.entropy < 0:
            raise ValueError("lr and clip must be positive; entropy must not be negative")
        if self.lr_decay_updates < 0 or self.lr_decay_start < 0 or (
                self.lr_decay_updates and not 0 < self.lr_final <= self.lr):
            raise ValueError("lr decay needs non-negative counts and 0 < lr_final <= lr")
        if (not 0 < self.rollout_temperature < math.inf or not 0 <= self.rollout_epsilon <= 1
                or not 0 < self.behaviour_weight_cap < math.inf):
            raise ValueError("rollout_temperature and behaviour_weight_cap must be positive "
                             "and finite; rollout_epsilon must be in [0, 1]")
        if (self.snapshot_updates < 0 or self.population_recent < 1
                or not 0 <= self.snapshot_probability <= 1
                or self.population_archive_every < 0 or self.population_archive_size < 1
                or not 0 <= self.population_archive_share <= 1):
            raise ValueError("invalid population schedule")
        if self.population_archive_filter not in _ARCHIVE_FILTERS:
            raise ValueError(f"population_archive_filter must be one of {_ARCHIVE_FILTERS}")
        if not math.isfinite(self.population_archive_min_tv) or not 0 <= self.population_archive_min_tv <= 1:
            raise ValueError("population_archive_min_tv must be finite and in [0, 1]")
        if self.population_archive_max_age_updates < 0:
            raise ValueError("population_archive_max_age_updates must not be negative")
        if self.population_behavior_probe_rows < 1:
            raise ValueError("population_behavior_probe_rows must be positive")
        if self.rollout_kv_cache and self.window:
            raise ValueError("rollout KV cache requires full history")
        if self.response_mode not in ("none", "auxiliary", "explicit"):
            raise ValueError("unknown response_mode")
        if not math.isfinite(self.response_coef) or self.response_coef < 0:
            raise ValueError("response_coef must be finite and nonnegative")
        if self.response_mode != "none" and self.response_coef == 0:
            raise ValueError("prediction arms require a positive response_coef")
        if self.learner_chosen_response and self.response_mode != "auxiliary":
            raise ValueError("learner_chosen_response needs the auxiliary response mode")
        if self.factor_scorer_input and self.response_mode == "explicit":
            raise ValueError("factor_scorer_input is not supported with explicit response_mode")
        _validate_aux_heads(self.aux_heads)
        if not math.isfinite(self.aux_coef) or self.aux_coef < 0 or self.aux_warmup_updates < 0:
            raise ValueError("aux_coef must be finite and nonnegative; aux_warmup_updates >= 0")
        if self.aux_heads and self.aux_coef == 0:
            raise ValueError("auxiliary heads require a positive aux_coef")
        if self.habit_pack:
            if self.habit_axis not in _STYLE_AXES or self.habit_view not in _HABIT_VIEWS:
                raise ValueError("unknown habit axis or view")
            if not (math.isfinite(self.habit_strength) and self.habit_strength >= 0):
                raise ValueError("habit_strength must be finite and nonnegative")
            if (self.snapshot_updates or self.batch_snapshot_policies
                    or self.batch_snapshot_policies_schedule or self.window):
                raise ValueError("the habit pack replaces snapshots: snapshot_updates 0, no "
                                 "merged snapshot inference, full history")
            if self.habit_view == "oracle" and self.rollout_private_graphs:
                raise ValueError("private graphs do not capture the oracle style input")
        elif self.habit_init or self.habit_view != "full":
            raise ValueError("habit_init and habit_view need habit_pack")

    # Stored architecture contract: only these fields reconstruct the actor/critic.
    def policy_config(self) -> HistoryPolicyConfig:
        from train.history_model import HistoryPolicyConfig
        kwargs = dict(width=self.width, layers=self.layers, heads=self.heads,
                      window=self.window, max_rounds=self.max_rounds,
                      response_mode=self.response_mode,
                      aux_heads=self.aux_heads,
                      private_qk_norm=self.private_qk_norm,
                      private_fusion=self.private_fusion,
                      private_decoder_layers=self.private_decoder_layers,
                      private_query_slots=self.private_query_slots,
                      round_summary_tokens=self.round_summary_tokens,
                      round_summary_layers=self.round_summary_layers,
                      private_obs_mode=self.private_obs_mode,
                      private_hidden=self.private_hidden,
                      private_layers=self.private_layers,
                      trunk_hidden=self.trunk_hidden,
                      negative_slope=self.negative_slope,
                      hidden_norm=self.hidden_norm,
                      candidate_afterstate=self.candidate_afterstate,
                      candidate_context=self.candidate_context,
                      critic_seat_identity=self.critic_seat_identity,
                      action_width=self.action_width,
                      fusion_width=self.fusion_width,
                      critic_width=self.critic_width,
                      critic_layers=self.critic_layers,
                      style_input=bool(self.habit_pack)
                      and self.habit_view == "oracle")
        if self.candidate_router_triton and not self.candidate_router_rounds:
            raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
        if self.candidate_router_rounds > 0:
            kwargs.update(candidate_router_rounds=self.candidate_router_rounds,
                          candidate_router_width=self.candidate_router_width,
                          candidate_router_heads=self.candidate_router_heads,
                          candidate_router_slots=self.candidate_router_slots,
                          candidate_share_rounds=self.candidate_share_rounds)
        if self.private_rank_layers > 0:
            kwargs.update(private_rank_layers=self.private_rank_layers,
                          private_rank_width=self.private_rank_width,
                          private_rank_heads=self.private_rank_heads,
                          candidate_rank_readout=self.candidate_rank_readout)
        return HistoryPolicyConfig(**kwargs)

    def action_config(self):
        import gd

        cfg = gd.ActionConfig.full()
        cfg.wild_usage = (gd.WildUsage.Minimal if self.wild_usage == "minimal"
                          else gd.WildUsage.All)
        return cfg

    @property
    def habit_round(self) -> bool:
        return bool(self.habit_pack) and self.habit_view == "round"

    @classmethod
    def from_payload(cls, config: dict[str, Any], **overrides: Any) -> "HistoryPPOConfig":
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in config.items() if k in names}
        values.update(overrides)
        return cls(**values)


def parse_arm_schedule(schedule: str) -> list[tuple[int, bool]]:
    """``"N:on,M:off"`` to ``[(N, True), (M, False)]``; empty gives ``[]``."""
    blocks = []
    for item in [part.strip() for part in schedule.split(",") if part.strip()]:
        count, sep, arm = item.partition(":")
        if not sep or arm not in ("on", "off") or not count.isdigit() or int(count) < 1:
            raise ValueError("batch_snapshot_policies_schedule takes N:on|off blocks, N >= 1")
        blocks.append((int(count), arm == "on"))
    return blocks


# Config fields a resume may change (``--resume-set``): the layout of the batch over
# processes and threads, checkpoint cadence and graph budgets (the per-update batch
# stays num_envs x world size), the diagnostic collection profile (timing only),
# merged snapshot inference and encoding (tier 2: frozen snapshot seats' float-order noise only),
# the allocator cache trim (allocator timing only), the public KV cache storage
# (Triton copies: same attention inputs; paged pool: bitwise on CPU, but SDPA reads
# strided K/V views, so tier 2 on CUDA for learner seats too until the CUDA gate says
# otherwise; private graphs replay the same kernels; page-padded spans and the
# batched learner cache prefill are tier 2; decoder K/V pages, learner's or the
# snapshot seats', are tier 2), the learn-phase profile (timing only),
# the learner's length-grouped
# encode and chosen-only auxiliary response head (tier 2: same loss, learner
# float-order noise), plus snapshot_updates,
# which changes dynamics.
# Resume contract: stored configuration wins except for these explicit overrides.
RESUME_OVERRIDES = frozenset({"num_envs", "num_threads", "minibatch_matches", "microbatch_matches",
                              "torch_threads",
                              "checkpoint_updates", "ddp_global_minibatch",
                              "rollout_graph_budget_mb", "rollout_graph_policy_budget_mb",
                              "rollout_triton_min_batch", "snapshot_updates",
                              "population_recent", "snapshot_probability",
                              "snapshot_greedy",
                              "population_archive_every", "population_archive_size",
                              "population_archive_share", "population_archive_filter",
                              "population_archive_min_tv", "population_archive_max_age_updates",
                              "population_behavior_probe_rows", "population_behavior_probe_seed",
                              "profile_collection", "profile_collection_warmup",
                              "batch_snapshot_policies", "batch_snapshot_policies_schedule",
                              "rollout_trim_cuda_cache", "rollout_paged_cache",
                              "rollout_triton_cache", "batch_snapshot_encoder",
                              "rollout_triton_paged_attention", "rollout_decoder_kv_cache",
                              "rollout_snapshot_decoder_kv_cache",
                              "rollout_compact_snapshot_kv",
                              "learner_length_groups", "learner_chosen_response",
                              "factor_scorer_input", "candidate_router_triton",
                              "rollout_page_span", "rollout_prefill_learner_cache",
                              "profile_learn",
                              "aux_heads", "aux_coef", "aux_warmup_updates",
                              "obs_mask_warmup_updates",
                              "rollout_private_graphs", "rollout_decision_graphs",
                              "lr_final", "lr_decay_start", "lr_decay_updates",
                              # FP32 matmul precision on CUDA (IEEE or TF32): same weights,
                              # different rounding in every matmul from the switch on.
                              "tf32",
                              # Changes the function and the dynamics (no parameter is added):
                              # every hidden unit switches from ReLU to the given leaky slope,
                              # or canonical move generation switches wild-card enumeration.
                              "negative_slope", "wild_usage", "candidate_loop_steps"})


def parse_resume_overrides(items: list[str] | None) -> dict[str, Any]:
    """``KEY=VALUE`` strings to typed HistoryPPOConfig values."""
    types = {f.name: f.type for f in fields(HistoryPPOConfig)}
    values: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in RESUME_OVERRIDES:
            raise ValueError(f"--resume-set takes KEY=VALUE with KEY in {sorted(RESUME_OVERRIDES)}")
        if "None" in str(types[key]) and "bool" in str(types[key]) and raw.lower() in (
                "auto", "none"):
            values[key] = None
        elif "bool" in str(types[key]):
            if raw.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{key} needs true/false")
            values[key] = raw.lower() in ("true", "1")
        elif str(types[key]) == "str":
            values[key] = raw
        elif "float" in str(types[key]):
            values[key] = float(raw)
        else:
            values[key] = int(raw)
    return values


# ---- CLI ------------------------------------------------------------------------

# Fresh-run contract: CLI defaults and options populate HistoryPPOConfig.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cold-start PPO for the history Transformer player "
                    "(STAGE_C T2, DESIGN v0.6 8).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--steps-per-update", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wild-usage", choices=_WILD_USAGES, default="all",
                        help="canonical wild-card enumeration: 'all' (default) allows "
                             "substituting a wild card for an owned natural card; "
                             "'minimal' restricts wild cards to genuine shortfalls")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=16)
    parser.add_argument("--response-mode", choices=("none", "auxiliary", "explicit"), default="none")
    parser.add_argument("--response-coef", type=float, default=0.1)
    parser.add_argument("--aux-heads", default="",
                        help="auxiliary heads on the shared encoder, a comma-separated subset "
                             f"of {','.join(_AUX_HEADS)} (train/history_aux.py)")
    parser.add_argument("--aux-coef", type=float, default=0.1,
                        help="weight of the summed auxiliary losses in the actor loss")
    parser.add_argument("--aux-warmup-updates", type=int, default=0,
                        help="ramp the auxiliary weight linearly over this many updates "
                             "from the heads' insertion (0: full weight at once)")
    parser.add_argument("--private-qk-norm", choices=_PRIVATE_QK_NORMS, default="none",
                        help="private cross-attention normalization: LayerNorm the q_proj "
                             "input (query) or q and k per head (qk); fresh lineages only")
    parser.add_argument("--private-fusion", choices=_PRIVATE_FUSIONS, default="sum",
                        help="private-query/reader fusion: 'sum' LayerNorms their sum; "
                             "'split' LayerNorms the q_proj input and fuses the reader "
                             "under its own norm; fresh lineages/habit init only")
    parser.add_argument("--private-decoder-layers", type=int, default=0,
                        help="layers in the relative-position private cross-decoder (0: legacy)")
    parser.add_argument("--private-query-slots", type=int, default=1,
                        help="query slots per decision in PrivateCrossDecoder (1: single slot)")
    parser.add_argument("--round-summary-tokens", type=int, default=0,
                        help="route A: summary vectors per finished round (a positive multiple "
                             "of 4, 4 recommended); the current round stays a raw event stream "
                             "(0: whole-match history); needs --private-decoder-layers >= 1; "
                             "fresh lineages only")
    parser.add_argument("--round-summary-layers", type=int, default=2,
                        help="layers of the round summarizer when --round-summary-tokens is positive")
    parser.add_argument("--private-hidden", type=int, default=0,
                        help="private decision width (0: legacy decision path)")
    parser.add_argument("--private-layers", type=int, default=2,
                        help="private MLP depth when --private-hidden is positive")
    parser.add_argument("--trunk-hidden", type=int, default=0,
                        help="hidden width of the residual decision trunk")
    parser.add_argument("--negative-slope", type=float, default=0.0,
                        help="slope of hidden units on negative inputs (0: ReLU; e.g. 0.01 "
                             "keeps a gradient on units that would otherwise switch off)")
    parser.add_argument("--hidden-norm", action="store_true",
                        help="LayerNorm before each activation of the action scorer and the "
                             "critic tower (new parameters: only for a run from random "
                             "initialization)")
    parser.add_argument("--candidate-afterstate", action="store_true",
                        help="score every candidate with the hand it would leave behind "
                             "(new parameters: only for a run from random initialization)")
    parser.add_argument("--candidate-context", action="store_true",
                        help="give every candidate the element-wise maximum of its decision's "
                             "candidate features (new parameters: random initialization only)")
    parser.add_argument("--candidate-router-rounds", type=int, default=0,
                        help="candidate-board interaction rounds (0: legacy scorer)")
    parser.add_argument("--candidate-router-width", type=int, default=256,
                        help="candidate-board interaction width")
    parser.add_argument("--candidate-router-heads", type=int, default=8,
                        help="attention heads per candidate-board interaction")
    parser.add_argument("--candidate-router-slots", type=int, default=8,
                        help="global board slots per decision")
    parser.add_argument("--candidate-share-rounds", action="store_true",
                        help="share candidate-board interaction weights between rounds")
    parser.add_argument("--private-rank-layers", type=int, default=0,
                        help="15-rank structured private frontend: layers of 16 x 16 attention "
                             "over 15 rank drawers and one global drawer (0: private MLP); "
                             "needs --private-hidden > 0")
    parser.add_argument("--private-rank-width", type=int, default=192,
                        help="width of each rank-field drawer token")
    parser.add_argument("--private-rank-heads", type=int, default=8,
                        help="attention heads of the rank-field layers")
    parser.add_argument("--candidate-rank-readout", action="store_true",
                        help="add each candidate's rank tokens (weighted by its cards' ranks) to "
                             "its router input; needs --private-rank-layers and "
                             "--candidate-router-rounds")
    parser.add_argument("--candidate-loop-steps", default="",
                        help="learner depth sampling for shared rounds: comma-separated "
                             "K:weight pairs (empty: fixed depth)")
    parser.add_argument("--critic-seat-identity", action="store_true",
                        help="tell the critic which other seats are frozen snapshots and how "
                             "old they are (new parameters: random initialization only)")
    parser.add_argument("--action-width", type=int, default=128)
    parser.add_argument("--fusion-width", type=int, default=128)
    parser.add_argument("--critic-width", type=int, default=256)
    parser.add_argument("--critic-layers", type=int, default=3)
    parser.add_argument("--private-obs-mode", choices=_PRIVATE_OBS_MODES, default="full",
                        help="actor observation mode: 'full' (legacy), 'private_only', "
                             "'card_counter', or 'card_counter_tribute' (card_counter plus the "
                             "public tribute exchanges and known tribute holdings)")
    parser.add_argument("--obs-mask-warmup-updates", type=int, default=0,
                        help="linearly ramp actor obs_mask_prob to 1.0 over this many updates")
    parser.add_argument("--init-checkpoint", default="",
                        help="start a new lineage initialized from a compatible history_ppo checkpoint")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-matches", type=int, default=4)
    parser.add_argument("--microbatch-matches", type=int, default=0,
                        help="split each minibatch into match microbatches of at most this size "
                             "to bound learner memory while keeping the same global minibatch and "
                             "optimizer step (0: disabled)")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-epsilon", type=float, default=0.0)
    parser.add_argument("--behaviour-weight-cap", type=float, default=1.0)
    parser.add_argument("--checkpoint-updates", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--snapshot-updates", type=int, default=2)
    parser.add_argument("--population-recent", type=int, default=4)
    parser.add_argument("--snapshot-probability", type=float, default=0.5)
    parser.add_argument("--snapshot-greedy", action="store_true",
                        help="frozen snapshot seats play their highest-scored candidate "
                             "instead of sampling; the learner's seats still sample")
    parser.add_argument("--population-archive-every", type=int, default=0)
    parser.add_argument("--population-archive-size", type=int, default=16)
    parser.add_argument("--population-archive-share", type=float, default=0.5)
    parser.add_argument("--population-archive-filter", choices=_ARCHIVE_FILTERS, default="thin",
                        help="archive admission rule: thin (default), strength_behavior, or nearest_pair")
    parser.add_argument("--population-archive-min-tv", type=float, default=0.05,
                        help="minimum probe total-variation distance for near-duplicate admission")
    parser.add_argument("--population-archive-max-age-updates", type=int, default=0,
                        help="evict archive members older than this many updates (0: unbounded)")
    parser.add_argument("--population-behavior-probe-rows", type=int,
                        default=_DEFAULT_BEHAVIOR_PROBE_ROWS,
                        help="number of stratified decisions in the archive behavior probe")
    parser.add_argument("--population-behavior-probe-seed", type=int,
                        default=_DEFAULT_BEHAVIOR_PROBE_SEED,
                        help="deterministic seed for generating the archive behavior probe")
    parser.add_argument("--habit-pack", default="",
                        help="planted-habit diagnostic: frozen base checkpoint of the styled "
                             "opponent pack (replaces snapshots; never the main lineage)")
    parser.add_argument("--habit-axis", default="lead_single",
                        choices=["pass", "bomb", "lead_single"])
    parser.add_argument("--habit-strength", type=float, default=1.0)
    parser.add_argument("--habit-view", default="full", choices=["full", "round", "oracle"])
    parser.add_argument("--habit-init", default="",
                        help="planted-habit diagnostic: checkpoint the learner continues from")
    parser.add_argument("--causal-sdpa", action="store_true")
    parser.add_argument("--rollout-kv-cache", action="store_true")
    parser.add_argument("--rollout-batched-attention", action="store_true")
    parser.add_argument("--rollout-wide-projection", action="store_true",
                        help="with --rollout-batched-attention: one q/out projection over all "
                             "rows (FP32; reduction order differs, not bitwise)")
    parser.add_argument("--rollout-private-graphs", action="store_true")
    parser.add_argument("--rollout-decision-graphs", action="store_true",
                        help="with --rollout-paged-cache: CUDA graphs of the learner's decision "
                             "forward, padded to buckets (FP32; not bitwise)")
    parser.add_argument("--rollout-page-span", action="store_true",
                        help="with --rollout-paged-cache: pad cache attention and decision "
                             "memory to 64-token pages, not powers of two (FP32; not bitwise)")
    parser.add_argument("--learner-batched-attention", action="store_true",
                        help="learner: all matches of a minibatch in one padded attention "
                             "call (FP32; reduction order differs, not bitwise)")
    parser.add_argument("--learner-length-groups", type=int, default=0,
                        help="learner: encode each minibatch in up to N length groups, each "
                             "stream only as far as its rows read (FP32; not bitwise)")
    parser.add_argument("--learner-chosen-response", action="store_true",
                        help="learner, auxiliary response mode: run the response head on "
                             "executed candidates only, the rows its loss reads (FP32; not bitwise)")
    parser.add_argument("--factor-scorer-input", action="store_true",
                        help="split the candidate scorer's first linear layer (and that of the "
                             "all-candidate response head) into per-decision and per-candidate "
                             "halves so shared state/context columns are projected once per "
                             "decision (FP32; summation order differs)")
    parser.add_argument("--candidate-router-triton", action="store_true",
                        help="fused FP32 Triton report/feedback attention for candidate_router "
                             "on NVIDIA CUDA (no 4D candidate expansion; deterministic)")
    parser.add_argument("--rollout-graph-budget-mb", type=int, default=512)
    parser.add_argument("--rollout-graph-policy-budget-mb", type=int, default=128,
                        help="per-policy private-graph cap within the total budget")
    parser.add_argument("--rollout-triton-cache", action="store_true")
    parser.add_argument("--rollout-triton-min-batch", type=int, default=1)
    parser.add_argument("--rollout-triton-paged-attention", action="store_true",
                        help="read public encoder K/V directly from pages with Triton on NVIDIA CUDA")
    parser.add_argument("--rollout-decoder-kv-cache", action="store_true",
                        help="cache the learner decoder's K/V alongside public rollout pages")
    parser.add_argument("--rollout-snapshot-decoder-kv-cache", action="store_true",
                        help="cache the snapshot seats' decoder K/V in their shared rollout "
                             "pages too (FP32; snapshot seats' reduction order differs)")
    parser.add_argument("--rollout-compact-snapshot-kv", action="store_true",
                        help="project only occupied snapshot streams in the merged decoder")
    parser.add_argument("--rollout-paged-cache", action="store_true",
                        help="one shared page pool for the public KV cache: fixed operations "
                             "per encode call (bitwise on CPU; replaces --rollout-triton-cache)")
    parser.add_argument("--batch-snapshot-policies", action="store_true",
                        help="all snapshot identities' rows of a vector step in one merged "
                             "actor call (FP32; snapshot seats' reduction order differs)")
    parser.add_argument("--batch-snapshot-encoder", action="store_true",
                        help="with --batch-snapshot-policies and --rollout-paged-cache: encode "
                             "all snapshot identities' public streams in one pass per step "
                             "(FP32; snapshot seats' reduction order differs)")
    parser.add_argument("--batch-snapshot-policies-schedule", default="",
                        help="diagnostic A/B: N:on|off blocks of this process's updates")
    parser.add_argument("--rollout-trim-cuda-cache", type=optional_bool, default=None,
                        metavar="auto|true|false",
                        help="torch.cuda.empty_cache() after collect and after learn "
                             "(allocator timing only); auto follows the merged-snapshot arm")
    parser.add_argument("--rollout-prefill-learner-cache", action="store_true",
                        help="rebuild the learner's public KV cache for all current matches "
                             "at the start of each collection (FP32; learner seats' "
                             "reduction order differs)")
    parser.add_argument("--profile-collection", action="store_true")
    parser.add_argument("--profile-learn", action="store_true",
                        help="synchronized wall time per learn phase (learn_phase_seconds)")
    parser.add_argument("--profile-collection-warmup", type=int, default=0,
                        help="with --profile-collection: unprofiled updates of this process "
                             "before profiling starts (resident snapshots and histories "
                             "need ~25 updates to reach steady state after a resume)")
    parser.add_argument("--rollout-device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--tf32", action="store_true",
                        help="let CUDA FP32 matmuls (cuBLAS) and cuDNN use TF32 Tensor Cores "
                             "(default: IEEE FP32). Recorded in the checkpoint and manifest; "
                             "Triton kernels are unaffected; refused if NVIDIA_TF32_OVERRIDE "
                             "disagrees")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--allow-source-change", action="store_true",
                        help="resume under different trainer source (same engine and token schema)")
    parser.add_argument("--allow-engine-change", action="store_true",
                        help="resume although an engine file differs (includes "
                             "--allow-source-change; same token schema). You vouch that "
                             "game dynamics are unchanged; recorded as engine_changed")
    parser.add_argument("--resume-set", action="append", default=[], metavar="KEY=VALUE",
                        help="with --resume: change a batch-layout field (recorded); "
                             "see RESUME_OVERRIDES")
    return parser


def optional_bool(raw: str) -> bool | None:
    """``auto``/``none`` -> None, ``true``/``1`` -> True, ``false``/``0`` -> False."""
    value = raw.lower()
    if value in ("auto", "none"):
        return None
    if value not in ("true", "false", "1", "0"):
        raise argparse.ArgumentTypeError("expected auto, true or false")
    return value in ("true", "1")


def config_from_args(args: argparse.Namespace) -> HistoryPPOConfig:
    names = {f.name for f in fields(HistoryPPOConfig)}
    return HistoryPPOConfig(**{k: v for k, v in vars(args).items() if k in names})
