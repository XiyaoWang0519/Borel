"""Run configuration and CLI for cold-start history PPO.

Every run option is one ``HistoryPPOConfig`` field declared with ``_opt``: its
default, help text and choices, whether ``--resume-set`` may change it
(``resume``) and whether it reaches the stored architecture (``policy``).
``build_parser``, ``RESUME_OVERRIDES``, ``parse_resume_overrides`` and
``HistoryPPOConfig.policy_config`` are generated from those declarations. Field
``foo_bar`` is the flag ``--foo-bar``; a ``bool`` field is a switch that is off
by default.

Only the standard library is imported, so run preparation never loads torch or
the engine; the policy architecture is materialized on request. The
auxiliary-head, observation-mode and archive-filter names are copies of
``train.history_aux``, ``train.history_decoder`` and ``train.history_population``
(``tests/test_history_config.py`` checks that they agree).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields
import math
import numbers
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from train.history_policy_config import HistoryPolicyConfig


_AUX_HEADS = ("next", "belief", "outcome", "lead", "rank_count", "can_beat", "branch")
_PRIVATE_OBS_MODES = ("full", "card_counter", "card_counter_tribute")
_WILD_USAGES = ("all", "minimal")
# Who chooses Tribute/BackTribute cards: the engine's fixed rule (greedy_choice,
# tribute_bot) or the learner's own policy (learned-tribute plan, December 2026).
TRIBUTE_POLICIES = ("heuristic", "learned")


# Shared by the Borel 2 segment launcher and benchmark comparators. Each
# caller applies its own recipe and precision checks. The training CLI's
# broader RESUME_OVERRIDES is generated separately from the config fields.
RUNTIME_FLAGS = frozenset({"rollout_trim_cuda_cache", "rollout_adaptive_trim",
                           "learner_cuda_graphs", "checkpoint_copy", "checkpoint_overlap",
                           "ddp_fused_local_sum", "ddp_shared_adam", "ddp_shared_router",
                           "ddp_coordinated_trim", "ddp_overlap_router",
                           "rollout_host_bytes", "rollout_decoder_graph", "rollout_compact_context",
                           "learner_small_attention", "learner_candidate_gate", "learner_hidden_grad",
                           "learner_hidden_forward",
                           "rollout_router_columns", "rollout_summary_graph", "learner_reuse_labels",
                           "rollout_summary_pages", "rollout_early_ranks", "rollout_reserve_slots",
                           "learner_parallel_norm", "grid_review_four_warps", "candidate_tiled_feedback",
                           "candidate_split_report",
                           "rollout_grouped_graph", "rollout_rank_graph", "learner_review_partials",
                           "rollout_append_graph", "rollout_grouped_tiles", "rollout_short_graph",
                           "grid_review_shared", "rollout_fused_readout",
                           "rollout_fused_residual", "rollout_live_norm",
                           "learner_grid_init_partials", "learner_candidate_partials", "learner_prefetch",
                           "learner_adam_graph", "learner_clip_graph", "learner_head_grad", "learner_head_stats"})

_ARCHIVE_FILTERS = ("thin", "strength_behavior", "nearest_pair")
_RESPONSE_MODES = ("none", "auxiliary")
# Rollout options removed in December 2026 (non-paged Triton KV cache, private
# CUDA graphs, decision graphs). Checkpoints saved before then still carry
# them; from_payload drops them when off and refuses a stored config that had
# one switched on. The budgets and the Triton minimum batch only applied to
# the removed paths, so any stored value is dropped.
RETIRED_SWITCHES = ("rollout_private_graphs", "rollout_decision_graphs", "rollout_triton_cache")
RETIRED_SETTINGS = ("rollout_graph_budget_mb", "rollout_graph_policy_budget_mb",
                    "rollout_triton_min_batch")
# Abandoned experiment options removed on December 9, 2026 (reduced-history
# window, planted-habit diagnostic, private Q/K norms and split fusion, shared
# router rounds, exploration floor, learning-rate decay, initialization from a
# checkpoint, in-process snapshot A/B, split rollout device, observation-mask
# warmup). Stored configs carry them at these values, which from_payload drops;
# any other stored value is refused. ``rollout_device`` "cuda" was the learner's
# own device in the old main line.
RETIRED_OPTIONS = {
    "window": (0,),
    "habit_pack": ("",), "habit_axis": ("lead_single",), "habit_strength": (1.0,),
    "habit_view": ("full",), "habit_init": ("",),
    "private_qk_norm": ("none",), "private_fusion": ("sum",),
    "candidate_share_rounds": (False,), "candidate_loop_steps": ("",),
    "rollout_temperature": (1.0,), "rollout_epsilon": (0.0,), "behaviour_weight_cap": (1.0,),
    "lr_final": (0.0,), "lr_decay_start": (0,), "lr_decay_updates": (0,),
    "init_checkpoint": ("",), "batch_snapshot_policies_schedule": ("",),
    "rollout_device": (None, "cuda"), "obs_mask_warmup_updates": (0,),
    "normalize_advantages": (True,),
}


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

# ``tribute_policy="learned"``: exchange rows with a real choice are PPO rows.
_LEARNED_TRIBUTE = {
    "tribute": "learned: every seat's policy chooses Tribute/BackTribute cards; the "
               "learner's exchange rows with two or more candidates are PPO rows (same "
               "loss, same minibatch advantage normalization as Play rows); a single "
               "forced candidate is executed and not stored. Exchange events are public "
               "only after the phase settles (simultaneous double tribute/back-tribute)",
    "simultaneous_steps": "a double tribute or double back-tribute is one time step of "
                          "the team trajectory: both teammates' rows bootstrap from the "
                          "first row after the phase, with no gamma*lam between them",
    "auxiliary_targets": "response and lead labels and losses on Play rows only",
}


def reward_semantics(tribute_policy: str = "heuristic") -> dict[str, str]:
    """``REWARD_SEMANTICS`` of a run with this tribute policy (manifest record)."""
    if tribute_policy not in TRIBUTE_POLICIES:
        raise ValueError(f"tribute_policy must be one of {TRIBUTE_POLICIES}")
    if tribute_policy == "heuristic":
        return dict(REWARD_SEMANTICS)
    return {**REWARD_SEMANTICS, **_LEARNED_TRIBUTE}


def _validate_aux_heads(spec: str) -> None:
    """Reject unknown auxiliary heads. Order is canonicalized when the policy is built."""
    names = [part.strip() for part in str(spec).split(",") if part.strip()]
    unknown = set(names) - set(_AUX_HEADS)
    if unknown:
        raise ValueError(f"unknown auxiliary heads {sorted(unknown)}; choose from {_AUX_HEADS}")


def check_architecture(c: Any) -> None:
    """Architecture rules shared by ``HistoryPPOConfig`` (checked when a run is
    configured, without torch) and ``HistoryPolicyConfig`` (checked whenever a
    model is built or loaded). ``c`` has the fields of both."""
    if c.response_mode not in _RESPONSE_MODES:
        raise ValueError("response_mode must be none or auxiliary")
    if c.private_decoder_layers < 0:
        raise ValueError("private_decoder_layers must not be negative")
    if c.private_query_slots < 1:
        raise ValueError("private_query_slots must be positive")
    if c.private_obs_mode not in _PRIVATE_OBS_MODES:
        raise ValueError(f"private_obs_mode must be one of {_PRIVATE_OBS_MODES}")
    if c.private_query_slots > 1 and c.private_decoder_layers < 1:
        raise ValueError("private_query_slots > 1 requires private_decoder_layers >= 1")
    if c.candidate_router_rounds < 0:
        raise ValueError("candidate_router_rounds must not be negative")
    if min(c.candidate_router_width, c.candidate_router_heads, c.candidate_router_slots) < 1:
        raise ValueError("candidate_router_width, candidate_router_heads and "
                         "candidate_router_slots must be positive")
    if c.candidate_router_width % c.candidate_router_heads:
        raise ValueError("candidate_router_width must be divisible by candidate_router_heads")
    if c.candidate_router_rounds > 0 and c.candidate_context:
        raise ValueError("candidate_router replaces candidate_context; disable candidate_context")
    if c.round_summary_tokens < 0 or c.round_summary_tokens % 4:
        raise ValueError("round_summary_tokens must be 0 (off) or a positive multiple of 4")
    if c.round_summary_tokens > 0:
        if c.private_decoder_layers < 1:
            raise ValueError("round_summary_tokens > 0 requires private_decoder_layers >= 1")
        if c.round_summary_layers < 1:
            raise ValueError("round_summary_layers must be positive")
    if c.private_rank_layers < 0:
        raise ValueError("private_rank_layers must not be negative")
    if c.private_rank_layers > 0:
        if c.private_hidden < 1:
            raise ValueError("private_rank_layers > 0 requires private_hidden > 0")
        if c.private_rank_width < 1 or c.private_rank_heads < 1:
            raise ValueError("private_rank_width and private_rank_heads must be positive")
        if c.private_rank_width % c.private_rank_heads:
            raise ValueError("private_rank_width must be divisible by private_rank_heads")
    if c.candidate_rank_readout and (c.private_rank_layers < 1 or c.candidate_router_rounds < 1):
        raise ValueError("candidate_rank_readout requires private_rank_layers > 0 and "
                         "candidate_router_rounds > 0")
    if c.grid_layers < 0 or c.grid_width < 1:
        raise ValueError("grid_layers must be nonnegative and grid_width positive")
    if c.grid_layers:
        if not (c.candidate_rank_readout and c.round_summary_tokens and c.candidate_afterstate
                and c.candidate_router_rounds == 4 and c.candidate_router_slots == 8):
            raise ValueError("grid_layers requires candidate_rank_readout, round summaries, "
                             "candidate_afterstate and four router rounds with eight slots")
        reviews = c.grid_reviews.split(",") if c.grid_reviews else []
        if not set(reviews) <= {"1", "2", "3"} or len(set(reviews)) != len(reviews):
            raise ValueError("grid_reviews must list unique rounds from 1,2,3 or be empty")
    if c.critic_teaching and (not c.grid_layers or not c.critic_rank_layers or c.vrpo):
        raise ValueError("critic_teaching requires a grid and structured value critic without VRPO")
    if c.critic_rank_layers < 0:
        raise ValueError("critic_rank_layers must not be negative")
    if c.critic_rank_layers > 0:
        if c.critic_rank_width < 1 or c.critic_rank_heads < 1:
            raise ValueError("critic_rank_width and critic_rank_heads must be positive")
        if c.critic_rank_width % c.critic_rank_heads:
            raise ValueError("critic_rank_width must be divisible by critic_rank_heads")
    if c.vrpo and c.vrpo_q_width < 1:
        raise ValueError("vrpo_q_width must be positive")


def _opt(default: Any, help: str | None = None, *, resume: bool = False,
         policy: bool | str = False, choices: tuple | None = None, cli: bool = True,
         quiet: bool = False, kw_only: bool = False) -> Any:
    """Declare a ``HistoryPPOConfig`` option.

    ``resume``: ``--resume-set`` may change it on a resumed run.
    ``policy``: copied into ``policy_config()``; a field name instead of True
    copies it only while that field is nonzero.
    ``cli``: False when another parser adds the flag (``history_ddp``).
    ``quiet``: left out of the stored configuration (``config_dict``) while at
    its default, so a run that does not use it stores exactly the keys it stored
    before the option existed. Borel 2 options (December 2026) are quiet.
    """
    return field(default=default, kw_only=kw_only, metadata=dict(
        help=help, resume=resume, policy=policy, choices=choices, cli=cli, quiet=quiet))


def _runtime_switch(help: str) -> Any:
    """Keep opt-in execution switches out of the original positional signature."""
    return _opt(False, help, resume=True, quiet=True, kw_only=True)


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
                     "Fixed for a lineage", choices=TRIBUTE_POLICIES)
    causal_sdpa: bool = _opt(False)
    rollout_kv_cache: bool = _opt(
        False, "public-only KV cache, invalidated across learner updates")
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
    fused_adam: bool = _opt(
        False, "use fused FP32 Adam on CUDA for both networks (not bitwise)", resume=True)
    learner_cuda_graphs: bool = _opt(
        False, "replay the rank encoder, public stream and round summary during PPO on CUDA "
               "with bounded padding and eager fallback", resume=True)
    learner_small_attention: bool = _runtime_switch(
        "ordered FP32 rank and board attention products during learning (L40S/L4)")
    learner_candidate_gate: bool = _runtime_switch(
        "fuse FP32 candidate FFN residuals and their gates during learning (L40S/L4)")
    learner_hidden_grad: bool = _runtime_switch(
        "fuse the FP32 candidate FFN hidden gradient with LeakyReLU (L40S/L4)")
    learner_hidden_forward: bool = _runtime_switch(
        "fuse the FP32 candidate FFN first projection, bias and LeakyReLU (L40S)")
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
               "summation order differs)", resume=True)
    candidate_router_triton: bool = _opt(
        False, "fused FP32 Triton report/feedback attention for candidate_router on NVIDIA "
               "CUDA (no 4D candidate expansion; deterministic)", resume=True)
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
               "tier 2 on CUDA)", resume=True)
    rollout_triton_paged_attention: bool = _opt(
        False, "read public encoder K/V directly from pages with Triton on NVIDIA CUDA "
               "(FP32)", resume=True)
    rollout_compact_context: bool = _runtime_switch(
        "compose public context row indices on CUDA from page ids and lengths")
    rollout_decoder_kv_cache: bool = _opt(
        False, "cache the learner decoder's K/V alongside public rollout pages (tier 2)",
        resume=True)
    rollout_snapshot_decoder_kv_cache: bool = _opt(
        False, "cache the snapshot seats' decoder K/V (kv_proj + k_norm, all decoder "
               "layers) in their shared rollout pages too, appended once per new public "
               "token instead of reprojected every step; more pool memory (FP32; snapshot "
               "seats' reduction order differs)", resume=True)
    rollout_compact_snapshot_kv: bool = _opt(
        False, "project only occupied snapshot streams in the merged decoder", resume=True)
    rollout_page_span: bool = _opt(
        False, "with --rollout-paged-cache: pad cache attention and decision memory to "
               "64-token pages, not powers of two (FP32; not bitwise)", resume=True)
    rollout_prefill_learner_cache: bool = _opt(
        False, "rebuild the learner's public KV cache for all current matches at the start "
               "of each collection, one pass per chunk and round wave (FP32; "
               "learner seats' reduction order differs)", resume=True)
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
               "reduction order differs)", resume=True)
    batch_snapshot_encoder: bool = _opt(
        False, "with --batch-snapshot-policies and --rollout-paged-cache: encode all "
               "snapshot identities' public streams in one pass per step over stacked "
               "encoder weights (FP32; snapshot seats' reduction order differs)", resume=True)
    rollout_joint_learner: bool = _opt(
        False, "include learner rows in the merged snapshot inference call (FP32 order "
               "may change, learner always samples)", resume=True)
    rollout_grouped_router: bool = _opt(
        False, "group merged router and belief grid projections by identity and skip heavy "
               "padding in the rank encoder and Triton paged cache (IEEE FP32 by default, "
               "TF32 on NVIDIA Ampere or newer with --tf32)", resume=True)
    rollout_host_bytes: bool = _runtime_switch(
        "pack binary pending observations and actions as bytes once per vector step")
    rollout_grouped_graph: bool = _runtime_switch(
        "CUDA graph for the grouped belief grid and candidate router during collection")
    rollout_reserve_slots: bool = _runtime_switch(
        "reserve at least 24 model slots to avoid repeated table and graph rebuilds")
    rollout_short_graph: bool = _runtime_switch(
        "specialize the merged CUDA graph for batches of up to 5120 candidates")
    rollout_fused_readout: bool = _runtime_switch(
        "fuse the five-rank gather and sum in the merged candidate CUDA graph")
    rollout_fused_residual: bool = _runtime_switch(
        "combine candidate residuals and per-policy gates with grouped CUDA graph projections")
    rollout_live_norm: bool = _runtime_switch(
        "skip LayerNorm blocks beyond the actual candidate count in the grouped graph")
    rollout_grouped_tiles: bool = _runtime_switch(
        "wider IEEE FP32 grouped board and candidate projection tiles")
    rollout_router_columns: bool = _runtime_switch(
        "store grouped 384-wide router projections with contiguous output columns")
    rollout_summary_graph: bool = _runtime_switch(
        "replay completed public rounds with the original identity grouping on CUDA")
    rollout_summary_pages: bool = _runtime_switch(
        "read and store completed public rounds directly in the L40S page cache")
    rollout_decoder_graph: bool = _runtime_switch(
        "compact the private decoder and trunk into a grouped IEEE FP32 CUDA graph")
    rollout_rank_graph: bool = _runtime_switch(
        "CUDA graphs for the Borel 2 merged private rank encoder during collection")
    rollout_early_ranks: bool = _runtime_switch(
        "enqueue this decision's private ranks before preparing its public history pages")
    rollout_append_graph: bool = _runtime_switch(
        "CUDA graph for appending merged public events to paged history")
    rollout_trim_cuda_cache: bool | None = _opt(
        None, "torch.cuda.empty_cache() after collect and after learn (allocator timing "
              "only; without it reserved memory only ratchets upward); auto follows "
              "--batch-snapshot-policies", resume=True)
    rollout_adaptive_trim: bool = _runtime_switch(
        "skip allocator trims while more than 20%% of device memory is free")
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
    microbatch_candidates: int = _opt(
        0, "target maximum number of legal candidates per learner microbatch. Keep whole "
           "matches, even one above the target. 0 disables the target", resume=True)
    microbatch_matches: int = _opt(
        0, "split each minibatch into match microbatches of at most this size to bound "
           "learner memory while keeping the same global minibatch and optimizer step "
           "(0: disabled)", resume=True)
    gamma: float = _opt(1.0)
    gae_lambda: float = _opt(0.95)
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
        128, "number of stratified decisions in the archive behavior probe", resume=True)
    population_behavior_probe_seed: int = _opt(
        20261117, "deterministic seed for generating the archive behavior probe", resume=True)
    population_recent: int = _opt(4, resume=True)
    snapshot_probability: float = _opt(0.5, resume=True)
    snapshot_greedy: bool = _opt(
        False, "frozen snapshot seats (opponents and partners) play their highest-scored "
               "candidate, as in evaluation, instead of sampling; the learner's seats still "
               "sample. Changes the training games, not the model", resume=True)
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

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if (isinstance(value, numbers.Real) and not isinstance(value, (bool, int))
                    and not math.isfinite(value)):  # Real also covers NumPy scalars
                raise ValueError(f"{f.name} must be finite")
        check_architecture(self)
        if self.teaching_warmup_updates < 0:
            raise ValueError("teaching_warmup_updates must be nonnegative")
        if self.learner_adam_graph and (not self.fused_adam or self.tf32):
            raise ValueError("learner_adam_graph requires fused_adam and IEEE FP32")
        if self.learner_clip_graph and self.tf32:
            raise ValueError("learner_clip_graph requires IEEE FP32")
        if self.ddp_shared_adam and not self.learner_adam_graph:
            raise ValueError("ddp_shared_adam requires learner_adam_graph")
        if self.ddp_shared_router and (not self.rollout_grouped_router or not self.rollout_joint_learner
                                       or not self.rollout_router_columns or self.tf32
                                       or self.candidate_router_width != 384):
            raise ValueError("ddp_shared_router requires the joint grouped FP32 router with 384-wide columns")
        if self.ddp_shared_adam and self.learner_cuda_graphs:
            raise ValueError("ddp_shared_adam changes parameter addresses inside learner_cuda_graphs")
        if (self.learner_head_grad or self.learner_head_stats) and self.tf32:
            raise ValueError("learner_head_grad and learner_head_stats require IEEE FP32")
        if self.learner_small_attention and self.tf32:
            raise ValueError("learner_small_attention requires IEEE FP32")
        if self.ddp_overlap_router and (
                self.tf32 or self.candidate_router_width != 384 or self.candidate_router_rounds != 4
                or self.learner_cuda_graphs):
            raise ValueError("ddp_overlap_router needs the four-round 384-wide IEEE FP32 router "
                             "without learner_cuda_graphs")
        if self.learner_candidate_gate and (self.tf32 or not self.candidate_router_rounds
                                            or self.candidate_router_width != 384):
            raise ValueError("learner_candidate_gate requires the 384-wide IEEE FP32 candidate router")
        if (self.learner_hidden_grad or self.learner_hidden_forward) and (
                self.tf32 or not self.candidate_router_rounds or self.candidate_router_width != 384
                or self.negative_slope != .01):
            raise ValueError("learner_hidden_grad and learner_hidden_forward require the 384-wide "
                             "IEEE FP32 candidate router with negative_slope=0.01")
        if self.candidate_router_triton and not self.candidate_router_rounds:
            raise ValueError("candidate_router_triton requires candidate_router_rounds > 0")
        if self.learner_candidate_partials and not (
                self.candidate_router_triton and not self.tf32
                and (self.candidate_router_slots, self.candidate_router_heads,
                     self.candidate_router_width) == (8, 8, 384)):
            raise ValueError("learner_candidate_partials requires the IEEE FP32 "
                             "Triton router with 8 slots, 8 heads and width 384")
        if self.candidate_tiled_feedback and not (
                self.candidate_router_triton and self.rollout_grouped_router and not self.tf32
                and (self.candidate_router_slots, self.candidate_router_heads,
                     self.candidate_router_width) == (8, 8, 384)):
            raise ValueError("candidate_tiled_feedback requires the grouped IEEE FP32 "
                             "Triton router with 8 slots, 8 heads and width 384")
        if self.candidate_split_report and not (
                self.candidate_router_triton and self.rollout_grouped_router and not self.tf32
                and (self.candidate_router_slots, self.candidate_router_heads,
                     self.candidate_router_width) == (8, 8, 384)):
            raise ValueError("candidate_split_report requires the grouped IEEE FP32 "
                             "Triton router with 8 slots, 8 heads and width 384")
        if self.learner_grid_init_partials and not (
                self.candidate_router_triton and self.grid_layers and self.grid_width == 128):
            raise ValueError("learner_grid_init_partials requires width-128 grid Triton attention")
        if (self.grid_review_four_warps or self.grid_review_shared or self.learner_review_partials) and not (
                self.candidate_router_triton and self.grid_layers and self.grid_reviews
                and self.grid_width == 128):
            raise ValueError("grid_review_four_warps, grid_review_shared and learner_review_partials require "
                             "candidate_router_triton and width-128 grid reviews")
        if self.candidate_router_rounds > 0 and self.factor_scorer_input:
            raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
        if self.checkpoint_overlap and not self.checkpoint_copy:
            raise ValueError("checkpoint_overlap requires checkpoint_copy")
        if self.profile_collection_warmup < 0:
            raise ValueError('profile_collection_warmup must not be negative')
        if self.wild_usage not in _WILD_USAGES:
            raise ValueError(f"wild_usage must be one of {_WILD_USAGES}")
        if self.tribute_policy not in TRIBUTE_POLICIES:
            raise ValueError(f"tribute_policy must be one of {TRIBUTE_POLICIES}")
        if self.rollout_paged_cache and not self.rollout_kv_cache:
            raise ValueError('rollout_paged_cache requires rollout_kv_cache')
        if self.rollout_triton_paged_attention and not self.rollout_paged_cache:
            raise ValueError("Triton paged attention requires rollout_paged_cache")
        if self.rollout_compact_context and not (
                self.rollout_triton_paged_attention and self.round_summary_tokens == 4
                and self.max_rounds == 16):
            raise ValueError("rollout_compact_context requires Triton pages and 16 x 4 summaries")
        if ((self.rollout_decoder_kv_cache or self.rollout_snapshot_decoder_kv_cache)
                and not (self.rollout_paged_cache and self.private_decoder_layers)):
            raise ValueError("decoder K/V cache requires rollout_paged_cache and a private decoder")
        if self.rollout_compact_snapshot_kv and not (self.private_decoder_layers and
                                                     self.batch_snapshot_policies):
            raise ValueError("compact snapshot K/V requires merged snapshot policies and a private decoder")
        if self.rollout_page_span and not self.rollout_paged_cache:
            raise ValueError('rollout_page_span requires rollout_paged_cache')
        if self.rollout_prefill_learner_cache and not self.rollout_kv_cache:
            raise ValueError('rollout_prefill_learner_cache requires the match-keyed '
                             'rollout_kv_cache')
        if self.batch_snapshot_encoder and not (self.rollout_paged_cache
                                                and self.batch_snapshot_policies):
            raise ValueError('batch_snapshot_encoder requires rollout_paged_cache and merged '
                             'snapshot policies')
        if self.rollout_grouped_router and not (
                self.batch_snapshot_policies and self.candidate_router_triton):
            raise ValueError("rollout_grouped_router needs batch_snapshot_policies, "
                             "candidate_router_triton")
        if self.rollout_adaptive_trim and (self.rollout_trim_cuda_cache is False or (
                self.rollout_trim_cuda_cache is None and not self.batch_snapshot_policies)):
            raise ValueError("rollout_adaptive_trim requires CUDA allocator trims to be enabled")
        if self.ddp_coordinated_trim and not self.rollout_adaptive_trim:
            raise ValueError("ddp_coordinated_trim requires rollout_adaptive_trim")
        if self.rollout_grouped_tiles and not (
                self.rollout_grouped_router and not self.tf32 and self.candidate_router_width == 384
                and self.candidate_router_slots == 8):
            raise ValueError("rollout_grouped_tiles requires 384-wide grouped IEEE FP32 inference")
        if self.rollout_router_columns and not (
                self.rollout_grouped_router and not self.tf32 and self.candidate_router_width == 384
                and self.candidate_router_slots == 8 and self.candidate_router_heads == 8):
            raise ValueError("rollout_router_columns requires the grouped IEEE FP32 Borel 2 router")
        if self.rollout_summary_graph and not (
                self.rollout_grouped_router and self.batch_snapshot_encoder and not self.tf32
                and self.round_summary_tokens == 4 and self.round_summary_layers == 2
                and self.max_rounds == 16 and self.width == 128 and self.heads == 8
                and self.negative_slope == .01):
            raise ValueError("rollout_summary_graph needs grouped Borel 2 summaries in IEEE FP32")
        if self.rollout_summary_pages and not (
                self.rollout_summary_graph and self.rollout_snapshot_decoder_kv_cache
                and self.private_decoder_layers == 3 and self.grid_layers and self.grid_width == 128):
            raise ValueError("rollout_summary_pages needs the Borel 2 summary graph and decoder pages")
        if self.rollout_decoder_graph and not (
                self.rollout_grouped_router and self.batch_snapshot_encoder
                and self.rollout_snapshot_decoder_kv_cache and not self.tf32
                and self.private_decoder_layers == 3 and self.private_query_slots == 4
                and self.round_summary_tokens == 4 and self.max_rounds == 16
                and self.width == 128 and self.heads == 8 and self.negative_slope == .01
                and self.private_hidden == 1024 and self.trunk_hidden == 2048):
            raise ValueError("rollout_decoder_graph needs grouped Borel 2 decoder pages in IEEE FP32")
        if self.rollout_append_graph and not (
                self.rollout_grouped_router and self.batch_snapshot_encoder
                and self.rollout_triton_paged_attention and self.rollout_snapshot_decoder_kv_cache
                and self.grid_layers and not self.tf32):
            raise ValueError("rollout_append_graph requires grouped paged grid inference in IEEE FP32")
        if self.rollout_rank_graph and not (
                self.rollout_grouped_router and not self.tf32 and self.private_rank_layers == 4
                and self.private_rank_width == 192 and self.private_rank_heads == 8
                and self.private_hidden == 1024):
            raise ValueError("rollout_rank_graph needs grouped Borel 2 rank inference in IEEE FP32")
        if self.rollout_early_ranks and not (
                self.rollout_rank_graph and self.batch_snapshot_encoder and self.rollout_kv_cache
                and self.rollout_paged_cache and self.rollout_snapshot_decoder_kv_cache
                and self.private_decoder_layers and self.grid_layers):
            raise ValueError("rollout_early_ranks requires the rank graph and merged decoder and grid pages")
        if self.rollout_reserve_slots and not self.rollout_grouped_graph:
            raise ValueError("rollout_reserve_slots requires rollout_grouped_graph")
        if self.rollout_short_graph and not self.rollout_grouped_graph:
            raise ValueError("rollout_short_graph requires rollout_grouped_graph")
        if self.rollout_live_norm and not self.rollout_grouped_graph:
            raise ValueError("rollout_live_norm requires rollout_grouped_graph")
        if self.rollout_fused_residual and not (self.rollout_grouped_graph
                                                and self.candidate_router_width == 384
                                                and self.candidate_router_rounds == 4):
            raise ValueError("rollout_fused_residual requires a grouped graph with four 384-wide rounds")
        if self.rollout_fused_readout and not (
                self.rollout_grouped_graph and self.candidate_rank_readout
                and self.candidate_router_width == 384):
            raise ValueError("rollout_fused_readout requires a grouped graph and 384-wide rank readout")
        if self.rollout_grouped_graph and not (
                self.rollout_grouped_router and self.grid_layers and self.grid_width <= 128
                and self.private_decoder_layers and not self.tf32):
            raise ValueError("rollout_grouped_graph requires rollout_grouped_router, "
                             "a private decoder, grid width <= 128 and IEEE FP32")
        if self.rollout_joint_learner and not (self.batch_snapshot_encoder and
                self.rollout_decoder_kv_cache == self.rollout_snapshot_decoder_kv_cache):
            raise ValueError("rollout_joint_learner needs batch_snapshot_encoder "
                             "and matching decoder KV cache settings")
        if self.rollout_wide_projection and not self.rollout_batched_attention:
            raise ValueError('rollout_wide_projection requires rollout_batched_attention')
        if self.learner_cuda_graphs and not (
                self.private_rank_layers and self.round_summary_tokens and self.causal_sdpa):
            raise ValueError("learner_cuda_graphs needs a rank encoder, round summaries and causal_sdpa")
        if self.learner_length_groups < 0:
            raise ValueError("learner_length_groups must not be negative")
        if min(self.num_envs, self.steps_per_update, self.epochs, self.minibatch_matches,
               self.checkpoint_updates) <= 0:
            raise ValueError("environment, step, epoch, minibatch and checkpoint counts "
                             "must be positive")
        if self.balance_candidates and (
                self.microbatch_candidates <= 0 or 0 < self.microbatch_matches < self.minibatch_matches):
            raise ValueError("balance_candidates needs a positive candidate target and "
                             "room for a full minibatch of matches")
        if self.microbatch_candidates < 0:
            raise ValueError("microbatch_candidates must not be negative")
        if self.microbatch_matches < 0:
            raise ValueError("microbatch_matches must not be negative")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if self.lr <= 0 or self.clip <= 0 or self.entropy < 0:
            raise ValueError("lr and clip must be positive; entropy must not be negative")
        if (self.snapshot_updates < 0 or self.population_recent < 1
                or not 0 <= self.snapshot_probability <= 1
                or self.population_archive_every < 0 or self.population_archive_size < 1
                or not 0 <= self.population_archive_share <= 1):
            raise ValueError("invalid population schedule")
        if self.population_archive_filter not in _ARCHIVE_FILTERS:
            raise ValueError(f"population_archive_filter must be one of {_ARCHIVE_FILTERS}")
        if not 0 <= self.population_archive_min_tv <= 1:
            raise ValueError("population_archive_min_tv must be finite and in [0, 1]")
        if self.population_archive_max_age_updates < 0:
            raise ValueError("population_archive_max_age_updates must not be negative")
        if self.population_behavior_probe_rows < 1:
            raise ValueError("population_behavior_probe_rows must be positive")
        if self.response_coef < 0:
            raise ValueError("response_coef must be finite and nonnegative")
        if self.response_mode != "none" and self.response_coef == 0:
            raise ValueError("prediction arms require a positive response_coef")
        if self.learner_chosen_response and self.response_mode != "auxiliary":
            raise ValueError("learner_chosen_response needs the auxiliary response mode")
        _validate_aux_heads(self.aux_heads)
        if self.aux_coef < 0 or self.aux_warmup_updates < 0:
            raise ValueError("aux_coef must be finite and nonnegative; aux_warmup_updates >= 0")
        if self.aux_heads and self.aux_coef == 0:
            raise ValueError("auxiliary heads require a positive aux_coef")
        if self.can_beat_candidates < 1:
            raise ValueError("can_beat_candidates must be positive")
        if not (0.0 < self.entropy_floor <= 1.0):
            raise ValueError("entropy_floor must lie in (0, 1] (1 is off)")
        if not (0.0 <= self.entropy_clear_low < self.entropy_clear_high <= 1.0):
            raise ValueError("entropy_clear_low < entropy_clear_high, both in [0, 1], required")
        if not (0 <= self.entropy_tighten_start <= self.entropy_tighten_end):
            raise ValueError("0 <= entropy_tighten_start <= entropy_tighten_end required")
        if self.entropy_relax_period < 0 or not 0.0 <= self.entropy_relax_share <= 1.0:
            raise ValueError("entropy_relax_period >= 0 and entropy_relax_share in [0, 1] required")
        if self.entropy_relax_period and self.entropy_floor == 1.0:
            raise ValueError("entropy_relax_period relaxes a tightened entropy weight: it needs "
                             "entropy_floor < 1")
        if not 0.0 <= self.solo_learner_share <= 1.0:
            raise ValueError("solo_learner_share must lie in [0, 1]")
        if self.branch_points < 0 or self.branch_candidates < 2:
            raise ValueError("branch_points must not be negative; branch_candidates >= 2")
        if not 0.0 <= self.branch_confident_share <= 1.0:
            raise ValueError("branch_confident_share must lie in [0, 1]")
        if not math.isfinite(self.branch_coef) or self.branch_coef < 0 or self.branch_warmup_updates < 0:
            raise ValueError("branch_coef must be finite and nonnegative; branch_warmup_updates >= 0")
        if self.branch_points:
            if "branch" not in [part.strip() for part in str(self.aux_heads).split(",")]:
                raise ValueError("branch_points needs the branch head (--aux-heads ...,branch)")
            if self.tribute_policy != "heuristic":
                raise ValueError("branch learning does not support tribute_policy=learned yet")
            if self.rollout_joint_learner:
                raise ValueError("branch learning needs the learner's own actor call; "
                                 "rollout_joint_learner is not supported")
        if self.vrpo:
            if not self.snapshot_greedy:
                raise ValueError("vrpo requires --snapshot-greedy")
            if self.tribute_policy != "heuristic":
                raise ValueError("vrpo requires tribute_policy=heuristic")
            if self.rollout_joint_learner:
                raise ValueError("vrpo needs the learner's own actor call; "
                                 "rollout_joint_learner is not supported")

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
        on = [k for k in RETIRED_SWITCHES if config.get(k)]
        if on:
            raise ValueError(f"stored config enables removed rollout option(s) {on}; "
                             "resume it with an older source tree")
        retired = {k: config[k] for k, allowed in RETIRED_OPTIONS.items()
                   if k in config and config[k] not in allowed}
        if retired:
            raise ValueError(f"stored config sets removed option(s) {retired}; "
                             "resume it with an older source tree")
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in config.items() if k in names}
        values.update(overrides)
        return cls(**values)


# Resume contract: the stored configuration wins except for these keys (fields
# declared with ``resume``): batch layout over processes and threads, checkpoint
# cadence, population schedule, diagnostics, speed paths whose numerics are
# bitwise or tier 2, the TF32 switch, added auxiliary heads, and three that
# change the dynamics: snapshot_updates/snapshot_greedy, negative_slope and
# wild_usage. Architecture choices are never resumable.
RESUME_OVERRIDES = frozenset(f.name for f in fields(HistoryPPOConfig) if f.metadata["resume"])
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

def add_config_argument(parser: argparse.ArgumentParser, name: str) -> None:
    """Add the flag of ``HistoryPPOConfig`` field ``name`` as declared."""
    f = next(f for f in fields(HistoryPPOConfig) if f.name == name)
    kwargs: dict[str, Any] = dict(default=f.default, help=f.metadata["help"])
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
