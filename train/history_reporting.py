"""Run metadata, pre-update diagnostics and per-update metrics for history self-play."""
from __future__ import annotations

from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import gd
import numpy as np
import torch

from infra.history_artifacts import sha256
from train.common.buffer import EXCHANGE_PHASES, MatchEventStore, SequenceRolloutBuffer
from train.common.segments import segment_entropy, segment_log_softmax
from train.history_aux import round_outcomes
from train.history_config import config_dict, reward_semantics
from train.actor.checkpoint import STAGE
from train.history_model import count_parameters
from train.history_policy_config import config_record
from train.population.probe import HOUSE_ACTION_SET
from train.history_response import LEAD_SCHEMA, RESPONSE_SCHEMA
from train.history_transfers import runtime_settings
from train.public_history import TOKEN_DIM, TOKEN_SCHEMA_VERSION

if TYPE_CHECKING:
    from train.history_model import HistoryActor
    from train.history_ppo import HistoryTrainer
    from train.rollout.metrics import CollectStats


CALIBRATION_BUCKETS = (("20-27", 20, 27), ("10-19", 10, 19), ("4-9", 4, 9), ("1-3", 1, 3))
EXCHANGE_BUCKETS = ("tribute_partner", "tribute_opponent",
                    "back_tribute_partner", "back_tribute_opponent")


def critic_calibration(buffer: SequenceRolloutBuffer, values: np.ndarray) -> dict[str, dict[str, Any]]:
    """Pre-update state value vs. realized team net levels on completed Play rows."""
    data = buffer.compact()
    rows = buffer.samples
    rows = rows[~np.isin(data["phase"][rows], EXCHANGE_PHASES)]
    start = int(gd.OBS_OWN_HAND)
    sizes = data["obs"][rows, start:int(gd.OBS_UNSEEN)].sum(axis=1)
    errors = (values[rows] - round_outcomes(buffer, rows)).astype(np.float64)
    result: dict[str, dict[str, Any]] = {}
    for label, low, high in CALIBRATION_BUCKETS:
        e = errors[(sizes >= low) & (sizes <= high)]
        result[label] = {
            "count": int(len(e)),
            "mse": float(np.square(e).mean()) if len(e) else None,
            "signed_error": float(e.mean()) if len(e) else None,
        }
    return result


@torch.no_grad()
def exchange_metrics(buffer: SequenceRolloutBuffer, store: MatchEventStore, actor: HistoryActor,
                     device: torch.device, chunk: int = 2048) -> dict[str, dict[str, Any]]:
    """Learned tribute monitoring over this update's trainable exchange rows
    with two or more candidates, before the update (the collecting policy).

    Four buckets by phase and by whether the card goes to the partner
    (``obs[OBS_ROLES + 5]``): ``count``; ``norm_entropy``, the mean of
    ``H / ln K``; ``rule_agree``, the fraction whose highest-scored candidate
    is the engine's fixed rule (``greedy_choice``); ``adv_mean``/``adv_std``
    of the raw GAE advantages. Logging only: the loss is unchanged.
    """
    from train.model import select_actions
    data = buffer.compact()
    rows = buffer.samples
    phase = data["phase"][rows]
    pick = rows[np.isin(phase, EXCHANGE_PHASES) & (data["cand_count"][rows] > 1)]
    greedy = np.zeros(len(pick), np.int64)
    norm_entropy = np.zeros(len(pick), np.float64)
    for begin in range(0, len(pick), chunk):
        part = pick[begin:begin + chunk]
        inputs, _ = buffer.decision_inputs(part, store, device)
        logits, candidate_rows = actor.score_candidates(inputs)
        log_probs = segment_log_softmax(logits, candidate_rows, inputs.decisions)
        entropy = segment_entropy(log_probs, candidate_rows, inputs.decisions)
        greedy[begin:begin + len(part)] = select_actions(logits, inputs.offsets).cpu().numpy()
        norm_entropy[begin:begin + len(part)] = (
            entropy.double().cpu().numpy() / np.log(data["cand_count"][part]))
    partner = data["obs"][pick, int(gd.OBS_ROLES) + 5] > 0
    tribute = data["phase"][pick] == int(gd.Phase.Tribute)
    rule = data["rule_choice"][pick] if "rule_choice" in data else None
    advantage = buffer.advantage[pick].astype(np.float64)
    out: dict[str, dict[str, Any]] = {}
    masks = (tribute & partner, tribute & ~partner, ~tribute & partner, ~tribute & ~partner)
    for name, mask in zip(EXCHANGE_BUCKETS, masks):
        n = int(mask.sum())
        out[name] = {
            "count": n,
            "norm_entropy": float(norm_entropy[mask].mean()) if n else None,
            "rule_agree": (float((greedy[mask] == rule[mask]).mean())
                           if n and rule is not None else None),
            "adv_mean": float(advantage[mask].mean()) if n else None,
            "adv_std": float(advantage[mask].std()) if n else None,
        }
    return out


def run_manifest(trainer: HistoryTrainer, *,
                 distributed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record effective runtime settings alongside the requested recipe."""
    cfg, actor, collector = trainer.config, trainer.actor, trainer.collector
    manifest = {
        "stage": STAGE, "lineage": trainer.lineage, "init": "random", "teacher": None,
        "config": config_dict(cfg), "model_config": config_record(actor.config),
        "engine_digest": trainer.run_identity["engine_digest"],
        "source": trainer.run_identity["source"],
        "source_changes": trainer.source_changes,
        "config_changes": trainer.config_changes,
        "engine_binary_sha256": sha256(Path(gd._gd_core.__file__)),
        "token_schema": {"version": TOKEN_SCHEMA_VERSION, "dim": int(TOKEN_DIM),
                         "forced_bit": False, "private_tribute_flags": False},
        "reward": {**reward_semantics(cfg.tribute_policy),
                   **({"advantages": "team GAE minus frozen future Q control, normalized per minibatch"}
                      if cfg.q_cv else {})},
        "tribute_policy": cfg.tribute_policy,
        "response_prediction": {
            "schema": RESPONSE_SCHEMA, "mode": cfg.response_mode,
            "coefficient": cfg.response_coef,
            "target_source": "executed actions and future public events in own-lineage self-play",
            "policy_input": "none",
            "target_seat_or_future_events_in_actor_input": False,
        },
        "auxiliary_heads": {
            "heads": list(actor.aux_head_names), "coefficient": cfg.aux_coef,
            "warmup_updates": cfg.aux_warmup_updates,
            "start_update": trainer.progress.get("aux_start_update"),
            "targets": "next public token at every stream position; hidden-hand counts "
                       "(critic storage); the acting team's round return; the seat "
                       "that leads the next trick after the executed candidate",
            "lead_schema": LEAD_SCHEMA,
            **({"critic_teaching": {
                "target": "detached normalized critic slots before flattening",
                "loss": "mean squared error", "coefficient": 0.10,
                "warmup_updates": cfg.teaching_warmup_updates,
            }} if cfg.critic_teaching else {}),
            "policy_input": "none: heads read the encoder/decision state only "
                            "(lead: the executed candidate's scorer input)",
            **({"borel2": {
                "rank_count": "per hidden seat, count of each rank, each joker and the "
                              "wild heart card (stored hidden counts; public masks)",
                "can_beat": "per labelled candidate and hidden seat: cannot / bomb only / "
                            "ordinary answer and one-play finish (engine legal moves)",
                "can_beat_candidates": cfg.can_beat_candidates,
                **({"branch": "candidate value from the scorer input; value minus the "
                              "highest-scored candidate's fits the net-level difference "
                              "of greedy branches to the round end (train/history_branch.py)",
                    "branch_points": cfg.branch_points,
                    "branch_candidates": cfg.branch_candidates,
                    "branch_confident_share": cfg.branch_confident_share,
                    "branch_coef": cfg.branch_coef,
                    "branch_warmup_updates": cfg.branch_warmup_updates}
                   if "branch" in actor.aux_head_names else {})}}
               if {"rank_count", "can_beat", "branch"} & set(actor.aux_head_names)
               else {}),
        },
        "candidates": "full canonical set in engine order; every candidate selectable",
        "wild_usage": cfg.wild_usage,
        "action_set": HOUSE_ACTION_SET,
        "seats": "match-pinned current/own-lineage snapshot seats; learner rows only",
        "population": {"snapshot_updates": cfg.snapshot_updates,
                       "recent": cfg.population_recent,
                       "snapshot_probability": cfg.snapshot_probability,
                       "snapshot_play": ("greedy" if cfg.snapshot_greedy
                                         else "sampled"),
                       "archive_every": cfg.population_archive_every,
                       "archive_size": cfg.population_archive_size,
                       "archive_share": cfg.population_archive_share,
                       "archive_filter": cfg.population_archive_filter,
                       "archive_min_tv": cfg.population_archive_min_tv,
                       "archive_max_age_updates": cfg.population_archive_max_age_updates,
                       "behavior_probe_rows": cfg.population_behavior_probe_rows,
                       "behavior_probe_seed": cfg.population_behavior_probe_seed,
                       "guaranteed_learner_seats": 1},
        "float32_precision": trainer.precision_record(),
        "inference": {**runtime_settings(trainer.device),
                      "causal_sdpa": actor.causal_sdpa,
                      "rollout_kv_cache": collector.kv_cache,
                      "rollout_batched_attention": actor.batched_private_attention,
                      "rollout_wide_projection": actor.wide_private_projection,
                      "learner_batched_attention": actor.batched_match_attention,
                      "learner_length_groups": cfg.learner_length_groups,
                      "learner_chosen_response": cfg.learner_chosen_response,
                      "factor_scorer_input": actor.factor_scorer_input,
                      "candidate_router_triton": actor.candidate_router_triton,
                      "rollout_paged_cache": collector.paged_cache,
                      "batch_snapshot_encoder": collector.batch_snapshot_encoder,
                      "rollout_joint_learner": collector.joint_learner,
                      "rollout_grouped_router": collector.grouped_router,
                      "rollout_page_span": collector.page_span,
                      "rollout_triton_paged_attention": collector.triton_paged_attention,
                      "rollout_decoder_kv_cache": collector.decoder_kv_cache,
                      "rollout_snapshot_decoder_kv_cache":
                          collector.snapshot_decoder_kv_cache,
                      "rollout_compact_snapshot_kv": collector.compact_snapshot_kv,
                      "rollout_prefill_learner_cache":
                          collector.prefill_learner_cache,
                      "batch_snapshot_policies": cfg.batch_snapshot_policies,
                      "rollout_trim_cuda_cache": cfg.rollout_trim_cuda_cache,
                      "cuda_cache_trim": "torch.cuda.empty_cache() after collect and after "
                                         "learn (None: with merged snapshot inference); "
                                         "allocator timing only",
                      "snapshot_batching": "merged head over stacked snapshot weights; "
                                           "per-identity public KV cache",
                      "reuse_cache_lengths": collector.reuse_cache_lengths,
                      "cache_boundary": "public-only; separate policy/env/match; learner invalidated before learn"},
        "resume": "restore optimizer/RNG/population; discard partial rounds and assignments; "
                  "restart environments and public histories; no persistent cache",
        "parameters": {"actor": count_parameters(actor),
                       "critic": count_parameters(trainer.critic)},
        "torch": torch.__version__, "device": str(trainer.device),
        "weight_transfer": "before each collection; included in collection timing",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if distributed is not None:
        manifest["distributed"] = distributed
    return manifest


def update_metrics(trainer: HistoryTrainer, collected: CollectStats, stats: dict[str, Any], *,
                   collect_seconds: float, learn_seconds: float, pruned: int,
                   collection_cache: dict, trim: bool, trims: dict[str, dict],
                   branch: dict[str, Any] | None, stage_used: float | None) -> dict[str, Any]:
    """Read counters after pruning and preserve the cache snapshot taken before learning."""
    collector, progress = trainer.collector, trainer.progress
    device = trainer.device
    cuda = device.type == "cuda"
    cache = collector.cache_metrics()
    memory = torch.cuda.memory_stats(device) if cuda else {}
    line = {
        "update": progress["updates"], "decisions": progress["decisions"],
        "rounds": progress["rounds"], "matches": progress["matches"],
        "step_decisions": collected.decisions, "step_learner_rows": collected.learner_rows,
        "step_rounds": collected.rounds, "step_matches": collected.matches,
        "round_gain": collected.gain / collected.rounds if collected.rounds else None,
        "decisions_per_sec": collected.decisions / max(collect_seconds, 1e-9),
        "collect_seconds": collect_seconds, "learn_seconds": learn_seconds,
        "learn_decisions_per_sec": stats["update_samples"] / max(learn_seconds, 1e-9),
        "learn_exposures_per_sec": (stats["update_samples"] * (trainer.config.actor_epochs
                                                               or trainer.config.epochs)
                                    / max(learn_seconds, 1e-9)),
        "learner_collect_decisions_per_sec": collected.learner_rows / max(collect_seconds, 1e-9),
        "mean_prefix": collected.mean_prefix, "max_prefix": collected.prefix_max,
        # The decoder reads previous summaries and the current round.
        "mean_effective_prefix": (collected.mean_effective_prefix
                                  if collector.round_summary else None),
        "max_effective_prefix": (collected.effective_prefix_max
                                 if collector.round_summary else None),
        "store_matches": len(trainer.store), "store_tokens": trainer.store.tokens,
        "pruned_matches": pruned, "carried_rows": len(trainer.buffer),
        "elapsed_seconds": progress["elapsed_seconds"],
        "population": trainer.population.metrics(),
        "policy_version_min": int(trainer.buffer.compact()["version"].min()) if len(trainer.buffer) else None,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else 0,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else 0,
        "cache_bytes": cache["bytes"],
        "cache": cache,
        "collection_cache": collection_cache,
        "cache_transfers": collector.transfer_metrics(),
        "collection_phase_seconds": collected.phase_seconds,
        "collection_profile_synchronized": collector.profile,
        "collection_group_phase_seconds": collected.group_phase_seconds,
        "collection_policy_call_rows": {group: {str(size): count for size, count
                                                in sorted(sizes.items())}
                                        for group, sizes in collected.policy_call_rows.items()},
        "collection_policy_batches": collected.policy_batches,
        "collection_steps": collected.steps,
        "rollout_batch_snapshot_policies": collector.batch_snapshot_policies,
        "rollout_trim_cuda_cache": trim,
        "cuda_trim": trims,
        "cuda_trim_seconds": sum(record["seconds"] for record in trims.values()),
        "snapshot_heads": collector.snapshot_head_metrics(),
        "cuda_allocated_bytes": torch.cuda.memory_allocated(device) if cuda else 0,
        "cuda_reserved_bytes": torch.cuda.memory_reserved(device) if cuda else 0,
        "cuda_inactive_split_peak_bytes": memory.get("inactive_split_bytes.all.peak", 0),
        "cuda_allocation_retries": memory.get("num_alloc_retries", 0),
        # Live reading: in-process code that flips the global flags shows here.
        "float32_precision": trainer.precision_record()["effective"],
    }
    line.update(stats)
    if branch is not None:
        line["branch"] = branch
    if stage_used is not None:
        line["entropy_stage"] = stage_used
    if trainer.config.solo_learner_share > 0:
        pop = trainer.population
        line["tables_assigned"] = pop.tables_assigned
        line["solo_learner_table_share"] = (pop.solo_tables / pop.tables_assigned
                                            if pop.tables_assigned else None)
    if trainer.critic.config.critic_seat_identity:
        # Rows whose match the collector no longer knew (read as all-learner); expected 0.
        line["critic_seat_lookup_misses"] = collector.seat_lookup_misses
    if collected.candidate_stats:
        line["collection_candidate_stats"] = collected.candidate_stats
    return line
