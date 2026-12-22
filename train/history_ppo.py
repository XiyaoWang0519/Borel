"""Cold-start PPO for the history Transformer player (STAGE_C T2, DESIGN v0.6 8).

Training boundary (DESIGN 1.1): ``fresh_player`` is the only initialization
path; ``--resume`` accepts a ``history_ppo`` checkpoint of this lineage and
nothing else. There is no teacher, no old MLP, no candidate pruning and no
KL toward anything; the only old-policy comparison is PPO's ratio against
the collecting actor's stored log-probabilities.

Reward and credit assignment replicate the Stage B MLP trainer (``train/ppo.py``,
removed November 29, 2026): the reward of an
``(env, team, round)`` trajectory is ``RoundResult.seat_return[team]`` (the
engine's per-round team level return, +3/+2/+1 by finish order with the
opposite sign for the other team, level-A handling included), written on the
team's last stored row of that round with ``done``; every other reward is
zero; GAE uses ``gamma`` 1.0 and ``gae_lambda`` 0.95 with a terminal boundary
at round end and no bootstrap into the next round; values come from the
current critic at ``learn`` time; advantages are normalized per minibatch;
only completed trajectories train and unfinished rounds carry over.

At every epoch and minibatch the actor's log-probabilities are recomputed
from the raw public tokens of the minibatch's matches (``StreamBatch`` of
whole matches, per-row ``prefix``), so gradients flow through the stream
encoder. Minibatches are groups of whole matches, never independent rows.

Usage::

    python -m train.history_ppo --output DIR --updates N --num-envs E \\
        --steps-per-update S --seed K [--width --layers --heads --lr \\
        --clip --entropy --epochs --minibatch-matches --resume CKPT]
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
from dataclasses import asdict
from functools import partial
from itertools import chain, pairwise
import json
import math
import os
import signal
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterator, NamedTuple
import uuid

import gd
import numpy as np
import torch
from torch.nn import functional as F
from infra.history_artifacts import engine_compatible, engine_digest, source_identity, sha256

from train.ckpt import copy_checkpoint, restore_rng, rng_state
from train.history_checkpoint_writer import periodic_checkpoints
from train.history_config import (REWARD_SEMANTICS, RESUME_OVERRIDES, HistoryPPOConfig,  # noqa: F401
                                  config_dict, reward_semantics,
                                  build_parser, config_from_args, optional_bool,  # noqa: F401 - compatibility export
                                  parse_resume_overrides)
from train.history_model import (extend_actor, with_negative_slope, STAGE, TOKEN_SCHEMA_VERSION,
                                 segment_log_softmax,
                                 checkpoint_payload, config_record, count_parameters,
                                 fresh_player, load_history_checkpoint, save_history_checkpoint)
from train.history_round_summary import RoundNextTargets
from train.history_rank_encoder import rank_features
from train.history_learner_graphs import LearnerGraphs
from train.history_rollout import (EXCHANGE_PHASES, CollectStats, HistoryCollector, MatchEventStore,
                                   SequenceRolloutBuffer, TrainingBatch, _PhaseTimer, ragged_index)
from train.history_population import (HOUSE_ACTION_SET, HistoryPopulation, behavior_fingerprint,
                                      build_behavior_probe, decision_inputs_on_device,
                                      population_config_from_state, probe_matches)
from train.history_response import (LEAD_SCHEMA, RESPONSE_SCHEMA, next_leader_labels,
                                    opponent_response_labels)
from train.history_aux import (belief_loss, can_beat_loss, can_beat_targets, lead_loss,
                               next_token_loss, outcome_loss, rank_count_loss, round_outcomes,
                               select_label_candidates)
from train.history_transfers import configure_float32_precision, runtime_settings, upload_arrays
from train.history_branch import BranchSampler, branch_batch, branch_loss, run_branches
from train import history_exploration as exploration
from train.public_history import TOKEN_DIM


class _PreparedInputs(NamedTuple):
    rows: np.ndarray
    batch: TrainingBatch
    play: np.ndarray | None


def _move_optimizer_steps_to_cpu(optimizer: torch.optim.Optimizer) -> None:
    """Keep Adam step scalars on CPU after a CUDA ``load_state_dict``.

    ``load_checkpoint(..., map_location=device)`` places saved step tensors on
    the learner's GPU; default multi-tensor Adam then calls ``step.item()``
    twice per parameter per minibatch, causing hundreds of CUDA stream
    synchronizations per step. Returning ``step`` to CPU matches a fresh
    optimizer bitwise without touching ``param_groups`` flags.
    """
    if any(group.get("capturable") or group.get("fused") for group in optimizer.param_groups):
        return
    for state in optimizer.state.values():
        step = state.get("step")
        if isinstance(step, torch.Tensor) and step.device.type != "cpu":
            state["step"] = step.cpu()


def _own_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Give CPU-resident optimizer state its own storage.

    ``Optimizer.load_state_dict`` keeps a saved tensor as is when it already has
    the parameter's device (Adam's CPU ``step`` scalars, every moment of a CPU
    learner). With a memory-mapped checkpoint those would stay views of the
    file and keep its mapping alive after the payload is dropped."""
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                state[key] = value.clone()


def _restore_adam(optimizer: torch.optim.Adam, saved: dict[str, Any]) -> None:
    """Resume the saved moments and counters with the requested Adam implementation."""
    # load_state_dict restores group options too. Select the current setting
    # before loading so that Adam places fused step counters with their parameters.
    groups = [dict(g, fused=optimizer.defaults["fused"]) for g in saved["param_groups"]]
    optimizer.load_state_dict(dict(saved, param_groups=groups))
    _move_optimizer_steps_to_cpu(optimizer)
    _own_optimizer_state(optimizer)


def load_extended_optimizers(trainer: "HistoryTrainer", payload: dict[str, Any], *,
                             keep_lr: bool) -> None:
    """Restore Adam for existing parameters and start added heads with no state.
    ``keep_lr`` keeps the configured learning rates instead of the saved ones."""
    for name, optimizer in (("actor", trainer.actor_optimizer),
                            ("critic", trainer.critic_optimizer)):
        saved = copy.deepcopy(payload["optimizer"][name])
        count = len(list(optimizer.param_groups[0]["params"]))
        known = saved["param_groups"][0]["params"]
        if len(saved["param_groups"]) != 1 or len(known) > count or (
                name == "critic" and len(known) != count):
            raise ValueError("saved optimizer state does not fit the extended actor")
        if name == "actor" and trainer.actor.config.grid_layers:
            # extend_actor preserves the order of existing parameters, but new
            # heads precede the grid and teaching head. Skip only the new names.
            kept = [i for i, (key, _) in enumerate(trainer.actor.named_parameters())
                    if key in payload["model"]]
            remap = dict(zip(known, kept, strict=True))
            saved["state"] = {remap[i]: state for i, state in saved["state"].items()}
        saved["param_groups"][0]["params"] = list(range(count))
        # Non-grid extensions still require new parameters to come last.
        params = optimizer.param_groups[0]["params"]
        for index, entry in saved.get("state", {}).items():
            for key in ("exp_avg", "exp_avg_sq"):
                if key in entry and tuple(entry[key].shape) != tuple(params[index].shape):
                    raise ValueError("saved optimizer state does not line up with the extended "
                                     f"{name} (parameter {index}): new parameters must come last")
        lr = optimizer.param_groups[0]["lr"]
        _restore_adam(optimizer, saved)
        if keep_lr:
            optimizer.param_groups[0]["lr"] = lr

def borel2_stat_keys(config: HistoryPPOConfig) -> tuple[str, ...]:
    """Statistics of the Borel 2 options that are on (none when all are off)."""
    heads = config.policy_config().aux_head_names
    keys: tuple[str, ...] = ()
    if config.critic_teaching:
        keys += ("teaching_loss", "teaching_coefficient")
    if "rank_count" in heads:
        keys += ("rank_count_loss", "rank_count_baseline", "rank_count_accuracy")
    if "can_beat" in heads:
        keys += ("can_beat_loss", "can_beat_class_loss", "can_beat_finish_loss",
                 "can_beat_accuracy", "can_beat_baseline", "can_beat_labels_per_row")
    if branch_learning(config):
        keys += ("branch_loss", "branch_zero_loss", "branch_pairs_per_row", "branch_coefficient")
    if exploration.weighting(config):
        keys += ("entropy_weighted", "entropy_weight_mean", "entropy_tightened_fraction")
    return keys


def branch_learning(config: HistoryPPOConfig) -> bool:
    """Branch labels are collected and their loss is on."""
    return config.branch_points > 0 and config.branch_coef > 0


def segment_entropy(log_probs: torch.Tensor, rows: torch.Tensor, count: int) -> torch.Tensor:
    """Entropy of each decision's full candidate distribution, ``[count]``."""
    terms = -(log_probs.exp() * log_probs)
    return torch.zeros(count, device=log_probs.device, dtype=log_probs.dtype).index_add_(
        0, rows, terms)

class HistoryTrainer:
    """Collect, learn, checkpoint. ``update()`` is one PPO iteration."""

    STAT_KEYS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                 "ratio_deviation", "actor_grad_norm", "encoder_grad_norm", "critic_grad_norm",
                 "response_loss", "response_accuracy", "response_event_fraction",
                 "aux_loss", "aux_coefficient", "next_loss", "next_type_accuracy",
                 "next_seat_accuracy", "next_cards_exact", "belief_loss", "belief_baseline",
                 "outcome_loss", "outcome_baseline",
                 "lead_loss", "lead_accuracy", "lead_baseline")
    # (mean, std) of the whole data-parallel minibatch's advantages, else None
    advantage_moments: tuple[float, float] | None = None
    # Profile mode (``profile_learn``): synchronized wall time per learn phase.
    learn_mark = staticmethod(lambda name: None)

    def __init__(self, config: HistoryPPOConfig, output: str | Path, device: str = "cpu",
                 resume: str | Path | None = None, allow_source_change: bool = False,
                 resume_overrides: dict[str, Any] | None = None,
                 allow_engine_change: bool = False) -> None:
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if resume is None and config.torch_threads:
            torch.set_num_threads(config.torch_threads)
        payload: dict[str, Any] | None = None
        extended = False
        if resume is not None:
            # CPU first: the payload (population snapshots, optimizer state) is read
            # onto the CPU, memory-mapped when possible; only the learner's actor,
            # critic and optimizer moments move to ``self.device`` below.
            actor, critic, payload = load_history_checkpoint(resume, "cpu")
            if payload.get("averaged_from"):
                raise ValueError("an averaged checkpoint (train.checkpoint_average) is for "
                                 "evaluation only and cannot be resumed")
            saved_config = HistoryPPOConfig.from_payload(payload["config"], updates=config.updates)
            overrides = dict(resume_overrides or {})
            unknown = set(overrides) - RESUME_OVERRIDES
            if unknown:
                raise ValueError(f"resume cannot change {sorted(unknown)}")
            config = HistoryPPOConfig.from_payload(payload["config"], updates=config.updates,
                                                   **overrides)
            if config.torch_threads:
                torch.set_num_threads(config.torch_threads)
            if actor.config.negative_slope != config.negative_slope:
                # Same weights, different hidden-unit slope (recorded in config_changes).
                actor, critic = with_negative_slope(actor, critic, config.negative_slope)
            if actor.config != config.policy_config():
                # Only auxiliary heads may be added on resume (extend_actor checks).
                actor = extend_actor(actor, config.policy_config())
                # The critic's architecture does not depend on the heads; it keeps
                # its weights and takes the shared config the checkpoint requires.
                critic.config = actor.config
                extended = True
        else:
            actor, critic = fresh_player(config.policy_config(), config.seed)
        saved_lineage = str(payload["lineage"]) if payload is not None else None
        self.lineage = self._resolve_lineage(config.seed, saved_lineage)
        self.config = config
        # Borel 2 diagnostics join the logged statistics only when switched on.
        self.STAT_KEYS = HistoryTrainer.STAT_KEYS + borel2_stat_keys(config)
        # Process-wide FP32 precision from the explicit (possibly resumed) flag,
        # before any model computation; fails closed on NVIDIA_TF32_OVERRIDE
        # conflicts. Recorded in the manifest, every checkpoint and the log.
        configure_float32_precision(config.tf32)
        self.float32_precision = self.precision_record()
        print(json.dumps({"float32_precision": self.float32_precision}), flush=True)
        self.run_identity = dict(engine_digest=engine_digest(), source=source_identity(),
                                 token_schema=TOKEN_SCHEMA_VERSION)
        # A lineage may continue under newer trainer source only on request, and
        # only with the same token schema; the change is recorded. A changed
        # engine needs its own, separate request (``allow_engine_change``, which
        # includes the source change): the caller vouches that game dynamics
        # are the same, for example after a comment edit.
        self.source_changes = list(payload.get("source_changes", [])) if payload else []
        if payload is not None and payload.get("run_identity") != self.run_identity:
            saved = payload.get("run_identity") or {}
            same_engine = engine_compatible(saved)
            if not ((allow_source_change or allow_engine_change)
                    and (same_engine or allow_engine_change)
                    and saved.get("token_schema") == self.run_identity["token_schema"]):
                raise ValueError("resume source/engine/token identity mismatch")
            self.source_changes.append(dict(
                at_update=int(payload["progress"]["updates"]),
                engine_changed=not same_engine,
                previous_engine_digest=saved.get("engine_digest"),
                engine_digest=self.run_identity["engine_digest"],
                previous_source_sha256=saved.get("source", {}).get("source_sha256"),
                previous_revision=saved.get("source", {}).get("revision"),
                source_sha256=self.run_identity["source"]["source_sha256"],
                revision=self.run_identity["source"]["revision"]))
        # Resume may change how the batch is laid out over processes (and, on
        # request, the snapshot cadence); every change is recorded in the lineage.
        self.config_changes = list(payload.get("config_changes", [])) if payload else []
        if payload is not None:
            changed = {k: [getattr(saved_config, k), getattr(config, k)]
                       for k in sorted(RESUME_OVERRIDES)
                       if getattr(saved_config, k) != getattr(config, k)}
            if changed:
                self.config_changes.append(dict(at_update=int(payload["progress"]["updates"]),
                                                changes=changed))
        # Dropout is zero, so train mode is the same policy as eval mode; staying
        # in train mode keeps the encoder on one kernel path for both the
        # sampling log-probabilities and the learner's recomputation.
        self.actor = actor.to(self.device).train()
        self.actor.causal_sdpa = config.causal_sdpa
        self.actor.batched_private_attention = config.rollout_batched_attention
        self.actor.wide_private_projection = config.rollout_wide_projection
        self.actor.batched_match_attention = config.learner_batched_attention
        self.actor.factor_scorer_input = config.factor_scorer_input
        if config.candidate_router_triton:
            from train.history_candidate_router import require_router_triton
            require_router_triton(
                self.device, self.actor.bos.dtype,
                self.actor.config.candidate_router_slots,
                self.actor.config.candidate_router_width // self.actor.config.candidate_router_heads,
            )
            self.actor.candidate_router_triton = True
            self.actor.candidate_router.tiled_feedback = config.candidate_tiled_feedback
            if config.candidate_split_report:
                from train.history_candidate_gate import require_gate_stack
                require_gate_stack(self.device, "candidate_split_report")
                self.actor.candidate_router.split_report = True
            self.actor.candidate_router.partials = config.learner_candidate_partials
            if self.actor.grid is not None:
                self.actor.grid.review_four_warps = config.grid_review_four_warps
                self.actor.grid.review_shared = config.grid_review_shared
                self.actor.grid.review_partials = config.learner_review_partials
                self.actor.grid.init_partials = config.learner_grid_init_partials
        if config.learner_small_attention:
            from train.history_small_attention import enable_small_attention
            enable_small_attention(self.device, self.actor, critic)
        if config.learner_candidate_gate:
            from train.history_candidate_gate import enable_candidate_gate
            enable_candidate_gate(self.device, self.actor.candidate_router)
        if config.learner_hidden_grad:
            from train.history_candidate_ffn import enable_hidden_grad
            enable_hidden_grad(self.device, self.actor.candidate_router)
        if config.learner_hidden_forward:
            from train.history_candidate_ffn import enable_hidden_forward
            enable_hidden_forward(self.device, self.actor.candidate_router)
        if config.rollout_fused_residual:
            from train.history_candidate_gate import require_gate_stack
            require_gate_stack(self.device, "rollout_fused_residual")
        if config.learner_parallel_norm or config.learner_head_grad or config.learner_head_stats:
            from train.history_parallel_norm import enable_parallel_norm
            enable_parallel_norm(self.device, self.actor, critic,
                                 affine=config.learner_parallel_norm, input_grad=config.learner_head_grad,
                                 stats=config.learner_head_stats)
        self.learner_graphs = self.make_learner_graphs()
        self.microbatches = 0
        self.critic = critic.to(self.device).train()
        critic_lr = config.critic_lr if config.critic_lr is not None else config.lr
        if config.fused_adam and self.device.type != "cuda":
            raise ValueError("fused_adam requires a CUDA training device")
        fused = True if config.fused_adam else None
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.lr, fused=fused)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, fused=fused)
        self.rng = np.random.default_rng(config.seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(config.seed)
        self.progress: dict[str, Any] = {"updates": 0, "decisions": 0, "rounds": 0,
                                         "matches": 0, "samples": 0, "learner_rows": 0,
                                         "elapsed_seconds": 0.0}
        self.population = HistoryPopulation(
            self.actor, self.lineage, config.seed + 17,
            config.population_recent,
            config.snapshot_probability,
            config.population_archive_every,
            config.population_archive_size,
            config.population_archive_share,
            archive_filter=config.population_archive_filter,
            archive_min_tv=config.population_archive_min_tv,
            archive_max_age_updates=config.population_archive_max_age_updates,
            snapshot_device=self.stacked_snapshot_device(),
        )
        self.population.solo_share = config.solo_learner_share
        self._probe_source_obj = None
        self._probe_device_inputs = None
        self.resume_count = int(payload.get("resume_count", 0)) + 1 if payload else 0
        if payload is not None:
            if extended:
                load_extended_optimizers(self, payload, keep_lr=False)
            else:
                _restore_adam(self.actor_optimizer, payload["optimizer"]["actor"])
                _restore_adam(self.critic_optimizer, payload["optimizer"]["critic"])
            self.progress.update(payload["progress"])
            if extended or (config.aux_heads and "aux_start_update" not in self.progress):
                self.progress["aux_start_update"] = int(self.progress["updates"])
            # Retired observation-mask warmup bookkeeping (masked actors always mask).
            self.progress.pop("obs_mask_start_update", None)
            self.progress.pop("obs_mask_initial_prob", None)
            rng = payload["rng"]
            if rng.get("sampler_device", "cpu") != self.device.type:
                raise ValueError("resume requires the same sampler device type")
            if "population" in payload:
                saved_pop = payload["population"]
                saved_schedule = population_config_from_state(saved_pop)
                probe_unchanged = (
                    saved_config.population_behavior_probe_rows
                    == config.population_behavior_probe_rows
                    and saved_config.population_behavior_probe_seed
                    == config.population_behavior_probe_seed
                    and saved_config.wild_usage == config.wild_usage
                )
                if saved_schedule == self.population.config() and probe_unchanged:
                    self.population.load_state_dict(saved_pop)
                    self.population.prune({})  # resumed environments discard old assignments
                else:
                    self.population.adopt_state_dict(
                        saved_pop,
                        current_update=int(self.progress["updates"]),
                        expected_probe_rows=config.population_behavior_probe_rows,
                        expected_probe_seed=config.population_behavior_probe_seed,
                        expected_wild_usage=config.wild_usage,
                    )
                    self.population.prune({})
                    self.population_event(dict(
                        event="population_schedule_change",
                        previous=saved_schedule,
                        new=self.population.config(),
                        retained_snapshots=len(self.population.models),
                        retained_archive=len(self.population.archive),
                        at_update=int(self.progress["updates"]),
                    ))
            elif config.snapshot_updates:
                raise ValueError("population-enabled resume requires saved population state")
            restore_rng(rng, self.rng)
            self.generator.set_state(rng["sampler"].cpu())
        elif config.aux_heads:
            self.progress["aux_start_update"] = 0
        if config.critic_teaching:
            # Older checkpoints used collection iterations for the ramp.
            self.progress.setdefault("teaching_updates",
                                     self.progress["updates"] if self.progress["samples"] else 0)
        if config.branch_points and "branch_start_update" not in self.progress:
            self.progress["branch_start_update"] = int(self.progress["updates"])
        resumed = payload is not None
        if resumed:
            # Everything the trainer keeps has been copied out of the payload (the
            # population onto ``snapshot_device``, the moments onto the learner's
            # device): drop it now, so a resume holds at most one CPU copy of the
            # snapshots and the checkpoint's (shared, file-backed) pages.
            payload = None
            gc.collect()
        self.session_first_update = int(self.progress["updates"])
        self.env = gd.VecEnv(num_envs=config.num_envs, num_threads=config.num_threads,
                             seed=config.seed + 1000 * self.progress["updates"],
                             actions=config.action_config(),
                             log_public_actions=True, log_env_limit=config.num_envs)
        self.store = MatchEventStore()
        self.buffer = SequenceRolloutBuffer()
        self.rollout_snapshots: dict[int, Any] = {}
        self.collector = self.make_collector()
        self.prior_elapsed = float(self.progress["elapsed_seconds"])
        self.started = time.monotonic()
        self.metrics_path = self.output / "metrics.jsonl"
        self.stop_requested = False
        self.population_event(dict(event="resume" if resumed else "start",
                                   resume_count=self.resume_count,
                                   discarded_partial_trajectories=resumed,
                                   source_change=resumed and bool(self.source_changes)
                                   and self.source_changes[-1]["at_update"] == self.progress["updates"],
                                   cache="ephemeral; rebuilt from raw public histories" if config.rollout_kv_cache
                                         else "none; raw public histories restart with environments"))
        self.write_manifest()

    def make_learner_graphs(self) -> LearnerGraphs | None:
        """Prepare the optional replay blocks before the first backward pass."""
        cfg = self.config
        if not cfg.learner_cuda_graphs:
            return None
        if self.device.type != "cuda":
            raise ValueError("learner_cuda_graphs requires a CUDA training device")
        matches = min(cfg.microbatch_matches or cfg.minibatch_matches, cfg.minibatch_matches)
        # Capture on the actor's device even for a single-process --device cuda:N.
        # PyTorch may reuse its first capture stream across graph invocations.
        with torch.cuda.device(self.device):
            stream = getattr(torch.cuda.graph, "default_capture_stream", None)
            if stream is not None and stream.device != self.actor.bos.device:
                import warnings
                warnings.warn("CUDA graph stream belongs to another GPU, using eager learning")
                return None
            return LearnerGraphs(self.actor, matches)

    def make_collector(self) -> HistoryCollector:
        """The rollout collector over this trainer's env, store and buffer."""
        config = self.config
        collector = HistoryCollector(self.env, self.actor, self.store, self.buffer,
                                self.generator, self.device,
                                seat_policy=self.population.assignment,
                                resolve_policy=self.resolve_rollout_policy,
                                assignment_log=self.population_event,
                                identity_update=(self.identity_update
                                                 if self.critic.config.critic_seat_identity
                                                 else None),
                                kv_cache=config.rollout_kv_cache,
                                profile=self.collection_profiled(),
                                batch_snapshot_policies=config.batch_snapshot_policies,
                                paged_cache=config.rollout_paged_cache,
                                batch_snapshot_encoder=config.batch_snapshot_encoder,
                                joint_learner=config.rollout_joint_learner,
                                grouped_router=config.rollout_grouped_router,
                                grouped_graph=config.rollout_grouped_graph,
                                reserve_slots=config.rollout_reserve_slots,
                                short_graph=config.rollout_short_graph,
                                fused_readout=config.rollout_fused_readout,
                                fused_residual=config.rollout_fused_residual,
                                live_norm=config.rollout_live_norm,
                                grouped_tiles=config.rollout_grouped_tiles,
                                router_columns=config.rollout_router_columns,
                                summary_graph=config.rollout_summary_graph,
                                summary_pages=config.rollout_summary_pages,
                                host_bytes=config.rollout_host_bytes,
                                decoder_graph=config.rollout_decoder_graph,
                                compact_context=config.rollout_compact_context,
                                rank_graph=config.rollout_rank_graph,
                                early_ranks=config.rollout_early_ranks,
                                append_graph=config.rollout_append_graph,
                                page_span=config.rollout_page_span,
                                triton_paged_attention=config.rollout_triton_paged_attention,
                                decoder_kv_cache=config.rollout_decoder_kv_cache,
                                snapshot_decoder_kv_cache=config.rollout_snapshot_decoder_kv_cache,
                                compact_snapshot_kv=config.rollout_compact_snapshot_kv,
                                factor_scorer_input=config.factor_scorer_input,
                                candidate_router_triton=config.candidate_router_triton,
                                snapshot_greedy=config.snapshot_greedy,
                                prefill_learner_cache=config.rollout_prefill_learner_cache,
                                tribute_policy=config.tribute_policy)
        if config.branch_points:
            collector.branch_sampler = BranchSampler(config.branch_points,
                                                     config.branch_confident_share, (config.seed,))
        if config.vrpo:
            collector.store_cand_probs = True
        return collector

    def cuda_cache_trimmed(self) -> bool:
        """Trim the allocator cache (explicit, or with merged snapshot inference)."""
        if self.config.rollout_trim_cuda_cache is None:
            return self.config.batch_snapshot_policies
        return bool(self.config.rollout_trim_cuda_cache)

    def trim_cuda_cache(self, point: str, trims: dict[str, dict]) -> None:
        """``torch.cuda.empty_cache()`` with reserved/allocated bytes before and
        after and the seconds it took, recorded under ``trims[point]``. Only free
        cached blocks are returned to the driver; live tensors and KV caches
        are untouched, so nothing computed changes. A no-op
        (zero bytes) without CUDA."""
        begin = time.perf_counter()
        record = dict(reserved_before=0, allocated_before=0, reserved_after=0,
                      allocated_after=0)
        if self.device.type == "cuda":
            device = self.device
            # Query device-wide headroom at the ordinary phase boundary.
            # Other processes on this GPU may own most of the reservation.
            if self.config.rollout_adaptive_trim:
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

    @contextmanager
    def torch_profile(self, phase: str):
        """Diagnostic, off by default: with ``GUANZERO_TORCH_PROFILE_DIR`` set, the
        updates of this process listed in ``GUANZERO_TORCH_PROFILE_UPDATES`` (comma
        separated, 0 = the first update after start or resume) run ``phase`` under
        ``torch.profiler`` and write per-operator and per-kernel totals to
        ``<dir>/rank-<r>-update-<n>-<phase>.json``. Nothing trained or sampled
        changes; that update's timings include the profiler's overhead."""
        directory = os.environ.get(TORCH_PROFILE_ENV)
        index = int(self.progress["updates"]) - self.session_first_update
        wanted = {int(item) for item in
                  os.environ.get(TORCH_PROFILE_UPDATES_ENV, "").split(",") if item.strip()}
        if not directory or index not in wanted:
            yield
            return
        from torch.profiler import ProfilerActivity, profile
        cuda = self.device.type == "cuda"
        path = Path(directory) / (f"rank-{getattr(self, 'rank', 0)}-update-{index}-{phase}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(phase=phase, update=int(self.progress["updates"]), process_update=index,
                      cuda=cuda, torch=torch.__version__)

        def failed(stage: str, error: Exception) -> None:
            # A diagnostic must not end the run: record why there is no profile.
            path.write_text(json.dumps(dict(record, events=[], error=(
                f"{stage}: {type(error).__name__}: {error}")[:500]), indent=1) + "\n")

        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        try:
            if cuda:
                torch.cuda.synchronize()
            profiler = profile(activities=activities)
            profiler.__enter__()
        except Exception as error:
            failed("start", error)
            yield
            return
        begin = time.perf_counter()
        try:
            yield
        finally:
            try:
                if cuda:
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - begin
                profiler.__exit__(None, None, None)
                pick = lambda event, *names: next((getattr(event, name) for name in names
                                                   if hasattr(event, name)), 0)
                events = [dict(name=event.key, count=event.count,
                               device=str(getattr(event, "device_type", "")).rsplit(".", 1)[-1],
                               self_cpu_us=event.self_cpu_time_total,
                               cpu_us=event.cpu_time_total,
                               self_device_us=pick(event, "self_device_time_total",
                                                   "self_cuda_time_total"),
                               device_us=pick(event, "device_time_total", "cuda_time_total"))
                          for event in profiler.key_averages()]
                events.sort(key=lambda row: -(row["self_device_us"] or row["self_cpu_us"]))
                path.write_text(json.dumps(dict(
                    record, wall_seconds=seconds,
                    self_device_seconds=sum(row["self_device_us"] for row in events) / 1e6,
                    self_cpu_seconds=sum(row["self_cpu_us"] for row in events) / 1e6,
                    events=events), indent=1) + "\n")
            except Exception as error:
                failed("finish", error)

    def collection_profiled(self) -> bool:
        """Profile this update's collection: on, after this process's warmup updates."""
        return (self.config.profile_collection and int(self.progress["updates"])
                - self.session_first_update >= self.config.profile_collection_warmup)

    def _resolve_lineage(self, seed: int, saved: str | None) -> str:
        """Choose the run identity before creating the population or writing any events."""
        return saved if saved is not None else f"{STAGE}-{seed}-{uuid.uuid4().hex[:8]}"

    def population_event(self, event: dict) -> None:
        with (self.output / "population.jsonl").open("a") as stream:
            stream.write(json.dumps({"lineage": self.lineage,
                                     "rollout_session": getattr(self, "resume_count", 0),
                                     **event}) + "\n")

    def precision_record(self) -> dict[str, Any]:
        """Configured and effective FP32 precision of the training device."""
        from train.history_transfers import float32_precision_record
        return float32_precision_record(self.config.tf32, self.device)

    # -- manifest ---------------------------------------------------------------

    def write_manifest(self, *, distributed: dict[str, Any] | None = None) -> None:
        manifest = {
            "stage": STAGE, "lineage": self.lineage, "init": "random", "teacher": None,
            "config": config_dict(self.config), "model_config": config_record(self.actor.config),
            "engine_digest": self.run_identity["engine_digest"],
            "source": self.run_identity["source"],
            "source_changes": self.source_changes,
            "config_changes": self.config_changes,
            "engine_binary_sha256": sha256(Path(gd._gd_core.__file__)),
            "token_schema": {"version": TOKEN_SCHEMA_VERSION, "dim": int(TOKEN_DIM),
                             "forced_bit": False, "private_tribute_flags": False},
            "reward": reward_semantics(self.config.tribute_policy),
            "tribute_policy": self.config.tribute_policy,
            "response_prediction": {
                "schema": RESPONSE_SCHEMA, "mode": self.config.response_mode,
                "coefficient": self.config.response_coef,
                "target_source": "executed actions and future public events in own-lineage self-play",
                "policy_input": "none",
                "target_seat_or_future_events_in_actor_input": False,
            },
            "auxiliary_heads": {
                "heads": list(self.actor.aux_head_names), "coefficient": self.config.aux_coef,
                "warmup_updates": self.config.aux_warmup_updates,
                "start_update": self.progress.get("aux_start_update"),
                "targets": "next public token at every stream position; hidden-hand counts "
                           "(critic storage); the acting team's round return; the seat "
                           "that leads the next trick after the executed candidate",
                "lead_schema": LEAD_SCHEMA,
                **({"critic_teaching": {
                    "target": "detached normalized critic slots before flattening",
                    "loss": "mean squared error", "coefficient": 0.10,
                    "warmup_updates": self.config.teaching_warmup_updates,
                }} if self.config.critic_teaching else {}),
                "policy_input": "none: heads read the encoder/decision state only "
                                "(lead: the executed candidate's scorer input)",
                **({"borel2": {
                    "rank_count": "per hidden seat, count of each rank, each joker and the "
                                  "wild heart card (stored hidden counts; public masks)",
                    "can_beat": "per labelled candidate and hidden seat: cannot / bomb only / "
                                "ordinary answer and one-play finish (engine legal moves)",
                    "can_beat_candidates": self.config.can_beat_candidates,
                    **({"branch": "candidate value from the scorer input; value minus the "
                                  "highest-scored candidate's fits the net-level difference "
                                  "of greedy branches to the round end (train/history_branch.py)",
                        "branch_points": self.config.branch_points,
                        "branch_candidates": self.config.branch_candidates,
                        "branch_confident_share": self.config.branch_confident_share,
                        "branch_coef": self.config.branch_coef,
                        "branch_warmup_updates": self.config.branch_warmup_updates}
                       if "branch" in self.actor.aux_head_names else {})}}
                   if {"rank_count", "can_beat", "branch"} & set(self.actor.aux_head_names)
                   else {}),
            },
            "candidates": "full canonical set in engine order; every candidate selectable",
            "wild_usage": self.config.wild_usage,
            "action_set": HOUSE_ACTION_SET,
            "seats": "match-pinned current/own-lineage snapshot seats; learner rows only",
            "population": {"snapshot_updates": self.config.snapshot_updates,
                           "recent": self.config.population_recent,
                           "snapshot_probability": self.config.snapshot_probability,
                           "snapshot_play": ("greedy" if self.config.snapshot_greedy
                                             else "sampled"),
                           "archive_every": self.config.population_archive_every,
                           "archive_size": self.config.population_archive_size,
                           "archive_share": self.config.population_archive_share,
                           "archive_filter": self.config.population_archive_filter,
                           "archive_min_tv": self.config.population_archive_min_tv,
                           "archive_max_age_updates": self.config.population_archive_max_age_updates,
                           "behavior_probe_rows": self.config.population_behavior_probe_rows,
                           "behavior_probe_seed": self.config.population_behavior_probe_seed,
                           "guaranteed_learner_seats": 1},
            "float32_precision": self.precision_record(),
            "inference": {**runtime_settings(self.device),
                          "causal_sdpa": self.actor.causal_sdpa,
                          "rollout_kv_cache": self.collector.kv_cache,
                          "rollout_batched_attention": self.actor.batched_private_attention,
                          "rollout_wide_projection": self.actor.wide_private_projection,
                          "learner_batched_attention": self.actor.batched_match_attention,
                          "learner_length_groups": self.config.learner_length_groups,
                          "learner_chosen_response": self.config.learner_chosen_response,
                          "factor_scorer_input": self.actor.factor_scorer_input,
                          "candidate_router_triton": self.actor.candidate_router_triton,
                          "rollout_paged_cache": self.collector.paged_cache,
                          "batch_snapshot_encoder": self.collector.batch_snapshot_encoder,
                          "rollout_joint_learner": self.collector.joint_learner,
                          "rollout_grouped_router": self.collector.grouped_router,
                          "rollout_page_span": self.collector.page_span,
                          "rollout_triton_paged_attention": self.collector.triton_paged_attention,
                          "rollout_decoder_kv_cache": self.collector.decoder_kv_cache,
                          "rollout_snapshot_decoder_kv_cache":
                              self.collector.snapshot_decoder_kv_cache,
                          "rollout_compact_snapshot_kv": self.collector.compact_snapshot_kv,
                          "rollout_prefill_learner_cache":
                              self.collector.prefill_learner_cache,
                          "batch_snapshot_policies": self.config.batch_snapshot_policies,
                          "rollout_trim_cuda_cache": self.config.rollout_trim_cuda_cache,
                          "cuda_cache_trim": "torch.cuda.empty_cache() after collect and after "
                                             "learn (None: with merged snapshot inference); "
                                             "allocator timing only",
                          "snapshot_batching": "merged head over stacked snapshot weights; "
                                               "per-identity public KV cache",
                          "reuse_cache_lengths": self.collector.reuse_cache_lengths,
                          "cache_boundary": "public-only; separate policy/env/match; learner invalidated before learn"},
            "resume": "restore optimizer/RNG/population; discard partial rounds and assignments; "
                      "restart environments and public histories; no persistent cache",
            "parameters": {"actor": count_parameters(self.actor),
                           "critic": count_parameters(self.critic)},
            "torch": torch.__version__, "device": str(self.device),
            "weight_transfer": "before each collection; included in collection timing",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if distributed is not None:
            manifest["distributed"] = distributed
        (self.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # -- one iteration ----------------------------------------------------------

    def stacked_snapshot_device(self) -> str | None:
        """Where population snapshots live: ``"cpu"`` when merged snapshot inference
        with the merged encoder is configured off the CPU, else ``None`` (the learner's
        device). In that mode every snapshot forward runs from the collector's
        stacked copy (``SnapshotHeads``), so on-device snapshot copies were a second,
        unused copy of each one. Placement only: the stacked values are the same."""
        cfg = self.config
        merged = cfg.batch_snapshot_encoder and cfg.batch_snapshot_policies
        return "cpu" if merged and self.device.type != "cpu" else None

    def snapshots_stacked(self) -> bool:
        """Every snapshot forward of the next collection reads ``SnapshotHeads``."""
        return bool(self.collector.batch_snapshot_policies and self.collector.batch_snapshot_encoder)

    def resolve_rollout_policy(self, identity: int):
        if identity == 0:
            return self.actor
        model = self.population.resolve(identity)
        if self.snapshots_stacked():
            return model    # the collector's SnapshotHeads copies it to the device
        if self.population.snapshot_device is None:
            return model
        # A CPU-resident snapshot run by its own module gets a copy on the device.
        if identity not in self.rollout_snapshots:
            self.rollout_snapshots[identity] = copy.deepcopy(model).to(self.device)
        return self.rollout_snapshots[identity]

    def collect(self):
        for identity in list(self.rollout_snapshots):
            if identity not in self.population.models or self.snapshots_stacked():
                del self.rollout_snapshots[identity]
        self.collector.policy_decisions.clear()
        if self.collector.branch_sampler is not None:
            self.collector.branch_sampler.start(self.progress["updates"], getattr(self, "rank", 0))
        with self.collector.frozen_weights():
            return self.collector.collect(self.config.steps_per_update,
                                          version=self.progress["updates"])

    def identity_update(self, identity: int) -> int:
        """The update a resident snapshot was taken at (critic seat input)."""
        return int(self.population.metadata[int(identity)]["update"])

    def critic_seats(self, rows: np.ndarray | slice) -> np.ndarray | None:
        """Per-row critic seat input, or ``None`` without ``critic_seat_identity``."""
        if not self.critic.config.critic_seat_identity:
            return None
        data = self.buffer.compact()
        return self.collector.seat_features(data["env"][rows], data["match"][rows],
                                            data["seat"][rows], data["version"][rows])

    def _critic_host_arrays(self, data: dict[str, np.ndarray], rows: np.ndarray
                            ) -> tuple[np.ndarray, ...]:
        inputs = (data["obs"][rows], data["hidden"][rows])
        seats = self.critic_seats(rows)
        return inputs if seats is None else (*inputs, seats)

    @torch.no_grad()
    def refresh_values(self, chunk: int = 1024) -> np.ndarray:
        """Current critic value of completed rows, and zero for unfinished rows."""
        data = self.buffer.compact()
        values = np.zeros(len(self.buffer), np.float32)
        completed = np.sort(self.buffer.completed_rows())
        for begin in range(0, len(completed), chunk):
            rows = completed[begin:begin + chunk]
            obs, hidden, *seats = upload_arrays(self._critic_host_arrays(data, rows), self.device)
            values[rows] = self.critic(obs, hidden, seats[0] if seats else None).float().cpu().numpy()
        return values

    @torch.no_grad()
    def refresh_vrpo_values(self, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Current ``(Q(s, a_chosen), V^pi(s))`` on completed rows, zero elsewhere."""
        from train.q_critic import expected_value

        data = self.buffer.compact()
        n = len(self.buffer)
        q_chosen = np.zeros(n, np.float32)
        v_pi = np.zeros(n, np.float32)
        completed = np.sort(self.buffer.completed_rows())
        if not len(completed):
            return q_chosen, v_pi
        if "cand_probs" not in data:
            raise RuntimeError("VRPO requires stored learner candidate probabilities")
        for begin in range(0, len(completed), chunk):
            rows = completed[begin:begin + chunk]
            counts_h = data["cand_count"][rows].astype(np.int64, copy=False)
            src = ragged_index(data["cand_start"][rows], counts_h)
            picks_h = np.cumsum(counts_h) - counts_h + data["chosen"][rows]
            cand, probs, counts, picks, obs, hidden, *seats = upload_arrays(
                (data["cand"][src], data["cand_probs"][src].astype(np.float32, copy=False),
                 counts_h, picks_h, *self._critic_host_arrays(data, rows)), self.device)
            q_flat = self.critic.forward_all(obs, hidden, cand, counts, seats[0] if seats else None)
            v_pi[rows] = expected_value(q_flat, probs.to(q_flat.dtype), counts).float().cpu().numpy()
            q_chosen[rows] = q_flat[picks].float().cpu().numpy()
        return q_chosen, v_pi

    def recompute_log_probs(self, rows: np.ndarray, streams=None
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        """Current-actor log-probability of each stored row's chosen candidate
        and the entropy over its full candidate set, from raw tokens."""
        inputs, chosen = self.buffer.decision_inputs(rows, self.store, self.device, streams)
        log_probs = self.actor.candidate_log_probs(inputs)
        return log_probs[chosen], segment_entropy(log_probs, inputs.rows, inputs.decisions)

    def minibatches(self) -> Iterator[np.ndarray]:
        cfg = self.config
        return self.buffer.minibatches(cfg.minibatch_matches, self.rng,
                                       cfg.microbatch_candidates if cfg.balance_candidates else 0)

    def branch_pairs(self, rows: np.ndarray) -> int:
        """Count each labelled candidate paired with the highest-scored play."""
        labels = self.buffer.branch_labels
        return sum(len(labels[r][0]) - 1 for r in rows.tolist() if r in labels)

    def _play_labels(self, label: Callable, rows: np.ndarray) -> np.ndarray:
        """Only completed Play rows can reach these two auxiliary losses."""
        cache = getattr(self, "_play_label_cache", None)
        if cache is None:
            return label(self.buffer, self.store, rows)
        if label not in cache:
            # Valid targets include zero. A missing label needs a distinct sentinel.
            cache[label] = np.full(len(self.buffer), -1, np.int64)
        table = cache[label]
        targets = table[rows]
        missing = targets < 0
        if missing.any():
            ids = rows[missing]
            targets[missing] = label(self.buffer, self.store, ids)
            table[ids] = targets[missing]
        return targets

    def _prepare_inputs(self, rows: np.ndarray) -> _PreparedInputs:
        """Read only the finalized rollout and configuration. No model evaluation."""
        cfg = self.config
        predict = cfg.response_mode != "none"
        # The response and lead targets are defined for executed Play actions only:
        # labels, losses and accuracies use Play rows (learned tribute stores
        # exchange rows too). ``play_row`` is uploaded only when a row is not Play,
        # so a Play-only minibatch is packed and computed exactly as before.
        play = ~np.isin(self.buffer.compact()["phase"][rows], EXCHANGE_PHASES)
        all_play = bool(play.all())
        play_rows = rows if all_play else rows[play]

        def on_play(labels: np.ndarray, fill: int) -> np.ndarray:
            if all_play:
                return labels
            full = np.full(len(rows), fill, np.int64)
            full[play] = labels
            return full

        extra = ({"response_target": on_play(self._play_labels(
            opponent_response_labels, play_rows), 0)} if predict else {})
        if "outcome" in self.actor.aux_head_names:
            extra["outcome_target"] = round_outcomes(self.buffer, rows)
        if "lead" in self.actor.aux_head_names:
            extra["lead_target"] = on_play(self._play_labels(next_leader_labels, play_rows), 0)
        if not all_play and (predict or "lead" in self.actor.aux_head_names):
            extra["play_row"] = play.astype(np.int64)
        seats = self.critic_seats(rows)
        if seats is not None:
            extra["critic_seats"] = seats
        if exploration.weighting(cfg) and cfg.entropy_relax_period:
            data = self.buffer.compact()
            extra["entropy_relaxed"] = exploration.relaxed_rows(
                cfg, getattr(self, "rank", 0), data["env"][rows], data["version"][rows]
            ).astype(np.int64)
        # Actor inputs, stored row data and response targets: one packed upload.
        summary = (cfg.round_summary_tokens, cfg.max_rounds) if cfg.round_summary_tokens else None
        batch = self.buffer.training_batch(rows, self.store, self.device, extra=extra or None,
                                           length_groups=cfg.learner_length_groups,
                                           width=cfg.width, round_summary=summary)
        return _PreparedInputs(rows, batch, None if all_play else play)

    def minibatch_loss(self, rows: np.ndarray, *, graphs: LearnerGraphs | None = None,
                       branch_pairs_per_row: float | None = None,
                       value_backward_scale: float | None = None,
                       prepared: _PreparedInputs | None = None
                       ) -> dict[str, torch.Tensor]:
        cfg = self.config
        predict = cfg.response_mode != "none"
        if prepared is None:
            prepared = self._prepare_inputs(rows)
            self.learn_mark("batch_and_upload")
        elif not np.array_equal(prepared.rows, rows):
            raise RuntimeError("learner prefetch does not match the scheduled rows")
        batch = prepared.batch
        inputs, chosen, row = batch.inputs, batch.chosen, batch.fields
        inputs.learner_graphs = graphs
        shared_rank = None
        rank_encoder = self.actor.rank_encoder
        # Rank graph replay takes the original observation and owns its feature extraction.
        if (graphs is None and rank_encoder is not None and self.actor.config.private_obs_mode == "full"
                and getattr(self.critic, "rank_encoder", None) is not None):
            shared_rank = rank_features(inputs.obs.float(), rank_encoder.card_index,
                                        rank_encoder.global_index)
        critic_targets = [] if cfg.critic_teaching else None
        if cfg.vrpo:
            value_pred = self.critic.forward_chosen(
                inputs.obs, row["hidden"], inputs.cand[chosen], row.get("critic_seats"),
                precomputed_rank_features=shared_rank)
        elif critic_targets is not None or shared_rank is not None:
            value_pred = self.critic(inputs.obs, row["hidden"], row.get("critic_seats"),
                                     targets=critic_targets, precomputed_rank_features=shared_rank)
        else:
            value_pred = self.critic(inputs.obs, row["hidden"], row.get("critic_seats"))
        value_loss = F.mse_loss(value_pred, row["returns"])
        value_total = cfg.value_coef * value_loss
        if value_backward_scale is not None:
            self.learn_mark("forward")
            (value_total if value_backward_scale == 1.0 else value_backward_scale * value_total).backward()
            self.learn_mark("backward")
            value_loss, value_total = value_loss.detach(), value_total.detach()
            del value_pred

        inputs.candidate_rows = inputs.rows  # shared by the router, log-softmax and entropy
        play_mask = row["play_row"].bool() if "play_row" in row else None
        response_stats = {}
        aux_stats = {}
        aux_branch = {}
        heads = self.actor.aux_head_names
        teaching = [] if cfg.critic_teaching else None
        if not predict and not heads and teaching is None:
            all_log_probs = self.actor.candidate_log_probs(inputs, precomputed_rank_features=shared_rank)
        else:
            encoded_streams: list = []
            rank_out = self.actor.rank_out()
            state = self.actor.decision_states(None, inputs, encoded_streams if heads else None,
                                               rank_out=rank_out, precomputed_rank_features=shared_rank)
            chosen_only = cfg.learner_chosen_response
            lead_logits: list = []
            beat_out: list = []
            beat_select = (self.can_beat_selector(inputs, chosen, prepared.play)
                           if "can_beat" in heads else None)
            value_out: list = []
            value_rows = pairs = None
            if branch_learning(cfg):
                flat, *pairs = branch_batch(rows, self.buffer.compact()["cand_count"][rows],
                                            self.buffer.branch_labels)
                value_rows = torch.as_tensor(flat, device=inputs.cand.device)
                pairs = [torch.as_tensor(a, device=inputs.cand.device) for a in pairs]
            logits, response = self.actor.candidate_outputs(
                state, inputs.cand, inputs.offsets, predict=predict,
                response_rows=chosen if (predict and chosen_only) else None, rows=inputs.rows,
                obs=inputs.obs, lead_rows=chosen if "lead" in heads else None,
                teaching_out=teaching, lead_out=lead_logits, rank_tokens=self.actor.rank_tokens(rank_out),
                beat_select=beat_select, beat_out=beat_out if beat_select else None,
                value_rows=value_rows, value_out=value_out if value_rows is not None else None)
            all_log_probs = segment_log_softmax(logits, inputs.rows, inputs.decisions)
            if value_rows is not None:
                aux_branch = branch_loss(value_out[0], *pairs, len(rows),
                                         pairs_per_row=branch_pairs_per_row)
                aux_branch["branch_coefficient"] = aux_branch["branch_loss"].new_tensor(
                    self.branch_coefficient()).detach()
            if predict:
                targets = row["response_target"]
                # Outcomes exist ONLY for executed actions.
                prediction = response if chosen_only else response[chosen]
                if play_mask is not None:
                    prediction, targets = prediction[play_mask], targets[play_mask]
                if len(targets):
                    response_stats = {
                        "response_loss": F.cross_entropy(prediction, targets),
                        "response_accuracy": (prediction.argmax(-1) == targets).float().mean(),
                        "response_event_fraction": (targets != 0).float().mean()}
                else:   # no Play row: a zero loss that keeps the graph
                    zero = prediction.float().sum() * 0.0
                    response_stats = {"response_loss": zero,
                                      "response_accuracy": zero.detach(),
                                      "response_event_fraction": zero.detach()}
            if heads:
                lead = lead_logits[0] if lead_logits else None
                if lead is not None and play_mask is not None:
                    lead = lead[play_mask]
                    row = {**row, "lead_target": row["lead_target"][play_mask]}
                beat = None
                if beat_out:
                    picked, beat_logits = beat_out[0]
                    beat = (beat_logits, self.can_beat_labels(inputs, row, picked))
                aux_stats = self.auxiliary_losses(state, inputs, row, encoded_streams, lead, beat)
        log_prob = all_log_probs[chosen]
        entropy = segment_entropy(all_log_probs, inputs.rows, inputs.decisions)
        old = row["logp"]
        advantage = row["advantage"]
        log_ratio = log_prob - old
        ratio = log_ratio.exp()
        if self.advantage_moments is not None:   # data parallel: the cross-rank minibatch
            advantage = (advantage - self.advantage_moments[0]) / (self.advantage_moments[1] + 1e-8)
        elif len(advantage) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        clipped = torch.minimum(ratio * advantage,
                                ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage)
        surrogate = -clipped.mean()
        mean_entropy = entropy.mean()
        explore = {}
        if exploration.weighting(cfg):
            weight = exploration.entropy_weights(all_log_probs, inputs.rows, inputs.decisions, cfg,
                                                 self.entropy_stage(), row.get("entropy_relaxed"))
            explore = exploration.weighted_entropy(entropy, weight)
            policy_total = surrogate - cfg.entropy * explore["entropy_weighted"]
        else:
            policy_total = surrogate - cfg.entropy * mean_entropy
        if response_stats:
            policy_total = policy_total + cfg.response_coef * response_stats["response_loss"]
        if aux_stats:
            policy_total = policy_total + aux_stats["aux_coefficient"] * aux_stats["aux_loss"]
        if aux_branch:
            policy_total = policy_total + aux_branch["branch_coefficient"] * aux_branch["branch_loss"]
        if teaching is not None:
            loss = F.mse_loss(teaching[0], critic_targets[0])
            warmup = max(1, cfg.teaching_warmup_updates)
            weight = 0.10 * min(1.0, (self.progress["teaching_updates"] + 1) / warmup)
            policy_total = policy_total + weight * loss
            aux_stats.update(teaching_loss=loss, teaching_coefficient=loss.new_tensor(weight))
        with torch.no_grad():
            delta = ratio - 1
            approx_kl = (delta - log_ratio).mean()
            deviation = delta.abs()
            clip_fraction = (deviation > cfg.clip).float().mean()
            ratio_deviation = deviation.max()
        self.learn_mark("forward")
        return {"policy_total": policy_total, "value_total": value_total,
                "policy_loss": surrogate, "value_loss": value_loss, "entropy": mean_entropy,
                "approx_kl": approx_kl, "clip_fraction": clip_fraction,
                "ratio_deviation": ratio_deviation, **response_stats, **aux_stats, **aux_branch,
                **explore}

    def aux_coefficient(self) -> float:
        """This update's auxiliary-loss weight: ``aux_coef`` ramped linearly over
        ``aux_warmup_updates`` updates from the heads' insertion."""
        cfg = self.config
        if not cfg.aux_warmup_updates:
            return cfg.aux_coef
        since = int(self.progress["updates"]) - int(self.progress.get("aux_start_update", 0)) + 1
        return cfg.aux_coef * min(1.0, since / cfg.aux_warmup_updates)

    def entropy_stage(self) -> float:
        """Tightening progress of the exploration schedule at this update: the lineage's
        decisions before its collection (``progress["decisions"]`` counts every
        process under DDP; train/history_exploration.py)."""
        return exploration.stage(self.config, int(self.progress["decisions"]))

    def branch_coefficient(self) -> float:
        """``branch_coef`` ramped over ``branch_warmup_updates`` from the update
        branching started (``progress["branch_start_update"]``)."""
        cfg = self.config
        if cfg.branch_warmup_updates == 0:
            return cfg.branch_coef
        start = int(self.progress.get("branch_start_update", self.progress["updates"]))
        since = int(self.progress["updates"]) - start + 1
        return cfg.branch_coef * min(1.0, since / cfg.branch_warmup_updates)

    def play_branches(self) -> dict[str, Any]:
        """Branches from this collection's points (train.history_branch); the
        labels join ``buffer.branch_labels``. Returns the update's statistics."""
        started = time.perf_counter()
        sampler = self.collector.branch_sampler
        points = sampler.points()
        identities = sorted({int(x) for p in points for x in p.seats})
        actors = {identity: self.resolve_rollout_policy(identity) for identity in identities}
        modes = {identity: ("sample" if identity == 0 or not self.config.snapshot_greedy
                            else "greedy") for identity in identities}
        labels, rerun_points, results, stats = run_branches(
            points, actors, self.store, self.config.action_config(),
            candidates=self.config.branch_candidates, rng=sampler.rng, seat_modes=modes)
        self.buffer.branch_labels.update(labels)
        self.branch_last = (points, rerun_points, results)
        stats.update(eligible=sampler.eligible,
                     **{f"{kind}_points": len(r.items) for kind, r in sampler.reservoirs.items()},
                     **{f"{kind}_seen": r.seen for kind, r in sampler.reservoirs.items()},
                     labelled_rows=len(self.buffer.branch_labels),
                     seconds=time.perf_counter() - started)
        return stats

    def can_beat_selector(self, inputs, chosen: torch.Tensor, play: np.ndarray | None):
        """``beat_select`` for ``candidate_outputs``: the executed and most probable
        candidates of the Play rows (``play`` None: every row is Play)."""
        is_pass = inputs.cand[:, int(gd.ACT_TYPE)] > 0.5      # type 0 is Pass
        decisions = (None if play is None else
                     torch.as_tensor(np.flatnonzero(play), device=inputs.cand.device))

        def select(logits: torch.Tensor) -> torch.Tensor:
            return select_label_candidates(logits, inputs.rows, inputs.offsets, chosen, is_pass,
                                           self.config.can_beat_candidates, decisions)
        return select

    def can_beat_labels(self, inputs, row: dict[str, torch.Tensor], picked: torch.Tensor
                        ) -> torch.Tensor:
        """``[k, 3, 2]`` labels of the picked candidates from the engine (on the host)."""
        decision = inputs.rows[picked]
        levels = self.round_levels(inputs.obs[decision])
        labels = can_beat_targets(inputs.cand[picked].float().cpu().numpy(),
                                  row["hidden"][decision].cpu().numpy(),
                                  levels.cpu().numpy())
        return torch.as_tensor(labels, device=picked.device)

    @staticmethod
    def round_levels(obs: torch.Tensor) -> torch.Tensor:
        """The round's level rank of each observation (public)."""
        start = int(gd.OBS_LEVELS)
        return obs[:, start:start + 13].argmax(-1)

    def auxiliary_losses(self, state: torch.Tensor, inputs, row: dict[str, torch.Tensor],
                         encoded_streams: list, lead_logits: torch.Tensor | None = None,
                         beat: tuple[torch.Tensor, torch.Tensor] | None = None
                         ) -> dict[str, torch.Tensor]:
        """The configured heads' losses and diagnostics (train/history_aux.py);
        ``aux_loss`` is their sum and ``aux_coefficient`` this update's weight."""
        heads = self.actor.aux_head_names
        stats: dict[str, torch.Tensor] = {}
        total = state.new_zeros(())
        if "next" in heads:
            if not encoded_streams:
                raise RuntimeError("the next-token head needs the encoded streams")
            s = inputs.streams
            parts = []
            for encoded, group in encoded_streams:
                if isinstance(group, RoundNextTargets):
                    # Round-summary actor: every encoded round predicts its own events
                    # (position s of a round has seen that round's first s events);
                    # ``valid`` is cut to the events some decision of the minibatch reads.
                    logits = self.actor.next_logits(encoded[:, :group.tokens.shape[1]])
                    parts.append((logits.reshape(-1, logits.shape[-1]),
                                  group.tokens.reshape(-1, group.tokens.shape[-1]),
                                  group.valid.reshape(-1)))
                    continue
                # Positions up to each match's longest cited prefix count (the tokens
                # some decision of the minibatch read), so the loss is the same set
                # of positions whether or not the learner encodes in length groups.
                if group is None:
                    tokens, lengths = s.tokens, s.lengths
                    cited = torch.zeros_like(lengths).scatter_reduce(
                        0, inputs.match_index, inputs.prefix, reduce="amax")
                else:
                    n = group.tokens
                    tokens = s.tokens[group.matches, :n]
                    lengths = s.lengths[group.matches].clamp(max=n)
                    cited = torch.zeros_like(lengths).scatter_reduce(
                        0, group.local_match, inputs.prefix[group.rows], reduce="amax")
                count = tokens.shape[1]
                # Position s has seen s tokens and predicts token s; positions at or
                # past a stream's length are padding.
                limit = torch.minimum(lengths, cited)
                valid = torch.arange(count, device=tokens.device)[None] < limit[:, None]
                logits = self.actor.next_logits(encoded[:, :count])
                parts.append((logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1, tokens.shape[-1]),
                              valid.reshape(-1)))
            # A single encoded group is already flat and contiguous. Avoid
            # cloning its logits, labels and mask just to concatenate one part.
            next_inputs = (parts[0] if len(parts) == 1 else
                           tuple(torch.cat([part[i] for part in parts]) for i in range(3)))
            stats.update(next_token_loss(*next_inputs))
            total = total + stats["next_loss"]
        if "belief" in heads:
            stats.update(belief_loss(self.actor.belief_logits(state), row["hidden"]))
            total = total + stats["belief_loss"]
        if "outcome" in heads:
            stats.update(outcome_loss(self.actor.outcome_value(state), row["outcome_target"]))
            total = total + stats["outcome_loss"]
        if "lead" in heads:
            if lead_logits is None:
                raise RuntimeError("the lead head needs the executed candidates' logits")
            stats.update(lead_loss(lead_logits, row["lead_target"]))
            total = total + stats["lead_loss"]
        if "rank_count" in heads:
            stats.update(rank_count_loss(self.actor.rank_count_logits(state), row["hidden"],
                                         self.round_levels(inputs.obs)))
            total = total + stats["rank_count_loss"]
        if "can_beat" in heads:
            if beat is None:
                raise RuntimeError("the can_beat head needs the picked candidates' logits")
            stats.update(can_beat_loss(*beat))
            labelled = (beat[1][..., 0] >= 0).sum().to(state.dtype)
            stats["can_beat_labels_per_row"] = labelled / max(len(state), 1)
            total = total + stats["can_beat_loss"]
        stats["aux_loss"] = total
        stats["aux_coefficient"] = state.new_tensor(self.aux_coefficient())
        return stats

    CALIBRATION_BUCKETS = (("20-27", 20, 27), ("10-19", 10, 19), ("4-9", 4, 9), ("1-3", 1, 3))

    def critic_calibration(self, values: np.ndarray) -> dict[str, dict[str, Any]]:
        """Pre-update state value vs. realized team net levels on completed Play rows."""
        data = self.buffer.compact()
        rows = self.buffer.samples
        rows = rows[~np.isin(data["phase"][rows], EXCHANGE_PHASES)]
        start = int(gd.OBS_OWN_HAND)
        sizes = data["obs"][rows, start:int(gd.OBS_UNSEEN)].sum(axis=1)
        errors = (values[rows] - round_outcomes(self.buffer, rows)).astype(np.float64)
        result: dict[str, dict[str, Any]] = {}
        for label, low, high in self.CALIBRATION_BUCKETS:
            e = errors[(sizes >= low) & (sizes <= high)]
            result[label] = {
                "count": int(len(e)),
                "mse": float(np.square(e).mean()) if len(e) else None,
                "signed_error": float(e.mean()) if len(e) else None,
            }
        return result

    def learn_summary(self) -> tuple[dict[str, Any], int]:
        """Values, GAE (or VRPO) and the update's data statistics; returns ``(stats, samples)``.

        ``stats`` holds every learning key (``None`` until ``learn`` fills it).
        """
        cfg = self.config
        self.collector.invalidate_learner_cache()
        if cfg.vrpo:
            q_chosen, v_pi = self.refresh_vrpo_values()
            values = q_chosen
            samples = self.buffer.finalize_vrpo(q_chosen, v_pi, cfg.gamma, cfg.gae_lambda)
        else:
            v_pi = None
            values = self.refresh_values()
            samples = self.buffer.finalize(values, cfg.gamma, cfg.gae_lambda)
        stats: dict[str, Any] = {"update_samples": samples, "minibatches": 0, "microbatches": 0}
        stats.update({key: None for key in self.STAT_KEYS})
        stats.update({"mean_reward": None, "mean_abs_reward": None, "mean_return": None,
                      "explained_variance": None})
        if cfg.vrpo:
            stats["vrpo_q_v_abs_diff"] = None
        if cfg.critic_calibration:
            stats["critic_calibration"] = self.critic_calibration(v_pi if cfg.vrpo else values)
        if cfg.tribute_policy == "learned":
            stats["exchange"] = None    # filled below (all buckets empty without samples)
        if samples == 0:
            if cfg.tribute_policy == "learned":
                stats["exchange"] = self.exchange_metrics()
            return stats, samples
        rows = self.buffer.samples
        if cfg.vrpo:
            stats["vrpo_q_v_abs_diff"] = float(np.abs(values[rows] - v_pi[rows]).mean())
        returns = self.buffer.returns[rows]
        variance = float(np.var(returns))
        stats["explained_variance"] = (1.0 - float(np.var(returns - values[rows])) / variance
                                       if variance > 0 else 0.0)
        stats["mean_return"] = float(returns.mean())
        prefixes = self.buffer.compact()["prefix"][rows]
        stats["learn_mean_prefix"] = float(prefixes.mean())
        stats["learn_max_prefix"] = int(prefixes.max())
        terminal = self.buffer.done[rows]
        rewards = self.buffer.reward[rows][terminal]
        # All four seats are the learner, so the signed mean is zero-sum noise;
        # the magnitude is the levels at stake per finished trajectory.
        stats["mean_reward"] = float(rewards.mean()) if rewards.size else None
        stats["mean_abs_reward"] = float(np.abs(rewards).mean()) if rewards.size else None
        if cfg.tribute_policy == "learned":
            stats["exchange"] = self.exchange_metrics()
        return stats, samples

    EXCHANGE_BUCKETS = ("tribute_partner", "tribute_opponent",
                        "back_tribute_partner", "back_tribute_opponent")

    @torch.no_grad()
    def exchange_metrics(self, chunk: int = 2048) -> dict[str, dict[str, Any]]:
        """Learned tribute monitoring over this update's trainable exchange rows
        with two or more candidates, before the update (the collecting policy).

        Four buckets by phase and by whether the card goes to the partner
        (``obs[OBS_ROLES + 5]``): ``count``; ``norm_entropy``, the mean of
        ``H / ln K``; ``rule_agree``, the fraction whose highest-scored candidate
        is the engine's fixed rule (``greedy_choice``); ``adv_mean``/``adv_std``
        of the raw GAE advantages. Logging only: the loss is unchanged.
        """
        from train.model import select_actions
        data = self.buffer.compact()
        rows = self.buffer.samples
        phase = data["phase"][rows]
        pick = rows[np.isin(phase, EXCHANGE_PHASES) & (data["cand_count"][rows] > 1)]
        greedy = np.zeros(len(pick), np.int64)
        norm_entropy = np.zeros(len(pick), np.float64)
        for begin in range(0, len(pick), chunk):
            part = pick[begin:begin + chunk]
            inputs, _ = self.buffer.decision_inputs(part, self.store, self.device)
            rank_out = self.actor.rank_out()
            state = self.actor.decision_states(None, inputs, rank_out=rank_out)
            logits = self.actor.candidate_logits(state, inputs.cand, inputs.offsets,
                                                 rows=inputs.rows, obs=inputs.obs,
                                                 rank_tokens=self.actor.rank_tokens(rank_out))
            log_probs = segment_log_softmax(logits, inputs.rows, inputs.decisions)
            entropy = segment_entropy(log_probs, inputs.rows, inputs.decisions)
            greedy[begin:begin + len(part)] = select_actions(logits, inputs.offsets).cpu().numpy()
            norm_entropy[begin:begin + len(part)] = (
                entropy.double().cpu().numpy() / np.log(data["cand_count"][part]))
        partner = data["obs"][pick, int(gd.OBS_ROLES) + 5] > 0
        tribute = data["phase"][pick] == int(gd.Phase.Tribute)
        rule = data["rule_choice"][pick] if "rule_choice" in data else None
        advantage = self.buffer.advantage[pick].astype(np.float64)
        out: dict[str, dict[str, Any]] = {}
        for name, mask in zip(self.EXCHANGE_BUCKETS, (tribute & partner, tribute & ~partner,
                                                      ~tribute & partner, ~tribute & ~partner)):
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

    # Hooks that data-parallel training overrides (train/history_ddp.py).

    def epoch_batches(self, samples: int) -> Iterator[tuple[np.ndarray | None, np.ndarray | None]]:
        """Yield minibatch rows and optional global advantage statistics for this epoch."""
        return ((rows, None) for rows in self.minibatches())

    def _batch_schedule(self, samples: int
                        ) -> Iterator[tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]]:
        """Yield the current step and optional next local rows, within this epoch."""
        batches = self.epoch_batches(samples)
        if self.config.learner_prefetch:
            # The permutation and DDP moments are fixed before the first step.
            # Padding on either side still participates in every reduction.
            for (rows, moments), (following, _) in pairwise(chain(batches, [(None, None)])):
                yield rows, moments, following
        else:
            for rows, moments in batches:
                yield rows, moments, None

    def _accumulate_chunks(self, rows: np.ndarray, scale: float = 1.0, *,
                           prepared: _PreparedInputs | None = None,
                           branch_pairs_per_row: float | None = None) -> dict[str, torch.Tensor]:
        """Forward and backward over ``rows``, splitting into match microbatches when configured."""
        # A replay reuses its output storage. Restrict it to the path where
        # backward finishes before the next forward, including across chunks.
        loss = self.minibatch_loss
        if self.learner_graphs is not None:
            loss = partial(loss, graphs=self.learner_graphs)
        chunks = self.buffer.match_chunks(rows, self.config.microbatch_matches,
                                          self.config.microbatch_candidates)
        if branch_learning(self.config):
            if branch_pairs_per_row is None:
                branch_pairs_per_row = self.branch_pairs(rows) / len(rows)
            loss = partial(loss, branch_pairs_per_row=branch_pairs_per_row)
        self.microbatches += len(chunks)
        if len(chunks) == 1:
            terms = loss(rows, value_backward_scale=scale, prepared=prepared)
            objective = terms["policy_total"] if scale == 1.0 else scale * terms["policy_total"]
            overlap = getattr(self, "router_overlap", None)
            if overlap is None:
                objective.backward()
            else:
                # Only a single complete backward may publish gradients early.
                # Accumulated chunks take the two reductions after the final one.
                with overlap.watch():
                    objective.backward()
            self.learn_mark("backward")
            return terms
        # Keep advantage normalization over the full minibatch when single-process
        # microbatching runs (DDP sets advantage_moments across ranks beforehand).
        own_moments = self.advantage_moments is None
        if own_moments and len(rows) > 1:
            advantage = self.buffer.advantage[rows].astype(np.float64)
            self.advantage_moments = (float(advantage.mean()), float(advantage.std(ddof=1)))
        total_rows = float(len(rows))
        combined: dict[str, torch.Tensor] = {}
        try:
            for chunk in chunks:
                weight = float(len(chunk)) / total_rows
                chunk_scale = scale * weight
                terms = loss(chunk, value_backward_scale=chunk_scale, prepared=prepared)
                prepared = None
                (chunk_scale * terms["policy_total"]).backward()
                self.learn_mark("backward")
                for key, value in terms.items():
                    if key in ("policy_total", "value_total"):
                        continue
                    detached = value.detach()
                    if key == "ratio_deviation":
                        combined[key] = (torch.maximum(combined[key], detached)
                                         if key in combined else detached)
                    elif key in ("aux_coefficient", "branch_coefficient", "teaching_coefficient"):
                        combined[key] = detached
                    else:
                        combined[key] = (combined[key] + weight * detached
                                         if key in combined else weight * detached)
        finally:
            if own_moments:
                self.advantage_moments = None
        return combined

    def backward_minibatch(self, rows: np.ndarray | None, totals: np.ndarray | None = None, *,
                           prepared: _PreparedInputs | None = None
                           ) -> dict[str, torch.Tensor] | None:
        """Loss terms of ``rows`` with their gradients accumulated."""
        assert rows is not None
        return self._accumulate_chunks(rows, scale=1.0, prepared=prepared)

    def reduce_gradients(self, real: bool) -> int:
        """Number of minibatches in the gradient about to be applied (0 skips the step)."""
        return 1

    def collective(self) -> bool:
        """Whether learning runs collectives, so every step happens on every rank."""
        return False

    def learn(self) -> dict[str, Any]:
        if not self.config.learner_reuse_labels or self.config.epochs < 2:
            return self._learn()
        # A row index is meaningful only inside this finalized learner buffer.
        # Never keep future public outcomes for collection or a new update.
        self._play_label_cache: dict[Callable, np.ndarray] | None = {}
        try:
            return self._learn()
        finally:
            self._play_label_cache = None

    def _learn(self) -> dict[str, Any]:
        cfg = self.config
        phases = CollectStats()
        mark = self.learn_mark = _PhaseTimer(phases, self.device, cfg.profile_learn)
        stats, samples = self.learn_summary()
        self.microbatches = 0
        self.buffer.candidate_swaps = 0
        stats["learn_phase_seconds"] = phases.phase_seconds
        mark("values_and_gae")
        if samples == 0 and not self.collective():
            return stats
        # Loss terms and gradient norms stay on the device until one transfer per
        # minibatch, which also carries the finiteness check before the step.
        # Each value is the same FP32 number the per-term float() reads gave, and
        # the totals add them in the same order in double precision.
        keys = [key for key in self.STAT_KEYS
                if key not in ("actor_grad_norm", "encoder_grad_norm", "critic_grad_norm")]
        totals = {key: 0.0 for key in self.STAT_KEYS}
        count = steps = 0
        from train.history_gradients import ActorGradientClipper
        clip_actor = ActorGradientClipper(self.actor.parameters(), self.actor.stream.parameters())
        clip_graph = None
        fixed = getattr(self, "shared_reducer", None) is not None
        if cfg.learner_clip_graph:
            from train.history_clip_graph import GradientClipGraph
            clip_graph = GradientClipGraph(clip_actor, self.critic.parameters(), cfg.grad_clip,
                                           fixed_grads=fixed)
        adam_graph = None
        shared_adam = getattr(self, "shared_adam", None)
        if cfg.learner_adam_graph:
            from train.history_adam_graph import AdamStepGraph
            adam_graph = AdamStepGraph(self.actor_optimizer, self.critic_optimizer,
                                       fixed_grads=fixed or clip_graph is not None)
        for _ in range(cfg.epochs):
            prepared = None
            for rows, moments, following in self._batch_schedule(samples):
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)
                mark("minibatch_setup")
                terms = self.backward_minibatch(rows, moments, prepared=prepared)
                prepared = None
                if following is not None:
                    # Host packing can overlap queued backward kernels. The single
                    # upload is ordered on this stream. Both networks wait for step().
                    first = self.buffer.match_chunks(following, cfg.microbatch_matches,
                                                     cfg.microbatch_candidates)[0]
                    prepared = self._prepare_inputs(first)
                    mark("batch_and_upload")
                reduced = self.reduce_gradients(terms is not None)
                mark("gradient_reduce")
                if reduced == 0:
                    continue
                # Reuse the actor's tensor norms for encoder diagnostics; retain
                # their original order and the existing FP32 overflow guard.
                if clip_graph is not None:
                    actor, critic, encoder = clip_graph()
                else:
                    actor, encoder = clip_actor(cfg.grad_clip)
                    critic = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
                present = [key for key in keys if terms is not None and key in terms]
                # clip_grad_norm_ returns a CPU zero when a module has no gradient.
                host = torch.stack([value.detach().to(self.device, torch.float32) for value in
                                    (actor, critic, *encoder,
                                     *(terms[key] for key in present))]).tolist()
                actor, critic = host[0], host[1]
                if not (math.isfinite(actor) and math.isfinite(critic)):
                    raise FloatingPointError("non-finite gradient; stopping before the step")
                mark("norms_clip_and_stats")
                if adam_graph is None:
                    self.actor_optimizer.step()
                    self.critic_optimizer.step()
                elif shared_adam is not None:
                    shared_adam.step(adam_graph)
                else:
                    adam_graph.step()
                mark("optimizer")
                steps += 1
                if terms is None:
                    continue
                encoder_total = 0.0
                for value in host[2:2 + len(encoder)]:
                    encoder_total += value
                for key, value in zip(present, host[2 + len(encoder):]):
                    totals[key] += value
                totals["actor_grad_norm"] += actor
                totals["encoder_grad_norm"] += math.sqrt(encoder_total)
                totals["critic_grad_norm"] += critic
                count += 1
        # Every rank took the same optimizer steps; snapshot decisions use this count.
        if clip_graph is not None:
            stats["clip_graph_counts"] = {"replay": clip_graph.replays,
                                          "eager": steps - clip_graph.replays}
        if adam_graph is not None:
            stats["adam_graph_counts"] = {"replay": adam_graph.replays,
                                          "eager": steps - adam_graph.replays}
            if shared_adam is not None:
                stats["adam_graph_counts"]["eager"] -= shared_adam.received
                stats["adam_graph_counts"]["received"] = shared_adam.received
                stats["adam_graph_counts"]["shared"] = shared_adam.shared
        if self.learner_graphs is not None:
            stats["learner_graph_counts"] = dict(self.learner_graphs.counts)
            self.learner_graphs.counts.clear()
        stats["minibatches"] = steps
        stats["microbatches"] = self.microbatches
        if cfg.balance_candidates:
            stats["candidate_swaps"] = self.buffer.candidate_swaps
        if self.collective():
            stats["local_minibatches"] = count
        if count:
            for key in self.STAT_KEYS:
                stats[key] = totals[key] / count
        self.progress["samples"] += samples
        return stats

    def _ensure_behavior_probe(self):
        cfg = self.config
        if self.population.needs_probe_rebind(
            expected_decisions=cfg.population_behavior_probe_rows,
            expected_seed=cfg.population_behavior_probe_seed,
            expected_wild_usage=cfg.wild_usage,
        ):
            existing = self.population.behavior_probe
            existing_meta = self.population.behavior_probe_meta
            if probe_matches(existing, existing_meta, cfg.population_behavior_probe_rows,
                             cfg.population_behavior_probe_seed, cfg.wild_usage):
                frozen, meta = existing, existing_meta
            else:
                frozen, meta = build_behavior_probe(
                    self.population.resolve(0),
                    rows=cfg.population_behavior_probe_rows,
                    seed=cfg.population_behavior_probe_seed,
                    device=self.device,
                    wild_usage=cfg.wild_usage,
                )
            probe = decision_inputs_on_device(frozen, self.device)
            if self.population.archive:
                self.population.rebind_behavior_probe(probe, frozen_probe=frozen, meta=meta)
                self.population_event(dict(
                    event="behavior_probe_rebind",
                    archive_members=len(self.population.archive),
                    at_update=int(self.progress["updates"]),
                    **(meta or {}),
                ))
            else:
                self.population.set_behavior_probe(frozen, meta=meta)
                self.population_event(dict(
                    event="behavior_probe_init",
                    archive_members=0,
                    at_update=int(self.progress["updates"]),
                    **(meta or {}),
                ))
            self._probe_source_obj = self.population.behavior_probe
            self._probe_device_inputs = probe
            return probe

        if (
            self._probe_device_inputs is not None
            and self._probe_source_obj is self.population.behavior_probe
        ):
            return self._probe_device_inputs
        probe = decision_inputs_on_device(self.population.behavior_probe, self.device)
        self._probe_source_obj = self.population.behavior_probe
        self._probe_device_inputs = probe
        return probe

    def _snapshot_population(self, update: int | None = None) -> int:
        target_update = int(self.progress["updates"]) if update is None else int(update)
        cfg = self.config
        if (
            cfg.population_archive_filter == "thin"
            or cfg.population_archive_every <= 0
            or target_update % cfg.population_archive_every != 0
        ):
            return self.population.snapshot(target_update)
        probe = self._ensure_behavior_probe()
        vector = behavior_fingerprint(self.population.resolve(0), probe)
        return self.population.snapshot(
            target_update,
            behavior=vector,
            behavior_decisions=int(probe.decisions),
        )

    def update(self) -> dict[str, Any]:
        """Collect, learn, log one metrics line and advance the counters."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        # Profiling only adds synchronized timings and counters; it never changes
        # what is collected, so switching it between updates is safe.
        self.collector.profile = self.collection_profiled()
        # Allocator cache trim (allocator timing only). Points: after collect,
        # so learn (the phase with the highest device readings) starts from the
        # live set rather than on top of collection's freed variable-shape
        # blocks; after learn, so collection does not sit on the learner's
        # activation cache.
        trim = self.cuda_cache_trimmed()
        trims: dict[str, dict] = {}
        t0 = time.perf_counter()
        with self.torch_profile("collect"):
            collected = self.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        collection_cache = self.collector.cache_metrics()
        if trim:
            self.trim_cuda_cache("after_collect", trims)
        branch = self.play_branches() if self.collector.branch_sampler is not None else None
        stage_used = self.entropy_stage() if exploration.weighting(self.config) else None
        t1_learn = time.perf_counter()
        with self.torch_profile("learn"):
            stats = self.learn()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        if trim:
            self.trim_cuda_cache("after_learn", trims)
        cited = self.buffer.next_iteration()
        pruned = self.store.prune(cited)
        self.progress["updates"] += 1
        if self.config.critic_teaching and stats["minibatches"]:
            self.progress["teaching_updates"] += 1
        self.population.decisions.update(self.collector.policy_decisions)
        if (stats["minibatches"] and self.config.snapshot_updates
                and self.progress["updates"] % self.config.snapshot_updates == 0):
            identity = self._snapshot_population()
            self.population_event(dict(event="snapshot", **self.population.metadata[identity]))
        self.population.prune(self.collector.assignments)
        self.progress["decisions"] += collected.decisions
        self.progress["learner_rows"] += collected.learner_rows
        self.progress["rounds"] += collected.rounds
        self.progress["matches"] += collected.matches
        self.progress["elapsed_seconds"] = (self.prior_elapsed + time.monotonic()
                                            - self.started)
        line = {
            "update": self.progress["updates"], "decisions": self.progress["decisions"],
            "rounds": self.progress["rounds"], "matches": self.progress["matches"],
            "step_decisions": collected.decisions, "step_learner_rows": collected.learner_rows,
            "step_rounds": collected.rounds, "step_matches": collected.matches,
            "round_gain": collected.gain / collected.rounds if collected.rounds else None,
            "decisions_per_sec": collected.decisions / max(t1 - t0, 1e-9),
            "collect_seconds": t1 - t0, "learn_seconds": t2 - t1_learn,
            "learn_decisions_per_sec": stats["update_samples"] / max(t2 - t1_learn, 1e-9),
            "learn_exposures_per_sec": stats["update_samples"] * self.config.epochs / max(t2 - t1_learn, 1e-9),
            "learner_collect_decisions_per_sec": collected.learner_rows / max(t1 - t0, 1e-9),
            "mean_prefix": collected.mean_prefix, "max_prefix": collected.prefix_max,
            # Route A: what the private decoder reads (summaries + current round).
            "mean_effective_prefix": (collected.mean_effective_prefix
                                      if self.collector.round_summary else None),
            "max_effective_prefix": (collected.effective_prefix_max
                                     if self.collector.round_summary else None),
            "store_matches": len(self.store), "store_tokens": self.store.tokens,
            "pruned_matches": pruned, "carried_rows": len(self.buffer),
            "elapsed_seconds": self.progress["elapsed_seconds"],
            "population": self.population.metrics(),
            "policy_version_min": int(self.buffer.compact()["version"].min()) if len(self.buffer) else None,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0,
            "cache_bytes": self.collector.cache_metrics()["bytes"],
            "cache": self.collector.cache_metrics(),
            "collection_cache": collection_cache,
            "cache_transfers": self.collector.transfer_metrics(),
            "collection_phase_seconds": collected.phase_seconds,
            "collection_profile_synchronized": self.collector.profile,
            "collection_group_phase_seconds": collected.group_phase_seconds,
            "collection_policy_call_rows": {group: {str(size): count for size, count
                                                    in sorted(sizes.items())}
                                            for group, sizes in collected.policy_call_rows.items()},
            "collection_policy_batches": collected.policy_batches,
            "collection_steps": collected.steps,
            "rollout_batch_snapshot_policies": self.collector.batch_snapshot_policies,
            "rollout_trim_cuda_cache": trim,
            "cuda_trim": trims,
            "cuda_trim_seconds": sum(record["seconds"] for record in trims.values()),
            "snapshot_heads": self.collector.snapshot_head_metrics(),
            "cuda_allocated_bytes": torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else 0,
            "cuda_reserved_bytes": torch.cuda.memory_reserved(self.device) if self.device.type == "cuda" else 0,
            "cuda_inactive_split_peak_bytes": torch.cuda.memory_stats(self.device).get("inactive_split_bytes.all.peak", 0) if self.device.type == "cuda" else 0,
            "cuda_allocation_retries": torch.cuda.memory_stats(self.device).get("num_alloc_retries", 0) if self.device.type == "cuda" else 0,
            # Live reading: in-process code that flips the global flags shows here.
            "float32_precision": self.precision_record()["effective"],
        }
        line.update(stats)
        if branch is not None:
            line["branch"] = branch
        if exploration.weighting(self.config):
            line["entropy_stage"] = stage_used
        if self.config.solo_learner_share > 0:
            pop = self.population
            line["tables_assigned"] = pop.tables_assigned
            line["solo_learner_table_share"] = (pop.solo_tables / pop.tables_assigned
                                                if pop.tables_assigned else None)
            pop.tables_assigned = pop.solo_tables = 0
        if self.critic.config.critic_seat_identity:
            # Rows whose match the collector no longer knew (read as all-learner); expected 0.
            line["critic_seat_lookup_misses"] = self.collector.seat_lookup_misses
        if collected.candidate_stats:
            line["collection_candidate_stats"] = collected.candidate_stats
        self.extend_metrics(line)
        with self.metrics_path.open("a") as stream:
            stream.write(json.dumps(line) + "\n")
        return line

    def extend_metrics(self, line: dict[str, Any]) -> None:
        """Hook for subclasses to add fields to the metrics line before it is written."""

    # -- checkpoints ------------------------------------------------------------

    def payload(self) -> dict[str, Any]:
        self.progress["elapsed_seconds"] = (self.prior_elapsed + time.monotonic()
                                            - self.started)
        rng = rng_state(self.rng)
        rng["sampler"] = self.generator.get_state()
        rng["sampler_device"] = self.device.type
        payload = checkpoint_payload(
            self.actor, self.critic, lineage=self.lineage, seed=self.config.seed,
            optimizer={"actor": self.actor_optimizer.state_dict(),
                       "critic": self.critic_optimizer.state_dict()},
            config=config_dict(self.config), progress=dict(self.progress), rng=rng)
        payload.update(population=self.population.state_dict(), run_identity=self.run_identity,
                       resume_count=self.resume_count, source_changes=self.source_changes,
                       config_changes=self.config_changes,
                       float32_precision=self.precision_record())
        return payload

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else self.output / "latest.pt"
        save_history_checkpoint(path, self.payload())
        return path

    def save_periodic(self) -> None:
        """Only the writer rank calls this, at a completed update boundary."""
        numbered = self.output / f"update-{self.progress['updates']:06d}.pt"
        latest = self.save()
        if self.config.checkpoint_copy:
            copy_checkpoint(latest, numbered)
        else:
            self.save(numbered)

    def run(self) -> None:
        with periodic_checkpoints(self) as after_update:
            while self.progress["updates"] < self.config.updates and not self.stop_requested:
                line = self.update()
                print(json.dumps({k: line[k] for k in ("update", "decisions", "rounds",
                                                        "update_samples", "policy_loss",
                                                        "value_loss", "entropy",
                                                        "decisions_per_sec", "mean_prefix")}),
                      flush=True)
                after_update()
        self.save()

# ---- diagnostics ----------------------------------------------------------------

CPROFILE_ENV = "GUANZERO_CPROFILE_DIR"
TORCH_PROFILE_ENV = "GUANZERO_TORCH_PROFILE_DIR"
TORCH_PROFILE_UPDATES_ENV = "GUANZERO_TORCH_PROFILE_UPDATES"
CPROFILE_BUILTINS_ENV = "GUANZERO_CPROFILE_BUILTINS"

def run_profiled(trainer: "HistoryTrainer", rank: int = 0) -> None:
    """``trainer.run()``; with ``GUANZERO_CPROFILE_DIR`` set, under cProfile.

    Diagnostic only and off by default: the profile of this process's main
    thread is written to ``<dir>/rank-<rank>.prof`` (``pstats`` format) when
    ``run`` returns, including after a SIGTERM/SIGINT stop request, or raises.
    It changes nothing that is trained or sampled, but the profiler's per-call
    overhead makes the run's timings unusable for throughput comparisons.

    C functions are not entries by default: their time counts in the calling
    Python function's own time. Under Python 3.12 recording them
    (``GUANZERO_CPROFILE_BUILTINS=1``) drops every enclosing frame of some
    torch C calls (``torch.save``'s zip writer, calls inside collection) from
    the call tree, so ``run``/``update``/``collect`` would be missing.
    """
    directory = os.environ.get(CPROFILE_ENV)
    if not directory:
        trainer.run()
        return
    import cProfile
    path = Path(directory) / f"rank-{rank}.prof"
    path.parent.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile(builtins=os.environ.get(CPROFILE_BUILTINS_ENV) == "1")
    profiler.enable()
    try:
        trainer.run()
    finally:
        profiler.disable()
        profiler.dump_stats(str(path))

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    trainer = HistoryTrainer(config, args.output, device=args.device, resume=args.resume,
                             allow_source_change=args.allow_source_change,
                             allow_engine_change=args.allow_engine_change,
                             resume_overrides=parse_resume_overrides(args.resume_set))
    def stop(signum, frame):
        trainer.stop_requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run_profiled(trainer)
    return 0

if __name__ == "__main__":
    sys.exit(main())
