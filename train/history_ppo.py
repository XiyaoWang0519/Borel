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

import copy
import gc
import json
from pathlib import Path
import signal
import sys
import time
from typing import Any
import uuid

import gd
import torch

from train import history_exploration as exploration
from train import history_reporting as reporting
from train import history_runtime as runtime
from train.ckpt import copy_checkpoint
from train.common.buffer import MatchEventStore, SequenceRolloutBuffer
from train.history_branch import run_branches
from train.history_checkpoint_writer import periodic_checkpoints
from train.history_config import (HistoryPPOConfig, build_parser, config_from_args,
                                  parse_resume_overrides, parse_training_args, warn_ignored_resume_args)
from train.history_learner import HistoryLearner
from train.actor.checkpoint import STAGE, save_history_checkpoint
from train.history_model import fresh_player
from train.history_population import HistoryPopulation
from train.population.probe import (behavior_fingerprint, build_behavior_probe,
                                    decision_inputs_on_device, probe_matches)
from train.history_profiling import profile_phase, run_profiled
from train.history_resume import (load_resume, restore_training_state, resume_changes,
                                  run_identity, training_payload)
from train.history_rollout import HistoryCollector
from train.history_transfers import configure_float32_precision, float32_precision_record

# Existing run kits, benchmarks and checkpoint utilities import these from this entry point.
from train.common.buffer import EXCHANGE_PHASES as EXCHANGE_PHASES
from train.common.segments import segment_entropy as segment_entropy
from train.history_config import (REWARD_SEMANTICS, RESUME_OVERRIDES, config_dict,  # noqa: F401
                                  optional_bool, reward_semantics)
from train.history_learner import borel2_stat_keys as borel2_stat_keys
from train.history_losses import PreparedInputs as _PreparedInputs, branch_learning as branch_learning  # noqa: F401
from train.history_optimizer import (_move_optimizer_steps_to_cpu, _own_optimizer_state,  # noqa: F401
                                     _restore_adam, load_extended_optimizers)
from train.history_profiling import (CPROFILE_BUILTINS_ENV, CPROFILE_ENV, TORCH_PROFILE_ENV,  # noqa: F401
                                     TORCH_PROFILE_UPDATES_ENV)
from train.history_transfers import runtime_settings as runtime_settings

RANK_ENV_STRIDE = 10_000_000


def environment_seed(seed: int, updates: int, rank: int = 0) -> int:
    """Keep fresh deals and give each positive (update, rank) its own VecEnv seed."""
    if updates == 0:
        return seed + RANK_ENV_STRIDE * rank
    # Legacy offsets (1000 * updates + RANK_ENV_STRIDE * rank) were all even.
    # Use odd offsets with separate fields so no rank can cancel an update,
    # including across a change of world size or a resume from an old checkpoint.
    if not 0 <= rank < 2**16 or not 0 < updates < 2**47:
        raise ValueError("environment seed requires a 16-bit rank and a 47-bit update")
    return (seed + 2 * ((updates << 16) | rank) + 1) % 2**64


class HistoryTrainer(HistoryLearner):
    """Own one training session and its collect, learn and checkpoint boundaries."""

    def __init__(self, config: HistoryPPOConfig, output: str | Path, device: str = "cpu",
                 resume: str | Path | None = None, allow_source_change: bool = False,
                 resume_overrides: dict[str, Any] | None = None,
                 allow_engine_change: bool = False) -> None:
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if resume is None:
            if config.torch_threads:
                torch.set_num_threads(config.torch_threads)
            state = None
            actor, critic = fresh_player(config.policy_config(), config.seed)
            saved_lineage = None
        else:
            state = load_resume(resume, config.updates, resume_overrides)
            config, actor, critic = state.config, state.actor, state.critic
            saved_lineage = str(state.payload["lineage"])

        self.lineage = self._resolve_lineage(config.seed, saved_lineage)
        configure_float32_precision(config.tf32)
        self.float32_precision = float32_precision_record(config.tf32, target)
        print(json.dumps({"float32_precision": self.float32_precision}), flush=True)
        self.run_identity = run_identity()
        self.source_changes: list[dict[str, Any]] = []
        self.config_changes: list[dict[str, Any]] = []
        if state is not None:
            self.source_changes, self.config_changes = resume_changes(
                state, self.run_identity, allow_source_change=allow_source_change,
                allow_engine_change=allow_engine_change)

        super().__init__(config, target, actor, critic)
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
        self.resume_count = int(state.payload.get("resume_count", 0)) + 1 if state else 0
        if state is not None:
            restore_training_state(self, state)
        elif config.aux_heads:
            self.progress["aux_start_update"] = 0
        if config.critic_teaching:
            # Older checkpoints used collection iterations for the ramp.
            self.progress.setdefault("teaching_updates",
                                     self.progress["updates"] if self.progress["samples"] else 0)
        if config.branch_points and "branch_start_update" not in self.progress:
            self.progress["branch_start_update"] = int(self.progress["updates"])
        resumed = state is not None
        if resumed:
            # Release CPU mappings before allocating fresh environments and caches.
            del state
            gc.collect()
        self.session_first_update = int(self.progress["updates"])
        env_seed = environment_seed(config.seed, self.session_first_update, getattr(self, "rank", 0))
        self.env = gd.VecEnv(num_envs=config.num_envs, num_threads=config.num_threads,
                             seed=env_seed,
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
                                   at_update=self.session_first_update, env_seed=env_seed,
                                   discarded_partial_trajectories=resumed,
                                   source_change=resumed and bool(self.source_changes)
                                   and self.source_changes[-1]["at_update"] == self.progress["updates"],
                                   cache="ephemeral; rebuilt from raw public histories" if config.rollout_kv_cache
                                         else "none; raw public histories restart with environments"))
        self.write_manifest()

    def make_collector(self) -> HistoryCollector:
        return runtime.make_collector(self)

    def cuda_cache_trimmed(self) -> bool:
        """Trim the allocator cache (explicit, or with merged snapshot inference)."""
        if self.config.rollout_trim_cuda_cache is None:
            return self.config.batch_snapshot_policies
        return bool(self.config.rollout_trim_cuda_cache)

    def trim_cuda_cache(self, point: str, trims: dict[str, dict]) -> None:
        runtime.trim_cuda_cache(self.device, self.config.rollout_adaptive_trim, point, trims)

    def torch_profile(self, phase: str):
        return profile_phase(phase, update=int(self.progress["updates"]),
                             first_update=self.session_first_update,
                             rank=getattr(self, "rank", 0), device=self.device)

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
        return float32_precision_record(self.config.tf32, self.device)

    # -- manifest ---------------------------------------------------------------

    def write_manifest(self, *, distributed: dict[str, Any] | None = None) -> None:
        manifest = reporting.run_manifest(self, distributed=distributed)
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
        self.population.step_snapshot_seat_matches = 0
        if self.collector.branch_sampler is not None:
            self.collector.branch_sampler.start(self.progress["updates"], getattr(self, "rank", 0))
        with self.collector.frozen_weights():
            return self.collector.collect(self.config.steps_per_update,
                                          version=self.progress["updates"])

    def identity_update(self, identity: int) -> int:
        """The update a resident snapshot was taken at (critic seat input)."""
        return int(self.population.metadata[int(identity)]["update"])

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
        line = reporting.update_metrics(
            self, collected, stats, collect_seconds=t1 - t0, learn_seconds=t2 - t1_learn,
            pruned=pruned, collection_cache=collection_cache, trim=trim, trims=trims,
            branch=branch, stage_used=stage_used)
        line["step_snapshot_decisions"] = sum(
            n for identity, n in self.collector.policy_decisions.items() if identity != 0)
        line["step_snapshot_seat_matches"] = self.population.step_snapshot_seat_matches
        if self.config.solo_learner_share > 0:
            self.population.tables_assigned = self.population.solo_tables = 0
        self.extend_metrics(line)
        # Older checkpoints contain only the writer's participation counts.
        # Start global totals at that boundary, even when the world size changes.
        line["global_snapshot_counts_since_update"] = self.progress.setdefault(
            "global_snapshot_counts_since_update", self.session_first_update)
        for name in ("snapshot_decisions", "snapshot_seat_matches"):
            step = line.setdefault(f"global_step_{name}", line[f"step_{name}"])
            key = f"global_{name}"
            self.progress[key] = line[key] = self.progress.get(key, 0) + step
        self.progress["global_snapshot_counts_through_update"] = self.progress["updates"]
        with self.metrics_path.open("a") as stream:
            stream.write(json.dumps(line) + "\n")
        return line

    def extend_metrics(self, line: dict[str, Any]) -> None:
        """Hook for subclasses to add fields to the metrics line before it is written."""

    # -- checkpoints ------------------------------------------------------------

    def payload(self) -> dict[str, Any]:
        self.progress["elapsed_seconds"] = (self.prior_elapsed + time.monotonic()
                                            - self.started)
        return training_payload(self)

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


def main(argv: list[str] | None = None) -> int:
    args = parse_training_args(build_parser(), argv)
    config = config_from_args(args)
    trainer = HistoryTrainer(config, args.output, device=args.device, resume=args.resume,
                             allow_source_change=args.allow_source_change,
                             allow_engine_change=args.allow_engine_change,
                             resume_overrides=parse_resume_overrides(args.resume_set))
    warn_ignored_resume_args(args, trainer.config)

    def stop(signum, frame):
        trainer.stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run_profiled(trainer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
