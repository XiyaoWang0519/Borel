"""Read and write the history training state across an update boundary.

The checkpoint stays on the CPU while its configuration and identities are
checked. Restore only durable state. Tables, assignments and caches restart
in the trainer after the mapped checkpoint has been released.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

import torch

from infra.history_artifacts import engine_compatible, engine_digest, source_identity
from train.ckpt import load_checkpoint, restore_rng, rng_state
from train.common.critic import HistoryCritic
from train.history_config import RESUME_OVERRIDES, HistoryPPOConfig, config_dict
from train.actor.checkpoint import (
    checkpoint_payload, extend_actor, load_history_checkpoint_payload, with_negative_slope,
)
from train.history_model import HistoryActor
from train.history_optimizer import restore_optimizers
from train.population.checkpoint import population_config_from_state
from train.public_history import TOKEN_SCHEMA_VERSION

if TYPE_CHECKING:
    from train.history_ppo import HistoryTrainer


@dataclass
class ResumeState:
    """Temporary ownership of the checkpoint until the trainer takes its own copies."""

    actor: HistoryActor
    critic: HistoryCritic
    payload: dict[str, Any]
    saved_config: HistoryPPOConfig
    config: HistoryPPOConfig
    extended: bool


def load_resume(path: str | Path, updates: int,
                resume_overrides: dict[str, Any] | None) -> ResumeState:
    # CPU first: the payload (population snapshots, optimizer state) is read
    # onto the CPU, memory-mapped when possible; only the learner's actor,
    # critic and optimizer moments move to the training device later.
    payload = load_checkpoint(path, "cpu")
    if payload.get("averaged_from"):
        raise ValueError("an averaged checkpoint (train.checkpoint_average) is for "
                         "evaluation only and cannot be resumed")
    # Legacy exports dropped only the population. Keep their normal resume
    # checks when both training states are present.
    if "slim_copy_of_sha256" in payload and (not payload.get("optimizer") or not payload.get("rng")):
        raise ValueError("a slim checkpoint is for evaluation only. Resume from the full checkpoint")
    actor, critic, payload = load_history_checkpoint_payload(payload, "cpu")
    saved_config = HistoryPPOConfig.from_payload(payload["config"], updates=updates)
    overrides = dict(resume_overrides or {})
    unknown = set(overrides) - RESUME_OVERRIDES
    if unknown:
        raise ValueError(f"resume cannot change {sorted(unknown)}")
    config = HistoryPPOConfig.from_payload(payload["config"], updates=updates, **overrides)
    if config.torch_threads:
        torch.set_num_threads(config.torch_threads)
    if actor.config.negative_slope != config.negative_slope:
        # Same weights, different hidden-unit slope (recorded in config_changes).
        actor, critic = with_negative_slope(actor, critic, config.negative_slope)
    architecture = config.policy_config()
    extended = actor.config != architecture
    if extended:
        # Only auxiliary heads may be added on resume (extend_actor checks).
        actor = extend_actor(actor, architecture)
        # The critic's architecture does not depend on the heads; it keeps
        # its weights and takes the shared config the checkpoint requires.
        critic.config = actor.config
    return ResumeState(actor, critic, payload, saved_config, config, extended)


def run_identity() -> dict[str, Any]:
    return dict(engine_digest=engine_digest(), source=source_identity(),
                token_schema=TOKEN_SCHEMA_VERSION)


def resume_changes(state: ResumeState, identity: dict[str, Any], *,
                   allow_source_change: bool, allow_engine_change: bool
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check lineage compatibility before moving any model to the learner device."""
    payload, saved_config, config = state.payload, state.saved_config, state.config
    # A lineage may continue under newer trainer source only on request, and
    # only with the same token schema; the change is recorded. A changed
    # engine needs its own, separate request (``allow_engine_change``, which
    # includes the source change): the caller vouches that game dynamics
    # are the same, for example after a comment edit.
    source_changes = list(payload.get("source_changes", []))
    if payload.get("run_identity") != identity:
        saved = payload.get("run_identity") or {}
        same_engine = engine_compatible(saved)
        if not ((allow_source_change or allow_engine_change)
                and (same_engine or allow_engine_change)
                and saved.get("token_schema") == identity["token_schema"]):
            raise ValueError("resume source/engine/token identity mismatch")
        source_changes.append(dict(
            at_update=int(payload["progress"]["updates"]),
            engine_changed=not same_engine,
            previous_engine_digest=saved.get("engine_digest"),
            engine_digest=identity["engine_digest"],
            previous_source_sha256=saved.get("source", {}).get("source_sha256"),
            previous_revision=saved.get("source", {}).get("revision"),
            source_sha256=identity["source"]["source_sha256"],
            revision=identity["source"]["revision"]))
    # Resume may change how the batch is laid out over processes (and, on
    # request, the snapshot cadence); every change is recorded in the lineage.
    config_changes = list(payload.get("config_changes", []))
    changed = {k: [getattr(saved_config, k), getattr(config, k)]
               for k in sorted(RESUME_OVERRIDES)
               if getattr(saved_config, k) != getattr(config, k)}
    if changed:
        config_changes.append(dict(at_update=int(payload["progress"]["updates"]), changes=changed))
    return source_changes, config_changes


def _restore_population(trainer: HistoryTrainer, state: ResumeState) -> None:
    payload, saved_config, config = state.payload, state.saved_config, state.config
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
        if saved_schedule == trainer.population.config() and probe_unchanged:
            trainer.population.load_state_dict(saved_pop)
            trainer.population.prune({})  # resumed environments discard old assignments
        else:
            trainer.population.adopt_state_dict(
                saved_pop,
                current_update=int(trainer.progress["updates"]),
                expected_probe_rows=config.population_behavior_probe_rows,
                expected_probe_seed=config.population_behavior_probe_seed,
                expected_wild_usage=config.wild_usage,
            )
            trainer.population.prune({})
            trainer.population_event(dict(
                event="population_schedule_change",
                previous=saved_schedule,
                new=trainer.population.config(),
                retained_snapshots=len(trainer.population.models),
                retained_archive=len(trainer.population.archive),
                at_update=int(trainer.progress["updates"]),
            ))
    elif config.snapshot_updates:
        raise ValueError("population-enabled resume requires saved population state")


def _check_snapshot_coverage(progress: dict, source_changes: list[dict]) -> None:
    """Old writers can copy global counts unchanged while advancing the update."""
    fields = ("global_snapshot_counts_since_update", "global_snapshot_decisions",
              "global_snapshot_seat_matches", "global_snapshot_counts_through_update")
    if not any(key in progress for key in fields):
        return
    update = progress["updates"]
    if all(type(progress.get(k)) is int and progress[k] >= 0 for k in fields[:3]):
        start = progress["global_snapshot_counts_since_update"]
        through = progress.get("global_snapshot_counts_through_update")
        # Unmarked totals can be trusted within one uninterrupted source.
        if "global_snapshot_counts_through_update" not in progress:
            if not any(start < change["at_update"] < update for change in source_changes):
                through = update
        if start <= update and type(through) is int and through == update:
            return
    for key in fields:
        progress.pop(key, None)
    warnings.warn(f"Snapshot totals may be incomplete. Restarting global snapshot counts after update {update}.",
                  RuntimeWarning, stacklevel=2)


def restore_training_state(trainer: HistoryTrainer, state: ResumeState) -> None:
    """Restore moments, counters and population before resetting both RNGs."""
    payload, config = state.payload, state.config
    restore_optimizers(trainer, payload, extended=state.extended)
    trainer.progress.update(payload["progress"])
    _check_snapshot_coverage(trainer.progress, payload.get("source_changes", []))
    if state.extended or (config.aux_heads and "aux_start_update" not in trainer.progress):
        trainer.progress["aux_start_update"] = int(trainer.progress["updates"])
    # Retired observation-mask warmup bookkeeping (masked actors always mask).
    trainer.progress.pop("obs_mask_start_update", None)
    trainer.progress.pop("obs_mask_initial_prob", None)
    rng = payload["rng"]
    if rng.get("sampler_device", "cpu") != trainer.device.type:
        raise ValueError("resume requires the same sampler device type")
    _restore_population(trainer, state)
    restore_rng(rng, trainer.rng)
    trainer.generator.set_state(rng["sampler"].cpu())


def training_payload(trainer: HistoryTrainer) -> dict[str, Any]:
    """Keep the on-disk model, optimizer and sampler schema in one place."""
    rng = rng_state(trainer.rng)
    rng["sampler"] = trainer.generator.get_state()
    rng["sampler_device"] = trainer.device.type
    payload = checkpoint_payload(
        trainer.actor, trainer.critic, lineage=trainer.lineage, seed=trainer.config.seed,
        optimizer={"actor": trainer.actor_optimizer.state_dict(),
                   "critic": trainer.critic_optimizer.state_dict()},
        config=config_dict(trainer.config), progress=dict(trainer.progress), rng=rng)
    payload.update(population=trainer.population.state_dict(), run_identity=trainer.run_identity,
                   resume_count=trainer.resume_count, source_changes=trainer.source_changes,
                   config_changes=trainer.config_changes,
                   float32_precision=trainer.precision_record())
    return payload
