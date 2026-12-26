"""Own-lineage Transformer snapshots, sampled once per match.

Recent snapshots are eligible for new matches. With an archive
(``archive_every`` > 0), snapshots taken at a multiple of ``archive_every``
updates are considered for the historical archive:
- ``archive_filter="thin"`` (default) keeps the historical thinning bit-identical:
  every second snapshot is dropped (newest kept) when exceeding ``archive_size``.
- ``archive_filter="strength_behavior"`` admits by mean total-variation distance on a
  fixed behavior probe, replaces near-duplicates with newer snapshots, and drops
  the oldest member when full.
- ``archive_filter="nearest_pair"`` preserves long-horizon behavioral diversity by
  merging/evicting the older member of the closest behavioral pair when full.

All three apply a positive ``archive_max_age_updates`` at archive admission,
before the capacity rule. This does not expire recent or match-pinned seats.

A snapshot seat draws from the archive with probability ``archive_share``.
Without an archive the sampler and its random stream are unchanged. Other
snapshots stay resident until their last pinned match ends. The checkpoint embeds
all resident weights; resume restarts environments and drops assignments, but
restores the pool/RNG.
"""
from __future__ import annotations

from collections import Counter
import copy
from typing import Any

import numpy as np
import torch

from train.common.inputs import DecisionInputs
from train.config.options import (
    ARCHIVE_FILTERS,
    DEFAULT_BEHAVIOR_PROBE_ROWS as DEFAULT_BEHAVIOR_PROBE_ROWS,
    DEFAULT_BEHAVIOR_PROBE_SEED as DEFAULT_BEHAVIOR_PROBE_SEED,
)
from train.history_model import HistoryActor
from train.population.archive import mean_behavior_tv as mean_behavior_tv, pair_distances, select_archive
from train.population.checkpoint import (
    population_config_from_state as population_config_from_state,
    population_state,
    restore_population,
)
from train.population.probe import (
    HOUSE_ACTION_SET as HOUSE_ACTION_SET,
    behavior_fingerprint,
    build_behavior_probe as build_behavior_probe,
    decision_inputs_on_device as decision_inputs_on_device,
    deserialize_decision_inputs as deserialize_decision_inputs,
    freeze_decision_inputs,
    probe_matches as probe_matches,
    serialize_decision_inputs as serialize_decision_inputs,
    usable_probe,
)
from train.population.weights import copy_actor, snapshot_weights, weights_digest


class HistoryPopulation:
    def __init__(
        self,
        actor: HistoryActor,
        lineage: str,
        seed: int,
        recent: int = 4,
        snapshot_probability: float = 0.5,
        archive_every: int = 0,
        archive_size: int = 16,
        archive_share: float = 0.5,
        archive_filter: str = "thin",
        archive_min_tv: float = 0.05,
        archive_max_age_updates: int = 0,
        snapshot_device: str | torch.device | None = None,
    ) -> None:
        if recent < 1 or not 0 <= snapshot_probability <= 1:
            raise ValueError("positive pool size and probability in [0, 1] required")
        if archive_every < 0 or archive_size < 1 or not 0 <= archive_share <= 1:
            raise ValueError("archive cadence >= 0, size >= 1, share in [0, 1] required")
        if archive_filter not in ARCHIVE_FILTERS:
            raise ValueError(f"archive_filter must be one of {ARCHIVE_FILTERS}")
        if not np.isfinite(archive_min_tv) or not 0 <= archive_min_tv <= 1:
            raise ValueError("archive_min_tv must be finite and in [0, 1]")
        if archive_max_age_updates < 0:
            raise ValueError("archive_max_age_updates must be non-negative")
        self.actor, self.lineage = actor, lineage
        # Where frozen snapshots live. ``None``: the learner's device (deep copies).
        # The trainer passes ``"cpu"`` when every snapshot forward of the rollout
        # runs from the collector's stacked copy (``SnapshotHeads``); then nothing
        # here needs to hold a second copy of each snapshot on the GPU.
        self.snapshot_device = torch.device(snapshot_device) if snapshot_device is not None else None
        self.recent, self.probability = recent, snapshot_probability
        self.archive_every, self.archive_size = archive_every, archive_size
        self.archive_share = archive_share
        self.archive_filter = archive_filter
        self.archive_min_tv = float(archive_min_tv)
        self.archive_max_age_updates = int(archive_max_age_updates)
        # Exploration schedule (train/history_exploration.py): share of new tables with
        # one learner seat and three snapshots. A run setting, not population state:
        # the trainer sets it from its config; 0 draws nothing extra.
        self.solo_share = 0.0
        self.tables_assigned = 0    # tables assigned since the counters were last read
        self.solo_tables = 0        # of those, tables with exactly one learner seat
        self.step_snapshot_seat_matches = 0
        self.archive: list[int] = []
        self.behaviors: dict[int, np.ndarray] = {}
        self.behavior_decisions: int = 0
        self.behavior_probe: DecisionInputs | None = None
        self.behavior_probe_meta: dict[str, Any] | None = None
        self.rng = np.random.default_rng(seed)
        self.models: dict[int, HistoryActor] = {}
        self.metadata: dict[int, dict[str, Any]] = {}
        self.next_id = 1
        self.seat_matches: Counter = Counter()
        self.decisions: Counter = Counter()
        self.archive_rejects: int = 0
        self.archive_replacements: int = 0
        self.archive_age_evictions: int = 0

    def snapshot(
        self,
        update: int,
        behavior: np.ndarray | None = None,
        behavior_decisions: int | None = None,
    ) -> int:
        """Stage archive selection and weights before publishing a new identity."""
        identity = self.next_id
        archive_due = self.archive_every and update % self.archive_every == 0
        selection = None
        if archive_due:
            updates = {i: int(self.metadata[i]["update"]) for i in self.archive}
            updates[identity] = int(update)
            selection = select_archive(
                self.archive, self.behaviors, self.behavior_decisions,
                updates=updates, candidate=identity, behavior=behavior, behavior_decisions=behavior_decisions,
                mode=self.archive_filter, capacity=self.archive_size, max_age=self.archive_max_age_updates,
                min_tv=self.archive_min_tv,
            )

        model = copy_actor(self.actor, self.snapshot_device)
        digest = weights_digest(snapshot_weights(model))
        self.models[identity] = model
        self.metadata[identity] = dict(identity=identity, lineage=self.lineage, update=update, sha256=digest)
        self.next_id += 1
        if selection is not None:
            self.archive = selection.members
            self.behaviors = selection.behaviors
            self.behavior_decisions = selection.decisions
            self.archive_rejects += selection.rejects
            self.archive_replacements += selection.replacements
            self.archive_age_evictions += selection.age_evictions
        return identity

    def set_behavior_probe(
        self,
        frozen_probe: DecisionInputs,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if frozen_probe.decisions < 1:
            raise ValueError("behavior probe needs a positive decision count")
        probe = freeze_decision_inputs(frozen_probe)
        probe_meta = copy.deepcopy(meta)
        self.behavior_probe, self.behavior_probe_meta = probe, probe_meta

    def rebind_behavior_probe(
        self,
        inputs: DecisionInputs,
        *,
        frozen_probe: DecisionInputs | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Recompute archive fingerprints on a new frozen probe atomically."""
        if self.archive_filter not in ("strength_behavior", "nearest_pair"):
            raise ValueError("rebind_behavior_probe requires strength_behavior or nearest_pair")
        decisions = int(inputs.decisions)
        if decisions < 1:
            raise ValueError("behavior probe needs a positive decision count")
        rebound = {identity: self.fingerprint(identity, inputs) for identity in self.archive}
        self.set_behavior_probe(frozen_probe if frozen_probe is not None else inputs, meta)
        self.behaviors = rebound
        self.behavior_decisions = decisions

    def fingerprint(self, identity: int, inputs: DecisionInputs) -> np.ndarray:
        """``behavior_fingerprint`` of a resident snapshot, on the probe's device.
        A snapshot kept elsewhere (``snapshot_device``) is copied there for this
        call only, so the fingerprint is what it was with on-device snapshots."""
        model = self.resolve(identity)
        device = inputs.obs.device
        if next(model.parameters()).device == device:
            return behavior_fingerprint(model, inputs)
        visitor = copy_actor(model, device)
        try:
            return behavior_fingerprint(visitor, inputs)
        finally:
            del visitor

    def needs_probe_rebind(
        self,
        expected_decisions: int | None = None,
        expected_seed: int | None = None,
        expected_wild_usage: str | None = None,
    ) -> bool:
        return self.archive_filter != "thin" and not usable_probe(
            self.archive, self.behaviors, self.behavior_decisions,
            self.behavior_probe, self.behavior_probe_meta,
            expected_decisions, expected_seed, expected_wild_usage,
        )

    def config(self) -> dict:
        return dict(
            recent=self.recent,
            probability=self.probability,
            archive_every=self.archive_every,
            archive_size=self.archive_size,
            archive_share=self.archive_share,
            archive_filter=self.archive_filter,
            archive_min_tv=self.archive_min_tv,
            archive_max_age_updates=self.archive_max_age_updates,
        )

    def assignment(self, env: int, match: int) -> list[int]:
        # One guaranteed learner seat. The other seats independently sample a
        # recent snapshot, permitting both historical partners and opponents.
        seats = np.zeros(4, np.int64)
        eligible = sorted(self.models)[-self.recent:]
        if eligible:
            anchor = int(self.rng.integers(4))
            solo = self.solo_share > 0 and self.rng.random() < self.solo_share
            for seat in range(4):
                if seat != anchor and (solo or self.rng.random() < self.probability):
                    pool = eligible
                    if self.archive and self.rng.random() < self.archive_share:
                        pool = self.archive
                    seats[seat] = self.rng.choice(pool)
        self.seat_matches.update(seats.tolist())
        self.tables_assigned += 1
        learners = int((seats == 0).sum())
        self.solo_tables += int(learners == 1)
        self.step_snapshot_seat_matches += 4 - learners
        return seats.tolist()

    def resolve(self, identity: int) -> HistoryActor:
        if identity == 0:
            return self.actor
        if identity not in self.models:
            raise ValueError(f"unknown Transformer snapshot {identity}")
        return self.models[identity]

    def prune(self, assignments) -> None:
        pinned = {int(i) for seats in assignments.values() for i in seats}
        archive_set = set(self.archive)
        keep = pinned | set(sorted(self.models)[-self.recent:]) | archive_set
        for identity in list(self.models):
            if identity not in keep:
                del self.models[identity]
                del self.metadata[identity]
        for identity in list(self.behaviors):
            if identity not in keep:
                del self.behaviors[identity]

    def state_dict(self) -> dict:
        return population_state(self)

    def load_state_dict(self, state: dict) -> None:
        restore_population(self, state, adapt=False)

    def adopt_state_dict(
        self,
        state: dict,
        *,
        current_update: int | None = None,
        expected_probe_rows: int | None = None,
        expected_probe_seed: int | None = None,
        expected_wild_usage: str | None = None,
    ) -> None:
        """Load a checkpoint population under ``self.config()``, adapting archive and probe."""
        restore_population(
            self, state, adapt=True, current_update=current_update,
            expected_probe_rows=expected_probe_rows, expected_probe_seed=expected_probe_seed,
            expected_wild_usage=expected_wild_usage,
        )

    def archive_diversity_stats(self) -> dict[str, float | int | str]:
        updates = [int(self.metadata[i]["update"]) for i in self.archive]
        age_span = (max(updates) - min(updates)) if len(updates) >= 2 else 0
        min_pair_tv = 0.0
        mean_pair_tv = 0.0
        if (
            self.archive_filter != "thin"
            and len(self.archive) >= 2
            and self.behavior_decisions >= 1
            and all(i in self.behaviors for i in self.archive)
        ):
            pair_tvs = pair_distances(self.archive, self.behaviors, self.behavior_decisions)
            min_pair_tv = float(min(pair_tvs))
            mean_pair_tv = float(sum(pair_tvs) / len(pair_tvs))
        return {
            "archive_filter": self.archive_filter,
            "archive_min_tv": self.archive_min_tv,
            "archive_max_age_updates": self.archive_max_age_updates,
            "archive_rejects": self.archive_rejects,
            "archive_replacements": self.archive_replacements,
            "archive_age_evictions": self.archive_age_evictions,
            "archive_min_pair_tv": min_pair_tv,
            "archive_mean_pair_tv": mean_pair_tv,
            "archive_age_span": age_span,
        }

    def metrics(self) -> dict:
        # The full per-identity counters grow with every snapshot ever taken
        # (740 KB per line at u53810); they stay in state_dict. Per-update
        # metrics carry the learner, resident snapshots and the totals.
        resident = {0, *self.models}
        return {
            "resident_snapshots": len(self.models),
            "eligible_snapshots": sorted(self.models)[-self.recent:],
            "archive": [self.metadata[i]["update"] for i in self.archive],
            "seat_matches": {i: self.seat_matches[i] for i in sorted(resident)},
            "decisions": {i: self.decisions[i] for i in sorted(resident)},
            "snapshot_seat_matches": sum(self.seat_matches.values()) - self.seat_matches[0],
            "snapshot_decisions": sum(self.decisions.values()) - self.decisions[0],
            **self.archive_diversity_stats(),
        }
