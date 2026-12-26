"""Population checkpoint records. Preserve snapshot order, RNG and probe compatibility."""
from __future__ import annotations

from collections import Counter
import copy
from typing import Any, TYPE_CHECKING

import numpy as np

from train.population.archive import adapt_archive
from train.population.probe import deserialize_decision_inputs, serialize_decision_inputs, usable_probe
from train.population.weights import copy_actor, snapshot_weights, weights_digest

if TYPE_CHECKING:
    from train.history_model import HistoryActor
    from train.history_population import HistoryPopulation


def population_config_from_state(state: dict) -> dict:
    return dict(
        recent=state["recent"],
        probability=state["probability"],
        archive_every=state.get("archive_every", 0),
        archive_size=state.get("archive_size", 16),
        archive_share=state.get("archive_share", 0.5),
        archive_filter=state.get("archive_filter", "thin"),
        archive_min_tv=float(state.get("archive_min_tv", 0.05)),
        archive_max_age_updates=int(state.get("archive_max_age_updates", 0)),
    )


def population_state(pool: HistoryPopulation) -> dict:
    return dict(
        lineage=pool.lineage,
        **pool.config(),
        archive=list(pool.archive),
        behavior_decisions=pool.behavior_decisions,
        behaviors={i: v.copy() for i, v in pool.behaviors.items()},
        behavior_probe=(
            serialize_decision_inputs(pool.behavior_probe)
            if pool.behavior_probe is not None
            else None
        ),
        behavior_probe_meta=(
            copy.deepcopy(pool.behavior_probe_meta)
            if pool.behavior_probe_meta is not None
            else None
        ),
        archive_rejects=pool.archive_rejects,
        archive_replacements=pool.archive_replacements,
        archive_age_evictions=pool.archive_age_evictions,
        next_id=pool.next_id,
        rng=pool.rng.bit_generator.state,
        seat_matches=dict(pool.seat_matches),
        decisions=dict(pool.decisions),
        snapshots={
            i: dict(
                metadata=dict(pool.metadata[i]),
                model={
                    k: v.detach().cpu().clone()
                    for k, v in snapshot_weights(model).items()
                },
            )
            for i, model in pool.models.items()
        },
    )


def _read_snapshots(
    pool: HistoryPopulation, state: dict,
) -> tuple[dict[int, HistoryActor], dict[int, dict[str, Any]], list[int], int]:
    models: dict[int, HistoryActor] = {}
    metadata: dict[int, dict[str, Any]] = {}
    for identity, record in state["snapshots"].items():
        meta = record["metadata"]
        if (
            meta["identity"] != identity
            or meta["lineage"] != pool.lineage
            or weights_digest(record["model"]) != meta["sha256"]
        ):
            raise ValueError("population snapshot identity/digest mismatch")
        model = copy_actor(pool.actor, pool.snapshot_device)
        # A snapshot saved before auxiliary heads were added lacks their
        # weights; snapshots only act, so those heads keep the copied values.
        missing, unexpected = model.load_state_dict(record["model"], strict=False)
        if unexpected or not set(missing) <= model.auxiliary_parameter_names():
            raise ValueError(
                f"population snapshot weights do not fit: missing {missing}, extra {unexpected}"
            )
        models[identity] = model
        metadata[identity] = dict(meta)
    archive = [int(i) for i in state.get("archive", [])]
    if not set(archive) <= set(models):
        raise ValueError("archived snapshot missing from the checkpoint")
    next_id = state["next_id"]
    if next_id <= max(models, default=0):
        raise ValueError("population identity counter went backwards")
    return models, metadata, archive, next_id


def restore_population(
    pool: HistoryPopulation,
    state: dict,
    *,
    adapt: bool,
    current_update: int | None = None,
    expected_probe_rows: int | None = None,
    expected_probe_seed: int | None = None,
    expected_wild_usage: str | None = None,
) -> None:
    """Read and verify everything before publishing any new resident actor.

    Exact resumes restore the stored probe. Adopting a different schedule
    trims the archive and only keeps fingerprints valid under the new recipe.
    """
    if adapt:
        if state["lineage"] != pool.lineage:
            raise ValueError("population lineage mismatch")
    else:
        saved = population_config_from_state(state)
        if state["lineage"] != pool.lineage or saved != pool.config():
            raise ValueError("population lineage/config mismatch")
    models, metadata, archive, next_id = _read_snapshots(pool, state)
    raw_count = state.get("behavior_decisions", 0)
    is_count = isinstance(raw_count, (int, np.integer)) and not isinstance(raw_count, bool)
    count = int(raw_count) if is_count else 0
    behaviors = {int(i): np.asarray(v, dtype=np.float32) for i, v in state.get("behaviors", {}).items()}
    raw_probe = state.get("behavior_probe")
    probe = deserialize_decision_inputs(raw_probe) if raw_probe is not None else None
    meta = state.get("behavior_probe_meta")

    if adapt:
        if pool.archive_every:
            archive = adapt_archive(
                archive, {i: int(m["update"]) for i, m in metadata.items()},
                capacity=pool.archive_size, max_age=pool.archive_max_age_updates,
                current_update=current_update,
            )
        else:
            archive = []
        if pool.archive_filter != "thin" and usable_probe(
            archive, behaviors, count, probe, meta, expected_probe_rows, expected_probe_seed, expected_wild_usage,
        ):
            behaviors = {i: behaviors[i] for i in archive}
            count = count or int(probe.decisions)
        else:
            behaviors, count, probe, meta = {}, 0, None, None
    elif pool.archive_filter != "thin" and (behaviors or probe is not None):
        if any(i not in behaviors for i in archive):
            raise ValueError("archived snapshot missing behavior fingerprint")

    probe_meta = copy.deepcopy(meta)
    rejects = int(state.get("archive_rejects", 0))
    replacements = int(state.get("archive_replacements", 0))
    age_evictions = int(state.get("archive_age_evictions", 0))
    if not adapt and pool.archive_filter == "thin" and pool.archive_max_age_updates and archive:
        # Older thin archives ignored the cap. Use the last admission as the
        # clock so resuming between admissions cannot expire a valid member.
        cutoff = max(metadata[i]["update"] for i in archive) - pool.archive_max_age_updates
        kept = [i for i in archive if metadata[i]["update"] >= cutoff]
        age_evictions += len(archive) - len(kept)
        archive = kept
    seat_matches = Counter(state["seat_matches"])
    decisions = Counter(state["decisions"])
    rng = copy.deepcopy(pool.rng)
    rng.bit_generator.state = state["rng"]

    pool.rng.bit_generator.state = rng.bit_generator.state
    pool.models, pool.metadata, pool.archive, pool.next_id = models, metadata, archive, next_id
    pool.behavior_decisions, pool.behaviors = count, behaviors
    pool.behavior_probe, pool.behavior_probe_meta = probe, probe_meta
    pool.archive_rejects, pool.archive_replacements = rejects, replacements
    pool.archive_age_evictions = age_evictions
    pool.seat_matches, pool.decisions = seat_matches, decisions
