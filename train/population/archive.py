"""Decide archive membership without changing the live population.

The order of the retained identities is part of the sampler state. Replacing a
member keeps its position so the same RNG draws pick the same opponents.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


def mean_behavior_tv(a: np.ndarray, b: np.ndarray, decisions: int) -> float:
    """Mean total variation across the probe decisions (probs sum to 1 each)."""
    if decisions < 1:
        raise ValueError("behavior TV needs a positive decision count")
    if a.shape != b.shape:
        raise ValueError("behavior vectors must share the probe layout")
    return float(0.5 * np.abs(a.astype(np.float64) - b.astype(np.float64)).sum() / decisions)


@dataclass
class Selection:
    members: list[int]
    behaviors: dict[int, np.ndarray]
    decisions: int
    age_evictions: int = 0
    replacements: int = 0
    rejects: int = 0


def select_archive(
    archive: list[int],
    behaviors: dict[int, np.ndarray],
    decisions: int,
    *,
    updates: dict[int, int],
    candidate: int,
    behavior: np.ndarray | None,
    behavior_decisions: int | None,
    mode: str,
    capacity: int,
    max_age: int,
    min_tv: float,
) -> Selection:
    """Apply the archive age cap before any mode-specific capacity rule."""
    selected = Selection([], dict(behaviors), decisions)
    for member in archive:
        if max_age > 0 and updates[candidate] - updates[member] > max_age:
            selected.age_evictions += 1
            selected.behaviors.pop(member, None)
        else:
            selected.members.append(member)
    if mode == "thin":
        selected.members.append(candidate)
        if len(selected.members) > capacity:
            selected.members = selected.members[::-1][::2][::-1]
        return selected

    if behavior is None or behavior_decisions is None:
        raise ValueError(f"{mode} archive filter requires a behavior fingerprint")
    vector = np.asarray(behavior, dtype=np.float32).reshape(-1)
    count = int(behavior_decisions)
    if count < 1:
        raise ValueError("behavior_decisions must be positive")
    if any(i not in behaviors for i in archive):
        raise ValueError("archived snapshot missing behavior fingerprint")
    if behaviors:
        if decisions and decisions != count:
            raise ValueError("behavior probe decision count changed across snapshots")
        if vector.shape != next(iter(behaviors.values())).shape:
            raise ValueError("behavior vector layout does not match the probe")

    selected.decisions = count
    selected.behaviors[candidate] = vector
    if not selected.members:
        selected.members.append(candidate)
        return selected

    def age_key(i: int) -> tuple[int, int]:
        return updates[i], i

    # Equal distances break toward the older snapshot, then its identity.
    distance, (_, nearest) = min(
        (mean_behavior_tv(vector, selected.behaviors[i], count), age_key(i)) for i in selected.members
    )
    if distance < min_tv:
        victim = nearest
    elif len(selected.members) < capacity:
        selected.members.append(candidate)
        return selected
    elif mode == "strength_behavior":
        victim = min(selected.members, key=age_key)
    else:
        _merge_nearest_pairs(selected, candidate, capacity, updates)
        return selected

    if age_key(candidate) > age_key(victim):
        selected.members[selected.members.index(victim)] = candidate
        del selected.behaviors[victim]
        selected.replacements += 1
    else:
        del selected.behaviors[candidate]
        selected.rejects += 1
    return selected


def _merge_nearest_pairs(
    selected: Selection, candidate: int, capacity: int, updates: dict[int, int]
) -> None:
    """Keep the newer member of the closest pair until the archive fits."""
    members = selected.members
    members.append(candidate)
    while len(members) > capacity:
        _, (_, victim), _ = min(
            (
                mean_behavior_tv(selected.behaviors[x], selected.behaviors[y], selected.decisions),
                min((updates[x], x), (updates[y], y)),
                max((updates[x], x), (updates[y], y)),
            )
            for x, y in combinations(members, 2)
        )
        if victim == candidate:
            members.remove(candidate)
            selected.rejects += 1
        else:
            if candidate in members and len(members) == capacity + 1:
                members.remove(candidate)
                members[members.index(victim)] = candidate
            else:
                members.remove(victim)
            selected.replacements += 1
        del selected.behaviors[victim]


def adapt_archive(archive: list[int], updates: dict[int, int], *, capacity: int,
                  max_age: int, current_update: int | None) -> list[int]:
    """Apply new capacity and age bounds on resume, preserving survivor order."""
    if max_age > 0:
        latest = int(current_update) if current_update is not None else max(updates.values(), default=0)
        archive = [i for i in archive if latest - updates[i] <= max_age]
    if len(archive) > capacity:
        keep = set(sorted(archive, key=lambda i: (updates[i], i))[-capacity:])
        archive = [i for i in archive if i in keep]
    return archive


def pair_distances(archive: list[int], behaviors: dict[int, np.ndarray], decisions: int) -> list[float]:
    """Pairwise distances in the same order used by the recorded summary."""
    return [mean_behavior_tv(behaviors[x], behaviors[y], decisions) for x, y in combinations(archive, 2)]
