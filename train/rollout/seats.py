"""Choose a policy once per seat and match. Keep past ages only for the critic."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from train.history_model import HistoryActor

if TYPE_CHECKING:
    from train.history_rollout import HistoryCollector


LEARNER = 0  # policy identity of the collecting learner in a seat assignment
NUM_SEATS = 4


SeatPolicy = Callable[[int, int], Sequence[int]]


def all_learner(env_id: int, match_id: int) -> Sequence[int]:
    """Default seat assignment: current-policy copies in all four seats."""
    return (LEARNER,) * NUM_SEATS


class SeatAssignments:
    """Active matches for rollout and a short history of seat versions for replay."""

    def __init__(self) -> None:
        self.active: dict[tuple[int, int], np.ndarray] = {}
        self.updates: dict[tuple[int, int], np.ndarray] = {}
        self.changed = False
        self.misses = 0

    def start(self, key: tuple[int, int], rollout: HistoryCollector) -> np.ndarray:
        """Resolve a new match lazily, after all events of its predecessor."""
        seats = np.asarray(list(rollout.seat_policy(*key)), np.int64)
        if seats.shape != (NUM_SEATS,):
            raise ValueError("a seat assignment names four policies")
        if (seats < 0).any():
            raise ValueError("negative policy identity")
        if (seats != LEARNER).any() and rollout.resolve_policy is None:
            raise NotImplementedError("snapshot seats require a policy resolver")
        for identity in set(seats.tolist()) - {LEARNER}:
            if not isinstance(rollout.resolve_policy(identity), HistoryActor):
                raise TypeError("training seats require a HistoryActor")
        seats.setflags(write=False)
        self.active[key] = seats
        self.changed = True
        if rollout.assignment_log is not None:
            rollout.assignment_log(
                dict(
                    event="assignment",
                    env=key[0],
                    match=key[1],
                    version=rollout.version,
                    seats=seats.tolist(),
                )
            )
        stale = [k for k in self.active if k[0] == key[0] and k[1] < key[1]]
        for k in stale:
            del self.active[k]
        if rollout.identity_update is not None:
            self.updates[key] = np.asarray(
                [
                    -1 if identity == LEARNER else int(rollout.identity_update(identity))
                    for identity in seats.tolist()
                ],
                np.int64,
            )
            older = sorted(k for k in self.updates if k[0] == key[0] and k[1] < key[1])
            for k in older[:-2]:
                del self.updates[k]
        return seats

    def seat_features(
        self, env: np.ndarray, match: np.ndarray, seat: np.ndarray, version: np.ndarray
    ) -> np.ndarray:
        """The critic's seat input (``train.history_candidates.seat_features``) of
        stored rows. A match this collector no longer knows reads as all-learner
        and is counted in ``seat_lookup_misses``."""
        from train.history_candidates import seat_features

        learner = np.full(NUM_SEATS, -1, np.int64)
        updates = np.empty((len(seat), NUM_SEATS), np.int64)
        for i, key in enumerate(zip(np.asarray(env).tolist(), np.asarray(match).tolist())):
            found = self.updates.get(key)
            if found is None:
                self.misses += 1
                found = learner
            updates[i] = found
        return seat_features(seat, version, updates)
