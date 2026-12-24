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


def start_match(rollout: HistoryCollector, key: tuple[int, int]) -> np.ndarray:
    """Assign a new match after all events from its predecessor have been drained."""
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
    rollout.assignments[key] = seats
    rollout._assignments_changed = True
    if rollout.assignment_log is not None:
        rollout.assignment_log(dict(event="assignment", env=key[0], match=key[1],
                                    version=rollout.version, seats=seats.tolist()))
    stale = [k for k in rollout.assignments if k[0] == key[0] and k[1] < key[1]]
    for k in stale:
        del rollout.assignments[k]
    if rollout.identity_update is not None:
        rollout.seat_updates[key] = np.asarray(
            [
                -1 if identity == LEARNER else int(rollout.identity_update(identity))
                for identity in seats.tolist()
            ],
            np.int64,
        )
        older = sorted(k for k in rollout.seat_updates if k[0] == key[0] and k[1] < key[1])
        for k in older[:-2]:
            del rollout.seat_updates[k]
    return seats
