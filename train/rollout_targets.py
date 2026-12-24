"""Privileged card counts and terminal team returns for rollout targets."""
from __future__ import annotations

from typing import Iterable

import gd
import numpy as np


def hidden_counts(state: gd.MatchState, seat: int) -> np.ndarray:
    """The critic's privileged input: per-card counts of seats seat+1..seat+3 (VecEnv order)."""
    out = np.zeros((3, 54), np.uint8)
    for rel in range(1, 4):
        for card in state.hand((seat + rel) % 4):
            out[rel - 1, card] += 1
    return out


def team_return(seat_return: Iterable[float], seat: int) -> float:
    """Round return of ``seat``'s team, the trainer's reward (``finish_round``).

    Refuses a result that is not zero-sum between the teams, so a sign or seat
    mix-up surfaces here instead of in an estimate.
    """
    r = [float(x) for x in seat_return]
    if len(r) != 4 or r[0] != r[2] or r[1] != r[3] or r[0] != -r[1]:
        raise ValueError(f"round result is not zero-sum by team: {r}")
    return r[seat % 2]
