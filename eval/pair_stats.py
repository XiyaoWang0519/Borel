"""Statistics for saved pair scores, independent of gameplay and model loading."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def duplicate_return(order: object) -> int:
    """Team 0/2's signed level gain in an ownerless duplicate round, even at A."""
    if (not isinstance(order, (list, tuple)) or len(order) != 4
            or any(type(s) is not int for s in order) or sorted(order) != [0, 1, 2, 3]):
        raise ValueError("invalid duplicate finishing order")
    team = order[0] % 2
    gain = 4 - order.index((order[0] + 2) % 4)
    return gain if team == 0 else -gain


def match_pair_score(first: object, swapped: object) -> tuple[int, float]:
    """Read one engine seed and its win rate from two completed, team-swapped matches."""
    seed = 0
    wins = 0
    for team, leg in enumerate((first, swapped)):
        records = leg.get("records") if isinstance(leg, dict) else None
        if not isinstance(records, (list, tuple)) or len(records) != 1 or not isinstance(records[0], dict):
            raise ValueError("expected one match record per assignment")
        record = records[0]
        if (type(record.get("seed")) is not int or not 0 <= record["seed"] < 2**64
                or (team == 1 and seed != record["seed"]) or type(record.get("agent_team")) is not int
                or record["agent_team"] != team):
            raise ValueError("mismatched match seeds or team assignments")
        seed = record["seed"]
        winner = record.get("winner")
        won = winner == team
        if (type(winner) is not int or winner not in (0, 1) or record.get("agent_won") is not won
                or type(record.get("rounds")) is not int or record["rounds"] < 1
                or any(type(leg.get(k)) is not int for k in ("matches", "wins", "rounds"))
                or leg["matches"] != 1 or leg["rounds"] != record["rounds"] or leg["wins"] != int(won)):
            raise ValueError("full match outcome disagrees with record")
        wins += int(won)
    return seed, wins / 2


def ladder_points(levels: Sequence[float]) -> NDArray[np.float64]:
    """One point per won pair, half for a draw, zero for a loss."""
    return (np.sign(levels) + 1) / 2


def bootstrap_blocks(samples: int, units: int) -> Iterable[slice]:
    """Keep at most a million resampled indices per block, or one full draw."""
    block = max(1, min(256, 1_000_000 // max(1, units)))
    for start in range(0, samples, block):
        yield slice(start, min(start + block, samples))


def bootstrap_interval(values: ArrayLike, seed: int = 0,
                       samples: int = 2000, confidence: float = 0.95, *,
                       by_seat: bool = False) -> tuple[float, float]:
    """Resample whole pairs, optionally within each position in a four-seat cycle."""
    data: NDArray[np.float64] = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or not len(data) or not np.isfinite(data).all():
        raise ValueError("bootstrap requires a nonempty finite one-dimensional sample")
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("positive bootstrap count and confidence in (0, 1) required")
    rng = np.random.default_rng(seed)
    means: NDArray[np.float64] = np.empty(samples)
    # A ladder report cycles through opening seats in pair-index order.
    # Keep at least two observations per seat to estimate within-seat variation.
    stratify = by_seat and len(data) >= 8
    if stratify:
        seats: NDArray[np.int64] = np.arange(len(data), dtype=np.int64) % 4
        # Complete cycles share a single upper bound. NumPy can then skip
        # broadcasting and checking one bound for every pair in every draw.
        counts = len(data) // 4 if len(data) % 4 == 0 else np.bincount(seats)[seats]
    for block in bootstrap_blocks(samples, len(data)):
        shape = (len(means[block]), len(data))
        if stratify:
            indices = 4 * rng.integers(counts, size=shape, dtype=np.int32) + seats
        else:
            indices = rng.integers(len(data), size=shape)
        means[block] = data[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    limits: NDArray[np.float64] = np.quantile(means, [tail, 1 - tail])
    return float(limits[0]), float(limits[1])
