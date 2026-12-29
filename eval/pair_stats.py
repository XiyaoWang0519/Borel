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
        counts = np.bincount(seats)[seats]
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
