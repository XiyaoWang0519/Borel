"""Exact rank counts conditional on hand sizes. NumPy, no search or models."""

from __future__ import annotations

import itertools
import math
import numpy as np

from probability import coefficient

RANK = np.r_[np.arange(52) // 4, 13, 14]


def factors(prob, unseen):
    """Consecutive copies within each rank. Padding factors are exactly one."""
    for rank in range(15):
        rows = []
        for card in np.flatnonzero(RANK == rank):
            for copy in range(unseen[:, card].max()):
                w = np.where((unseen[:, card] > copy)[:, None], prob[:, card], [0, 0, 1])
                rows.append(w.T[:, :, None, None])
        yield rows


def advance(table, rows):
    """Multiply by seat-selection polynomials, truncating at the hand sizes."""
    for a, b, c in rows:
        out = table * c
        out[:, 1:] += table[:, :-1] * a
        out[:, :, 1:] += table[:, :, :-1] * b
        table = out
    return table


def exact(prob, unseen, sizes):
    """Each entry [i, seat, rank, k] is a probability, without sampling."""
    n = len(sizes)
    assert prob.shape == (n, 54, 3) and np.isfinite(prob).all() and np.min(prob) >= 0
    assert np.array_equal(unseen.sum(1), sizes.sum(1)) and unseen.max() <= 2
    assert np.allclose(prob.sum(2), 1, rtol=1e-6)
    groups = list(factors(np.asarray(prob, np.float64), unseen))
    # Prefix polynomials for counts in the first two seats. Counts of the
    # third follow from the number of processed copies, excluding padding.
    height, width = (sizes[:, :2].astype(int).max(0) + 1).tolist()
    start = np.zeros((n, height, width))
    start[:, 0, 0] = 1
    prefix = [start]
    for rows in groups:
        prefix.append(advance(prefix[-1], rows))
    labels = np.arange(n), sizes[:, 0], sizes[:, 1]
    z = prefix[-1][labels]
    assert np.min(z) > 0
    np.testing.assert_allclose(z, coefficient(prob, unseen, sizes), rtol=2e-12, atol=0)
    # back[:,x,y] is the mass of suffixes that complete a prefix with x,y.
    back = np.zeros_like(start)
    back[labels] = 1
    out = np.zeros((n, 3, 15, 9))
    for rank in reversed(range(15)):
        rows = groups[rank]
        m = len(rows)
        counts = unseen[:, RANK == rank].sum(1, dtype=int)
        local = np.zeros((n, m + 1, m + 1))
        local[:, 0, 0] = 1
        local = advance(local, rows)
        for a in range(min(height, m + 1)):
            for b in range(min(width, m + 1 - a)):
                outside = np.einsum(
                    "ijk,ijk->i", prefix[rank][:, : height - a, : width - b], back[:, a:, b:]
                )
                p = local[:, a, b] * outside / z
                out[:, 0, rank, a] += p
                out[:, 1, rank, b] += p
                c = counts - a - b
                assert (p[c < 0] == 0).all()
                out[labels[0], 2, rank, np.maximum(c, 0)] += p
        back = advance(back[:, ::-1, ::-1], rows)[:, ::-1, ::-1]
    np.testing.assert_allclose(back[:, 0, 0], z, rtol=2e-12, atol=0)
    np.testing.assert_allclose(out.sum(-1), 1, rtol=0, atol=3e-12)
    expected = out @ np.arange(9)
    np.testing.assert_allclose(expected.sum(-1), sizes, rtol=0, atol=3e-11)
    outside = np.stack([unseen[:, RANK == k].sum(1) for k in range(15)], 1)
    np.testing.assert_allclose(expected.sum(1), outside, rtol=0, atol=3e-11)
    return out


def hypergeom(unseen, sizes):
    """Uniform assignment, ignoring suits within a rank."""
    n = len(unseen)
    out = np.zeros((n, 3, 15, 9))
    for j, row in enumerate(unseen):
        totals = np.bincount(RANK, weights=row).astype(int)
        total = int(totals.sum())
        for seat, size in enumerate(map(int, sizes[j])):
            for rank, available in enumerate(map(int, totals)):
                for k in range(min(available, size) + 1):
                    out[j, seat, rank, k] = (
                        math.comb(available, k)
                        * math.comb(total - available, size - k)
                        / math.comb(total, size)
                    )
    return out


def check_small():
    cases = (
        ([0, 0, 1, 1, 2, 2, 3, 3], [3, 3, 2]),
        ([0, 3, 4, 47, 49, 52, 53, 53], [0, 6, 2]),
        ([2, 7, 13, 13, 52, 52, 53], [1, 3, 3]),
        ([2, 29, 53], [1, 0, 2]),
        ([2, 3, 6, 6, 30, 49, 49], [4, 3, 0]),
        ([0, 5, 8, 9, 9], [0, 0, 5]),
        ([52, 53], [1, 1, 0]),
    )
    unseen = np.array([np.bincount(cards, minlength=54) for cards, _ in cases], np.uint8)
    sizes = np.array([s for _, s in cases], np.uint8)
    rng = np.random.default_rng(3294600000)
    w = rng.uniform(0.01, 1, (len(cases), 54, 3))
    w[2, 2, 0] = 0
    w /= w.sum(2, keepdims=True)
    brute = np.zeros((len(cases), 3, 15, 9))
    allocations = 0
    for j, (cards, needed) in enumerate(cases):
        for perm in itertools.product(range(3), repeat=len(cards)):
            if [perm.count(i) for i in range(3)] != needed:
                continue
            allocations += 1
            score = np.prod(w[j, cards, perm])
            count = np.zeros((3, 15), int)
            np.add.at(count, (perm, RANK[cards]), 1)
            brute[j] += score * np.eye(9)[count]
    brute /= brute.sum(-1, keepdims=True)
    fast = exact(w, unseen, sizes)
    np.testing.assert_allclose(fast, brute, rtol=0, atol=1e-12)
    ref = hypergeom(unseen, sizes)
    equal = exact(np.full_like(w, 1 / 3), unseen, sizes)
    np.testing.assert_allclose(equal, ref, rtol=0, atol=1e-12)
    return dict(
        cases=len(cases),
        allocations=allocations,
        weighted_error=float(abs(brute - fast).max()),
        uniform_error=float(abs(equal - ref).max()),
    )


if __name__ == "__main__":
    print(check_small())
