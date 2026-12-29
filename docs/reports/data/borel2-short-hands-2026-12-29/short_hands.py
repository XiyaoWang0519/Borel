"""Exact probabilities of going out in one response with a one- or two-card hand."""

from __future__ import annotations

from functools import lru_cache
import itertools
import numpy as np

from probability import adjust, coefficient


def ranks(cards, level):
    r = np.where(cards < 52, cards // 4, cards - 39)
    return np.where(r == level, 12, np.where((r > level) & (r < 13), r - 1, r))


def strength(hands, level):
    """Highest single or pair reading using every card. Incompatible pairs have strength -1."""
    assert hands.ndim == 2 and hands.shape[1] in (1, 2)
    keys = ranks(hands, level)
    if hands.shape[1] == 1:
        return keys[:, 0]
    a, b = keys.T
    x, y = hands.T
    wild = 4 * int(level) + 1
    result = np.where(a == b, a, -1)
    result = np.where((x == wild) & (y < 52), b, result)
    return np.where((y == wild) & (x < 52), a, result)


@lru_cache(maxsize=128)
def subsets(n, k):
    assert 1 <= k <= 2 and k <= n
    return np.arange(n)[:, None] if k == 1 else np.column_stack(np.triu_indices(n, 1))


def combinations(prob, unseen, sizes):
    """One subset per choice of physical copies. Integrate out both opponents."""
    # prob: [model, face, relative seat]. Slot one is the partner.
    sizes = sizes.astype(np.int64)
    faces = np.repeat(np.arange(54), unseen)
    n = len(faces)
    assert n == sizes.sum() and prob.shape == (len(prob), 54, 3)
    rows = subsets(n, int(sizes[1]))
    hands = faces[rows]
    w = np.prod(prob[:, hands, 1], axis=2)
    small, large = (0, 2) if sizes[0] <= sizes[2] else (2, 0)
    need = int(sizes[small])
    # Fix partner's hand, then extract the coefficient of x^need in
    # product_j (p_large,j + x * p_small,j) over all remaining copies.
    table = np.zeros((*w.shape, need + 1))
    table[:, :, 0] = w
    for j, face in enumerate(faces):
        omit = np.any(rows == j, axis=1)
        a, b = prob[:, face, small], prob[:, face, large]
        q = table * b[:, None, None]
        q[:, :, 1:] += table[:, :, :-1] * a[:, None, None]
        q[:, omit] = table[:, omit]
        table = q
    mass = table[:, :, need]
    assert np.isfinite(mass).all() and (mass >= 0).all()
    total = mass.sum(1)
    assert np.all(total > 0)
    return hands, mass / total[:, None], total


def finish(prob, unseen, sizes, level):
    hands, mass, z = combinations(prob, unseen, sizes)
    answers = strength(hands, level)[:, None] > np.arange(15)[None, :]
    fair = answers.mean(0)
    chances = mass @ answers.astype(np.float64)
    assert (chances >= 0).all() and (chances <= 1 + 1e-12).all()
    return np.vstack((np.minimum(chances, 1.0), fair)), z


def test_rules():
    import gd
    import gd_reference as oracle

    total = 0
    for n, kind in enumerate(("Single", "Pair"), 1):
        hs = list(itertools.combinations_with_replacement(range(54), n))
        for level in range(13):
            for hand, top in zip(hs, strength(np.array(hs), level), strict=True):
                ref = max(
                    (key for t, key in oracle.interpret(list(hand), level) if t == kind), default=-1
                )
                eng = max(
                    (
                        key
                        for t, key, cards in gd.legal_actions(hand, level, None)
                        if t == kind and len(cards) == n
                    ),
                    default=-1,
                )
                assert ref == eng == top, (hand, level, ref, eng, top)
                total += 1
    return total


def test_joint():
    """Compare subset coefficients with all assignments including duplicate faces and empty seats."""
    rng = np.random.default_rng(3313300000)
    count, error = 0, 0.0
    for faces in ([1, 1, 2, 9], [1, 4, 5, 8, 9, 52, 52], [0, 1, 5, 5, 8, 27, 48, 53]):
        unseen = np.bincount(faces, minlength=54)
        for k in (1, 2):
            for left in range(len(faces) - k + 1):
                sizes = np.array([left, k, len(faces) - k - left])
                raw = rng.normal(size=(1, 54, 3)) * 2.5
                p = adjust(raw, unseen[None], sizes[None])
                hands, mass, z = combinations(p, unseen, sizes)
                idx = subsets(len(faces), k)
                ref = np.zeros(len(hands))
                for i, mate in enumerate(idx):
                    pool = [j for j in range(len(faces)) if j not in mate]
                    for small in itertools.combinations(pool, left):
                        who = np.full(len(faces), 2)
                        who[mate] = 1
                        who[list(small)] = 0
                        ref[i] += np.prod(p[0, faces, who])
                expected = coefficient(p, unseen[None], sizes[None])
                error = max(
                    error, float(abs(z - expected).max()), float(abs(mass - ref / ref.sum()).max())
                )
                assert error < 1e-11
                count += 1
    return count, error


if __name__ == "__main__":
    assert __debug__
    print("complete hands", test_rules())
    print("complete assignments", test_joint())
