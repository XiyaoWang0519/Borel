"""Probability of being able to follow a pair under fixed public hand sizes.

No suits are merged. The two copies of a card remain separate factors.
This is a first-round diagnostic only, with no tribute or known holdings.
"""

from __future__ import annotations

import itertools

import numpy as np

from probability import coefficient


def power(rank, level):
    if rank >= 13:
        return np.full(len(level), rank)
    return np.where(rank == level, 12, rank - (rank > level))


def holds_pair(hand, level, key):
    """Independent predicate, compared against gd.legal_actions in capture."""
    regular = hand[:52].reshape(13, 4).sum(1).astype(int)
    wild = hand[4 * level + 1]
    regular[level] -= int(wild)
    for rank, count in enumerate(regular):
        k = 12 if rank == level else rank - int(rank > level)
        if k > key and count + int(wild) >= 2:
            return True
    return (key < 13 and hand[52] == 2) or (key < 14 and hand[53] == 2)


def others(table, p):
    # x counts the tested seat, y one of the others. The last is implicit.
    out = table * p[:, 2, None, None]
    out[..., 1:] += table[..., :-1] * p[:, 1, None, None]
    return out


def no_reply(p, unseen, sizes, level, key):
    # Cases for a top below the level pair: no wildcard and at most one
    # natural per higher rank, or one wildcard and zero higher naturals.
    # A higher joker pair always works and must be excluded in both cases.
    # On a level or higher pair the wildcard is an ordinary unconstrained
    # factor. Only case 0 contributes for these tops.
    n = len(key)
    rows = np.arange(n)
    high_suit = 4 * level + 1
    held_back = (key < 12) * unseen[rows, high_suit]
    h, w = (sizes[:, :2].max(axis=0).astype(int) + 1).tolist()
    dp = np.zeros((2, n, h, w))
    dp[:, :, 0, 0] = 1
    for rank in range(15):
        higher = power(rank, level) > key
        # within records assignments with no copies of this rank at seat 0.
        within = dp
        cards = range(4 * rank, 4 * rank + 4) if rank < 13 else [rank + 39]
        for face in cards:
            count = unseen[:, face] - (face == high_suit) * held_back
            for copy in range(count.max()):
                prob = np.where((count > copy)[:, None], p[:, face], [0, 0, 1])
                new = others(dp, prob)
                take = np.where(higher[:, None, None], within, dp)
                if rank < 13:
                    take[1, higher] = 0
                new[:, :, 1:] += take[:, :, :-1] * prob[:, 0, None, None]
                within = others(within, prob)
                dp = new
    # Consume the deferred wildcards. In the second branch exactly one
    # must reach the tested seat, even if two copies were unseen.
    zero, pending = dp
    one = np.zeros_like(zero)
    for copy in range(held_back.max()):
        prob = np.where((held_back > copy)[:, None], p[rows, high_suit], [0, 0, 1])
        zero = others(zero, prob)
        one = others(one, prob)
        one[:, 1:] += pending[:, :-1] * prob[:, 0, None, None]
        pending = others(pending, prob)
    return (zero + one)[rows, sizes[:, 0], sizes[:, 1]]


def probability(p, unseen, sizes, level, key):
    n = len(key)
    assert p.shape == (n, 54, 3) and np.isfinite(p).all() and np.min(p) >= 0
    assert np.array_equal(unseen.sum(1), sizes.sum(1))
    assert np.all((key >= 0) & (key < 15)) and np.all((0 <= level) & (level < 13))
    p = np.asarray(p, dtype=float)
    sizes = np.asarray(sizes, dtype=int)
    unseen = np.asarray(unseen, dtype=int)
    z = coefficient(p, unseen, sizes)
    out = np.empty((n, 3))
    for seat in range(3):
        other = [r for r in range(3) if r != seat]
        order = [seat, *other]
        mass = no_reply(p[:, :, order], unseen, sizes[:, order], level, key)
        out[:, seat] = 1 - mass / z
    assert out.min() > -1e-10 and out.max() < 1 + 1e-10
    return np.clip(out, 0, 1)


def check_small():
    examples = [
        ([1, 1, 5, 6, 8, 12], [2, 3, 1], 0),
        ([5, 5, 52, 52, 53, 53], [1, 1, 4], 1),
        ([40, 41, 41, 42, 52, 53], [3, 3, 0], 10),
        ([3, 6, 8, 20, 21, 21, 51], [2, 1, 4], 5),
        ([8, 9, 9, 11, 52, 53], [0, 2, 4], 2),
        ([1, 2, 3, 4, 5, 7], [3, 3, 0], 0),
        ([7, 7, 8, 52, 52, 53, 53], [0, 0, 7], 3),
        ([0, 1, 2, 3, 48, 49, 49], [2, 3, 2], 12),
    ]
    rng = np.random.default_rng(3294900000)
    raw = rng.uniform(0.01, 1, (len(examples), 54, 3))
    raw[0, 5, 0] = 0
    raw /= raw.sum(-1, keepdims=True)
    packets = []
    total = 0
    for j, (cards, sizes, level) in enumerate(examples):
        brute = np.zeros((15, 3))
        denom = 0.0
        for perm in itertools.product(range(3), repeat=len(cards)):
            if [perm.count(i) for i in range(3)] != sizes:
                continue
            weight = np.prod(raw[j, cards, perm])
            hands = np.zeros((3, 54), int)
            np.add.at(hands, (perm, cards), 1)
            for seat, hand in enumerate(hands):
                for k in range(15):
                    brute[k, seat] += weight * int(holds_pair(hand, level, k))
            denom += weight
            total += 1
        packets.extend(
            (raw[j], np.bincount(cards, minlength=54), sizes, level, k, value / denom)
            for k, value in enumerate(brute)
        )
    p, u, s, l, k, expected = map(np.stack, zip(*packets, strict=True))
    result = probability(p, u, s, l, k)
    np.testing.assert_allclose(result, expected, atol=2e-12, rtol=0)
    return dict(
        cases=len(examples),
        allocations=total,
        entries=result.size,
        error=float(abs(result - expected).max()),
    )


if __name__ == "__main__":
    print(check_small())
