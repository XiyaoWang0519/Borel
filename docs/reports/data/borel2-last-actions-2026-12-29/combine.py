"""A disjoint calibration check for the two signals available to the u16824 player."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from check_inverse import PARTS, best, choices, log_weights, summarize

# A stable tie order independent of any score. c=0 is the calibrated belief-only control.
GRID = sorted(
    ((a / 10, c / 10) for a in range(16) for c in range(13)),
    key=lambda k: (k[1], abs(round(k[0] * 10) - 10), k[0]),
)
ZERO = GRID.index((0.0, 0.0))
HEAD = GRID.index((1.0, 0.0))
FACTOR = GRID.index((0.0, 1.0))
A, C = np.asarray(GRID, dtype=float).T[:, :, None]
SEED = 2026122991
DRAWS = 10000


def score(q, r, events):
    """No true hand enters the weights or which action wins a tie."""
    base, same, learned, _, _, u, b, payoff = choices(q, r)
    lp, lf, *_ = log_weights(q, r, events, Counter())
    logs = np.log(u) + A * (np.log(b) - np.log(u)) + C * (lp + lf)
    raw = np.exp(logs - logs.max(1, keepdims=True))
    prob = raw / raw.sum(1, keepdims=True)
    np.testing.assert_allclose(prob[ZERO], u, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(prob[HEAD], b, rtol=1e-12, atol=1e-14)
    rewards = prob @ payoff
    tied = rewards.max(1, keepdims=True) - rewards <= 1e-8
    move = np.where(tied, r["logits"], -np.inf).argmax(1)
    assert move[ZERO] == same and move[HEAD] == learned
    assert move[FACTOR] == best(r["logits"], prob[FACTOR] @ payoff)
    hit = r["truth"]
    assert 0 <= hit < len(u)
    return (
        (prob * prob).sum(1) - 2 * prob[:, hit] + 1,
        move.astype(np.int8),
        payoff[hit, move].astype(np.int8),
        payoff[hit, base],
    )


def sample(games, played, past):
    with (
        zipfile.ZipFile(games) as deals,
        zipfile.ZipFile(played) as table,
        zipfile.ZipFile(past) as evidence,
    ):
        all_parts = list(range(1, PARTS))
        seen = set()
        for parts in (range(1, 32), range(32, PARTS)):
            data = []
            for part in parts:
                lines = json.loads(gzip.decompress(table.read(f"played-{part:02}.json.gz")))
                records = json.loads(gzip.decompress(evidence.read(f"past-{part:02}.json.gz")))
                assert lines["questions"]["part"] == records["part"] == part
                for q, r, hist in zip(
                    lines["questions"]["rows"], lines["table"], records["records"], strict=True
                ):
                    assert hist[0] == q["i"] == r["i"] and q["i"] not in seen
                    seen.add(q["i"])
                    data.append(score(q, r, hist[3]))
            assert data
            yield tuple(np.asarray(v) for v in zip(*data, strict=True))
        check = summarize(deals, table.read, evidence.read, all_parts, technical=True)
        assert len(seen) == check["roots"] == 4212


def select(cost):
    """Accept input with shape (draws, grid). Select by calibration Brier alone."""

    def pick(count):
        data = cost[:, :count]
        return (data - data.min(axis=1, keepdims=True) <= 1e-12).argmax(axis=1)

    return pick(int((C == 0).sum())), pick(len(GRID))


def evaluate(cal, test):
    train = cal[0]
    scores, moves, net, original = test
    assert train.shape[1] == len(GRID) and scores.shape == moves.shape == net.shape
    mean = train.mean(0, keepdims=True)
    i, j = (int(v[0]) for v in select(mean))
    assert mean[0, j] <= mean[0, i] + 1e-12 and GRID[i][1] == 0
    assert GRID[j][1] or i == j
    grid = [dict(a=a, c=c, calibration=float(d)) for (a, c), d in zip(GRID, mean[0], strict=True)]
    opt = np.zeros((2, len(GRID)), int)
    held = np.random.default_rng(SEED)
    refit = np.random.default_rng(SEED + 1)

    def weights(rng, n, m):
        picks = rng.integers(n, size=(m, n))
        picks += np.arange(m)[:, None] * n
        return np.bincount(picks.ravel(), minlength=picks.size).reshape(picks.shape).astype(float) / n

    def paired(w, x, y):
        def get(t):
            return np.einsum("ij,ij->i", w, t)

        return np.column_stack(
            (
                get((scores[:, x] - scores[:, y]).T),
                get((net[:, y] - net[:, x]).T),
                get((moves[:, x] != moves[:, y]).T),
            )
        )

    labels = ("brier_saved", "net_gain", "switch")
    arrays = [scores[:, i] - scores[:, j], net[:, j] - net[:, i], moves[:, j] != moves[:, i]]
    tags = list(labels)
    for name, k in [("uniform", ZERO), ("raw", HEAD), ("calibrated", i), ("combined", j)]:
        tags.extend([name + "_brier", name + "_net_vs_base"])
        arrays.extend([scores[:, k], net[:, k] - original])
    data = np.column_stack(arrays)
    fixed = np.empty((DRAWS, len(tags)))
    picked = np.empty((DRAWS, 3))
    for k in range(0, DRAWS, 80):
        rows = slice(k, k + 80)
        w = weights(held, len(scores), 80)
        fixed[rows] = w @ data
        x, y = select(weights(refit, len(train), 80) @ train)
        opt[0] += np.bincount(x, minlength=len(GRID))
        opt[1] += np.bincount(y, minlength=len(GRID))
        picked[rows] = paired(w, x, y)
        if k == 0:
            np.testing.assert_allclose(
                paired(w, np.full(len(w), i), np.full(len(w), j)),
                fixed[rows, :3],
                rtol=1e-12,
                atol=1e-14,
            )
    assert (opt.sum(axis=1) == DRAWS).all()
    for row, (control, used) in zip(grid, opt.T, strict=True):
        row.update(control=int(control), combined=int(used))

    def report(values, names):
        ranges = np.vstack((data.mean(0)[: len(names)], np.quantile(values, [0.025, 0.975], axis=0)))
        return dict(zip(names, ranges.T.tolist(), strict=True))

    return dict(
        calibration=len(train),
        evaluation=len(scores),
        control=GRID[i],
        combined=GRID[j],
        fixed=report(fixed, tags),
        refit=report(picked, labels),
        more=int((net[:, j] > net[:, i]).sum()),
        less=int((net[:, j] < net[:, i]).sum()),
        different=int((moves[:, i] != moves[:, j]).sum()),
        grid=grid,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("games", "played", "past"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    assert __debug__ and PARTS == 64 and len(GRID) == 208 and HEAD == 0
    paths = vars(args)
    streams = sample(*paths.values())
    cal = next(streams)
    # Freeze the choices before reading the score table for the remaining parts.
    expected = [GRID[int(k[0])] for k in select(cal[0].mean(0, keepdims=True))]
    test = next(streams)
    assert next(streams, None) is None
    result = evaluate(cal, test)
    assert expected == [result["control"], result["combined"]]
    result["input_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
