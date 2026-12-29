"""Integrate out the paired sampling in two- and three-way rollout choices. NumPy only."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from check_endings import PARTS, best, choices, report

SEED = 2026122962
MODES = ("mean", "margin", "prior")
STEPS = (4, 16)


def outcomes(prob, returns, draws=STEPS):
    """Accumulate the joint law of both challengers' totals minus the baseline's."""
    d = returns[:, 1:] - returns[:, 0, None]
    n = returns.shape[1]
    assert n in (2, 3) and d.dtype.kind == "i" and np.isclose(prob.sum(), 1.0)
    if n == 2:
        d = np.column_stack((d, np.zeros(len(d), int)))
    low = d.min(0)
    shifts, idx = np.unique(d - low, axis=0, return_inverse=True)
    weights = np.bincount(idx.ravel(), weights=prob)
    height, width = shifts.max(0)
    payoff = np.ones((1, 1))
    for step in range(1, max(draws) + 1):
        h, w = payoff.shape
        updated = np.zeros((h + height, w + width))
        for (a, b), weight in zip(shifts, weights, strict=True):
            updated[a : a + h, b : b + w] += payoff * weight
        payoff = updated
        if step not in draws:
            continue
        i, j = payoff.nonzero()
        x = i + step * low[0]
        y = j + step * low[1]
        top = np.where(x >= y, 1, 2)
        delta = np.maximum(x, y)
        # A tie returns the first item. With two actions the dummy zero
        # cannot win because a challenger must beat the original strictly.
        raw = delta > 0
        margin = raw & (2 * delta >= step)
        threshold = math.log(0.7 / ((1 - 0.7) / (n - 1)))
        prior = margin & (delta > step * threshold)
        for kind, mask in zip(MODES, (raw, margin, prior), strict=True):
            p = np.bincount(np.where(mask, top, 0), weights=payoff[i, j], minlength=n)
            assert len(p) == n and abs(p.sum() - 1) < 1e-11 and (p >= 0).all()
            yield f"{kind}{step}", p / p.sum()


def exhaustive_check():
    """Cross-check all four draws using the original choice rule on tiny synthetic positions."""
    rng = np.random.default_rng(SEED)
    cases = 0
    for n in (2, 3):
        for k in (1, 2, 3, 4, 5):
            for case in range(4):
                returns = rng.choice([-3, -2, -1, 1, 2, 3], size=(k, n))
                if case == 0:
                    returns[:, :] = returns[:, :1]
                prob = rng.uniform(1e-6, 1, size=k)
                prob /= prob.sum()
                prior = np.log(np.array([0.7] + [(1 - 0.7) / (n - 1)] * (n - 1)))
                seen = {f"{m}4": np.zeros(n) for m in MODES}
                for sample in itertools.product(range(k), repeat=4):
                    p = np.prod(prob[list(sample)])
                    mean = returns[list(sample)].mean(0)
                    for mode in MODES:
                        scores = mean + prior if mode == "prior" else mean
                        selected = int(np.argmax(scores))
                        if mode != "mean" and mean[selected] < mean[0] + 0.5:
                            selected = 0
                        seen[mode + "4"][selected] += p
                for name, q in outcomes(prob, returns, draws=(4,)):
                    assert np.allclose(q, seen[name], rtol=0, atol=2e-13)
                cases += 1
    return cases


def assess(q, r):
    base, u, b, _, _, uniform, belief, table = choices(q, r)
    logits = r["logits"]
    indices = sorted(range(len(logits)), key=lambda i: -logits[i])[:3]
    assert indices[0] == base
    scores = np.array(logits)[indices]
    values = table[:, indices]
    plans = {}
    for label, weights, all_winner in (("belief", belief, b), ("uniform", uniform, u)):
        opt = best(scores, weights @ values)
        expected = weights @ values
        options = dict(outcomes(weights, values))
        plans[label] = (opt, expected, all_winner, options)
    # The untouched deal is used only by the judge.
    actual = table[r["truth"]]
    gain = actual[indices] - actual[base]
    results = {}
    for label, (opt, expected, winner, options) in plans.items():
        full = actual[winner] - actual[base]
        cols = dict(
            exact_all=full,
            exact_three=gain[opt],
            truncation=gain[opt] - full,
            outside_top_three=winner not in indices,
            exact_changed=opt != 0,
        )
        for name, p in options.items():
            cols.update(
                {
                    name + "_gain": p @ gain,
                    name + "_change": p[1:].sum(),
                    name + "_same_exact": p[opt],
                    name + "_minus_exact": p @ gain - gain[opt],
                    name + "_better": p[gain > 0].sum(),
                    name + "_worse": p[gain < 0].sum(),
                    name + "_mean_cost": expected[opt] - p @ expected,
                }
            )
        for step in STEPS:
            cols[f"margin_cost{step}"] = cols[f"margin{step}_gain"] - cols[f"mean{step}_gain"]
            cols[f"prior_cost{step}"] = cols[f"prior{step}_gain"] - cols[f"margin{step}_gain"]
        for kind in MODES:
            cols[kind + "_extra_draws"] = cols[kind + "16_gain"] - cols[kind + "4_gain"]
        results.update({label + "_" + k: v for k, v in cols.items()})
    for kind in MODES:
        for step in STEPS:
            name = f"{kind}{step}_gain"
            results[kind + str(step) + "_belief_effect"] = (
                results["belief_" + name] - results["uniform_" + name]
            )
    return results


def intervals(rows):
    x = np.array([list(r.values()) for r in rows], np.float64)
    assert np.isfinite(x).all() and all(tuple(r) == tuple(rows[0]) for r in rows)
    n = len(rows)
    sample = np.empty((10000, x.shape[1]))
    rng = np.random.default_rng(SEED)
    for block in np.split(sample, 100):
        ix = rng.integers(n, size=(len(block), n))
        weight = np.bincount((ix + n * np.arange(len(block))[:, None]).ravel(), minlength=len(block) * n)
        block[:] = weight.reshape(len(block), n) @ x / n
    summary = np.vstack([x.mean(0), np.quantile(sample, [0.025, 0.975], axis=0)]).T
    return dict(n=n, estimates=dict(zip(rows[0], summary.tolist(), strict=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    assert __debug__
    count = exhaustive_check()
    with zipfile.ZipFile(args.games) as games:
        parts = [0] if args.pilot else range(1, PARTS)

        def load_all(read):
            receipt = report(games, read, parts, False)
            rows = []
            for part in parts:
                data = json.loads(gzip.decompress(read(f"played-{part:02}.json.gz")))
                rows.extend(
                    assess(q, r) for q, r in zip(data["questions"]["rows"], data["table"], strict=True)
                )
            assert len(rows) == receipt["counts"]["roots"]
            return intervals(rows)

        if args.pilot:
            result = load_all(lambda name: (args.archive / name).read_bytes())
        else:
            with zipfile.ZipFile(args.archive) as src:
                assert len(src.namelist()) == PARTS - 1
                result = load_all(src.read)
    print(json.dumps(dict(tiny_tests=count, **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
