"""Matched screening experiment. The sampling unit for the interval is an initialization."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from check_census import SOURCE, ENGINE, describe

TRIALS = 8192
NAMES = ("found", "type_change", "probes", "variation", "first_change", "fallback")


def sample_without_replacement(n, seed):
    """The zeroth draw is a disjoint uniform continuation and is never screened."""
    rng = np.random.default_rng(2026122931 + seed)
    indices = np.stack([rng.choice(n, 33, replace=False) for _ in range(TRIALS)])
    assert (np.diff(np.sort(indices), axis=1) > 0).all()
    return indices[:, 1:]


def screen(row, seed):
    rows = row["rows"]
    basic = describe(dict(row, rows=[r[:8] for r in rows]))
    n = len(rows)
    assert n >= 33 and 0 <= basic["changed_choice"] <= n
    for r in rows:
        assert len(r) == 11 and math.isfinite(r[8]) and r[8] >= 0
        assert all(isinstance(k, int) and 0 <= k < 12 for k in r[9:])
        assert r[2] != r[4] or r[9] == r[10]
    a = np.array(rows)
    hits = a[:, 2] != a[:, 4]
    types = a[:, 9] != a[:, 10]
    distances = a[:, 5]
    picks = sample_without_replacement(n, seed)
    best = np.argsort(a[picks, 8], axis=1, kind="stable")[:, :4]
    near = np.take_along_axis(picks, best, axis=1)
    original = picks[:, :4]

    def evaluate(indices):
        found = hits[indices].any(1)
        first = hits[indices].argmax(1)
        tested = np.where(found, first + 1, 4)
        chosen = np.where(found, indices[np.arange(len(indices)), first], picks[:, 0])
        # A miss here always yields an ordinary pair, even if the
        # fallback row would have been a hit in a larger screen.
        changed_type = types[chosen] & found
        tot = float(distances[chosen][found].sum())
        return dict(
            found=float(found.mean()),
            type_change=float(changed_type.mean()),
            probes=float(tested.mean()),
            variation=tot / max(1, int(found.sum())),
            first_change=float(hits[indices[:, 0]].mean()),
            fallback=int((~found).sum()),
        )

    outcomes = dict(uniform=evaluate(original), close=evaluate(near))
    return dict(seed=seed, census=basic, **outcomes)


def summarize(rows):
    values = np.array(
        [[[row[policy][name] for name in NAMES] for policy in ("uniform", "close")] for row in rows]
    )
    stats = np.concatenate([values, values[:, 1:] - values[:, :1]], 1)
    resample = np.random.default_rng(2026122948).integers(len(rows), size=(10000, len(rows)))
    center = stats.mean(axis=0)
    low, high = np.quantile(stats[resample].mean(axis=1), [0.025, 0.975], axis=0)
    result = {}
    for j, kind in enumerate(("uniform", "close", "difference")):
        result[kind] = {
            key: [float(s[j, i]) for s in (center, low, high)] for i, key in enumerate(NAMES)
        }
    return result


def check(data, census):
    assert data["source"] == SOURCE and data["engine"] == ENGINE
    assert data["model"]["feedback"] and data["config"]["plan_branches"]
    assert len(data["steps"]) == len(census["steps"])
    if data["gpu"] != "cpu":
        assert [x["seed"] for x in data["initial"]] == list(range(41, 57))
        assert data["gpu"] == "Tesla T4" and data["config"]["tables"] == 8 and len(data["steps"]) == 4
        assert {k: data[k] for k in ("model", "config", "torch", "gpu")} == {
            k: census[k] for k in ("model", "config", "torch", "gpu")
        }
    mismatch = []
    for a, b in zip(data["steps"], census["steps"], strict=True):
        assert a["arm"] == b["arm"] and a["update"] == b["update"]
        if a["summary"] != b["summary"]:
            mismatch.append(a["update"])
    steps = [screen(row, 1000 + row["update"]) for row in data["steps"]]
    initial = [screen(row, row["seed"]) for row in data["initial"]]
    assert all(not r["probes"] for r in data["initial"])
    return dict(
        trials=TRIALS, changed_steps=mismatch, estimate=summarize(initial), steps=steps, initial=initial
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("census", type=Path)
    args = parser.parse_args()
    assert __debug__
    with gzip.open(args.data) as data, gzip.open(args.census) as census:
        print(json.dumps(check(json.load(data), json.load(census)), indent=2, allow_nan=False))
