"""Recompute the paired one-round screen check on CPU with NumPy."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

SOURCE = "36efe2aef7732bdfcc2188a295e7f0228187bace1db8f376303bcc030ef98a76"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def inspect(row, seed, priority, smoke):
    config = row["config"]
    assert config["seed"] == seed and config["prioritize_close"] is priority
    assert all(
        config[k] is True
        for k in ("fast", "batch_branches", "early_exit", "plan_branches", "fast_learner")
    )
    assert config["tf32"] is False and config["depth"] == 0 and config["tables"] == (1 if smoke else 8)
    assert (
        config["branch_points"] == 2 and config["finish_share"] == 0.25 and config["branch_depth"] == 1
    )
    roots, selected, probes, pairs = row["roots"], row["selected"], row["probes"], row["pairs"]
    meta = row["trajectory"]
    assert meta["eligible"] >= len(roots) == len(set(roots)) == row["kept"] == (33 if priority else 5)
    assert min(roots) >= 0 and max(roots) < meta["eligible"] and meta["pairs"] == 2
    assert len(row["gap"]) == len(roots) and np.isfinite(row["gap"]).all() and min(row["gap"]) >= 0
    assert (
        len(selected) == len(set(selected)) == 2
        and selected[0] == roots[0]
        and set(selected) <= set(roots)
    )
    assert [p[0] for p in pairs] == selected
    assert all(len(set(p[1])) == 2 and min(p[1]) >= 0 for p in pairs)
    assert (
        0 < pairs[0][2] <= 1
        and sum(p[3] for p in pairs) == meta["full_pairs"] <= meta["settled_pairs"] <= 2
    )
    assert meta["margin_pairs"] == meta["full_pairs"]
    assert 1 <= len(probes) <= 4
    for k, a, b, x, y in probes:
        assert k >= 2 and 0 <= a < k and 0 <= b < k and (a != b or x == y)
    order = list(range(1, len(roots)))
    if priority:
        order.sort(key=lambda i: row["gap"][i])
    assert all(q[1] == q[2] for q in probes[:-1])
    _, a, b, x, y = probes[-1]
    found = int(a != b)
    assert meta["disagreement_pairs"] == found == int(pairs[1][2] is None)
    if found:
        assert selected[1] == roots[order[len(probes) - 1]] and pairs[1][1] == [a, b]
    else:
        assert len(probes) == 4 and selected[1] == roots[1] and 0 < pairs[1][2] <= 1
    assert row["seconds"] > 0 and row["raw"] > 0 and row["branch_rows"] > 0
    assert smoke or row["peak"] > 0
    return dict(
        found=found,
        type_change=int(x != y),
        checks=len(probes),
        bytes_held=row["raw"],
        eligible=meta["eligible"],
        first_pairs=meta["first_pairs"],
        full_pairs=meta["full_pairs"],
        batched_decisions=row["branch_rows"],
        seconds=row["seconds"],
        peak_mib=row["peak"] / 2**20,
    )


def matched(pair, seed, smoke=False):
    a, b = pair[:: 1 if seed % 2 else -1]
    assert a["trajectory"]["main_trajectory"] == b["trajectory"]["main_trajectory"]
    for key in ("depths", "final", "buffer", "sampler"):
        assert a[key] == b[key] and len(bytes.fromhex(a[key])) == 32
    assert dict(a["config"], prioritize_close=True) == b["config"]
    left, right = inspect(a, seed, False, smoke), inspect(b, seed, True, smoke)
    assert left["eligible"] == right["eligible"]
    return left, right


def check(data):
    smoke = data["device"] == "cpu"
    assert data["source"] == SOURCE and data["engine"] == ENGINE
    assert data["model"]["feedback"] and data["model"]["slots"] == 64
    if not smoke:
        assert data["device"] == "Tesla T4" and data["model"]["width"] == 384
        assert data["precision"]["effective"] == "ieee"
        matched(data["warmup"], 57)
    n = 2 if smoke else 32
    values = [matched(p, s, smoke) for p, s in zip(data["samples"], range(57, 57 + n), strict=True)]
    names = list(values[0][0])
    x = np.asarray([[[v[key] for key in names] for v in p] for p in values], dtype=float)
    assert np.isfinite(x).all()
    z = np.concatenate((x, x[:, 1:] - x[:, :1]), axis=1)
    boot = np.random.default_rng(2026122949).integers(n, size=(10000, n))
    center = z.mean(0)
    lo, hi = np.quantile(z[boot].mean(1), [0.025, 0.975], axis=0)
    stats = {
        name: {k: [float(arr[i, j]) for arr in (center, lo, hi)] for j, k in enumerate(names)}
        for i, name in enumerate(("uniform", "close", "difference"))
    }
    table = np.zeros((2, 2), dtype=int)
    for a, b in values:
        table[a["found"], b["found"]] += 1
    return dict(
        n=n,
        counts=table.tolist(),
        primary_rows=sum(p[0]["eligible"] for p in values),
        estimated=stats,
        max_bytes=x[:, :, names.index("bytes_held")].max(0).tolist(),
        max_peak=x[:, :, names.index("peak_mib")].max(0).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    assert __debug__
    with gzip.open(args.data) as f:
        print(json.dumps(check(json.load(f)), indent=2, allow_nan=False))
