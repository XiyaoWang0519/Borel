"""Count completed rounds and matches in each main comparison.

Run next to cumulative.csv and matched.json. All elapsed times refer to the
wall clock of the complete training process. A match spans multiple rounds.
"""
from collections import defaultdict
from pathlib import Path
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def completion(a, b, meta):
    rows = {}
    for key in ("same_decisions", "matched_wall"):
        if key not in meta["clock"]:
            continue
        n, m = meta["clock"][key]["updates"]
        x, y = a[n-1], b[m-1]
        work = {"updates": [n, m]}
        for field in ("rounds", "matches"):
            u, v = int(x[field]), int(y[field])
            rates = u / float(x["wall"]), v / float(y["wall"])
            work[field] = dict(counts=[u, v], per_second=np.round(rates, 5).tolist(),
                               throughput_change_pct=round(100*(rates[1]/rates[0]-1), 5),
                               count_change_pct=round(100*(v/u-1), 5))
        rows[key] = work
    rec = meta["periods"][0]
    low, high = rec["updates"]
    w = rec["block"]
    n = high - low + 1
    rng = np.random.default_rng(12112026)
    starts = rng.integers(n, size=(10000, -(-n//w)))
    ids = ((starts[..., None] + np.arange(w)) % n).reshape(len(starts), -1)[:, :n]

    def total(data, field):
        v = np.diff([float(r[field]) for r in data[low-2:high]])
        assert len(v) == n and v.min() >= 0
        return np.r_[v.sum(), v[ids].sum(axis=1)]

    timing = [total(data, "wall") for data in (a, b)]
    stats = {"window": [low, high], "block": w}
    for field in ("rounds", "matches"):
        x, y = (total(data, field) / dt for data, dt in zip((a, b), timing))
        effect = (y / x - 1) * 100
        stats[field] = {
            "rates": np.round([x[0], y[0]], 5).tolist(),
            "throughput_change_pct": np.round([effect[0], *np.quantile(effect[1:], [.025, .975])], 5).tolist()
        }
    rows["after_warmup"] = stats
    return rows


def main():
    metrics = defaultdict(list)
    with (ROOT / "cumulative.csv").open() as source:
        for r in csv.DictReader(source):
            metrics[r["tag"]].append(r)
    studies = json.loads((ROOT / "matched.json").read_text())
    result = {}
    for name in ("b6", "c1", "d1"):
        if name not in studies:
            continue
        a, b = studies[name]["clock"]["tags"]
        for tag in (a, b):
            assert all(int(r["update"]) == i for i, r in enumerate(metrics[tag], 1))
        result[name] = completion(metrics[a], metrics[b], studies[name])
    saved = ROOT / "completed.json"
    if saved.exists():
        existing = json.loads(saved.read_text())
        for k in existing:
            assert existing[k] == result[k]
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
