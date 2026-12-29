"""Summarize all-exit choices and how often uniform screening misses a disagreement."""

from __future__ import annotations
import argparse
import gzip
import json
import math
from pathlib import Path
import statistics as st

SOURCE = "e7988135dab4fcf334695e1cc51eae40a972e64eafaed8d296c030a863833034"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def describe(row):
    rows = row["rows"]
    n = len(rows)
    summary = row["summary"]
    assert summary["eligible"] == n == len(row["table"])
    assert set(row["table"]) <= set(range(8))
    for count, depth, a, b, c, tv, err, actual in rows:
        assert count >= 2 and depth in (1, 2, 4)
        assert all(type(i) is int and 0 <= i < count for i in (a, b, c, actual))
        assert 0 <= tv <= 1.00001 and 0 <= err < 1e-3
    assert all(0 <= x < k and 0 <= y < k for k, x, y in row["probes"])
    assert sum(x != y for k, x, y in row["probes"]) == summary["disagreement_pairs"]

    def count(a, b):
        return sum(x[a] != x[b] for x in rows)

    d = count(2, 4)
    flips = sum(x[{1: 2, 2: 3, 4: 4}[x[1]]] != x[7] for x in rows)

    def none(k):
        return math.comb(n - d, k) / math.comb(n, k)

    return dict(
        total=n,
        different_14=d,
        different_12=count(2, 3),
        different_24=count(3, 4),
        fraction_14=d / n,
        variation=st.mean(x[5] for x in rows),
        max_error=max(x[6] for x in rows),
        changed_choice=flips,
        miss_four=none(4),
        screened=len(row["probes"]),
        hits=summary["disagreement_pairs"],
    )


def analyze(x, planning=None):
    assert x["source"] == SOURCE and x["engine"] == ENGINE and x["elapsed"] > 0
    assert x["model"]["slots"] == 64 and x["model"]["feedback"]
    cfg = x["config"]
    assert (
        cfg["seed"] == 17
        and cfg["branch_points"] == 2
        and cfg["plan_branches"]
        and cfg["finish_share"] == 1
    )
    steps, init = x["steps"], x["initial"]
    changes = []
    if planning is not None:
        assert x["gpu"] == "Tesla T4" and cfg["tables"] == 8 and x["model"]["width"] == 384
        assert [row["seed"] for row in init] == list(range(31, 39))
        assert [row["arm"] for row in steps] == ["early", "fast64", "learner", "early"]
        assert [row["update"] for row in steps] == [1, 2, 3, 4]
        for r in steps:
            base = next(
                v
                for v in planning
                if v["kind"] == "step" and (v["update"], v["arm"]) == (r["update"], r["arm"])
            )
            for k, val in r["summary"].items():
                if val != base[k]:
                    changes.append([r["update"], k, base[k], val])
            assert 1 <= len(r["probes"]) <= 4
        assert all(not r["probes"] for r in init)
    warmed = [describe(r) for r in steps]
    independent = [describe(r) for r in init]

    def spread(k):
        values = [row[k] for row in independent]
        return [st.mean(values), min(values), max(values)]

    return dict(
        steps=warmed,
        initial=independent,
        changes_from_original=changes,
        by_seed={k: spread(k) for k in ("fraction_14", "variation", "miss_four")},
        no_hits_if_fixed=math.prod(q["miss_four"] for q in warmed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("census", type=Path)
    p.add_argument("planning", type=Path, nargs="?")
    a = p.parse_args()
    assert __debug__
    x = json.loads(gzip.decompress(a.census.read_bytes()))
    assert a.planning or x["gpu"] == "cpu"
    planning = [json.loads(s) for s in a.planning.read_text().splitlines()] if a.planning else None
    print(json.dumps(analyze(x, planning), indent=2, allow_nan=False))
