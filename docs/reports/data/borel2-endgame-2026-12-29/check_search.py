"""Recompute timing intervals and compare branch decisions without a model."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def quantiles(values, sample):
    center = values.sum(0)
    draws = values[sample].sum(1)
    ratio = 1 - draws[:, 1] / draws[:, 0]
    return dict(
        off=float(center[0]),
        on=float(center[1]),
        saving=[float(1 - center[1] / center[0]), *np.quantile(ratio, [0.025, 0.975]).tolist()],
    )


def report(records: list[dict]) -> dict:
    assert len(records) == 48
    rng = np.random.default_rng(2026122955)
    sample = rng.integers(12, size=(10000, 12, 4)) * 4 + np.arange(4)
    combined = sample.reshape(10000, 48)
    times = {key: np.empty((48, 2)) for key in ("cpu", "wall")}
    totals = Counter()
    deviations = []
    max_error = 0
    min_margin = None
    for index, item in enumerate(records):
        assert item["index"] == index and item["round"] == index % 4
        assert item["seed"] == 3294200000 + index + 48 * item["skipped"]
        assert item["sample_seed"] == 3294300000 + index
        assert len(item["public"]) == 64 and item["prefix"] > 0
        timed = item["timed"]
        assert [v["kv"] for v in timed] == (
            [False, True, True, False] if index % 2 == 0 else [True, False, False, True]
        )
        for key, values in times.items():
            for mode in [0, 1]:
                values[index, mode] = sum(v[key] for v in timed if v["kv"] == mode)
                assert np.isfinite(values[index, mode]) and values[index, mode] > 0
        traces = item["traces"]
        assert [t["kv"] for t in traces] == [False, True, True]
        left, right, other = traces
        totals["retry_seeds"] += item["skipped"]
        totals["altered_hands"] += int(item["replaced"])
        assert len({t["rng"] for t in timed + traces}) == 1
        compare = {}
        for trace in timed + traces:
            r = trace["result"]
            assert (
                0 < r["unseen"] <= 12
                and r["legal_actions"] >= 3
                and r["candidates"] == len(r["means"]) == 3
            )
            assert r["worlds"] == 4 and not r["budget_exhausted"] and r["sampler"] == "conditional"
            assert all(np.isfinite(x) and -3 <= x <= 3 and round(4 * x) == 4 * x for x in r["means"])
        for trace in traces:
            assert len(trace["worlds"]) == 4 and len(trace["belief"]) == 64
            rows = trace["rows"]
            assert rows[0][1] == trace["result"]["baseline"]
            for key, choice, scores in rows:
                assert len(key) == 64 and len(scores) > 1
                assert np.isfinite(scores).all() and int(np.argmax(scores)) == choice
        for k, ok in {
            "off_stable": all(t["result"] == left["result"] for t in timed if not t["kv"]),
            "on_stable": all(t["result"] == right["result"] for t in timed if t["kv"]),
            "same_root": left["result"] == right["result"],
            "same_worlds": left["worlds"] == right["worlds"] and left["belief"] == right["belief"],
            "same_after_redeal": right == other,
            "same_inputs": [v[0] for v in left["rows"]] == [v[0] for v in right["rows"]],
            "same_choices": [v[1] for v in left["rows"]] == [v[1] for v in right["rows"]],
        }.items():
            totals[k] += int(ok)
            if not ok:
                compare[k] = False
        rewards = right["result"]["means"]
        gain = max(rewards) - rewards[0]
        totals["varying_returns"] += int(len(set(rewards)) > 1)
        totals["better_mean"] += int(gain > 0)
        totals["clears_half_level"] += int(gain >= 0.5)
        totals["clears_prior"] += int(gain > np.log(0.70 / 0.15))
        totals["rows_off"] += len(left["rows"])
        totals["rows_on"] += len(right["rows"])
        totals["root_overrides"] += int(right["result"]["choice"] != right["result"]["baseline"])
        totals["candidates_off"] += sum(len(v[2]) for v in left["rows"])
        totals["candidates_on"] += sum(len(v[2]) for v in right["rows"])
        for row, (a, b) in enumerate(zip(left["rows"], right["rows"])):
            if a[0] != b[0]:
                continue
            assert len(a[2]) == len(b[2])
            totals["comparable_rows"] += 1
            totals["comparable_scores"] += len(a[2])
            totals["different_argmax"] += int(a[1] != b[1])
            if a[1] != b[1] and "first_flip" not in compare:
                compare["first_flip"] = [row, a, b]
            max_error = max(max_error, float(np.max(np.abs(np.subtract(a[2], b[2])))))
            ordered = sorted(a[2], reverse=True)
            margin = ordered[0] - ordered[1]
            min_margin = margin if min_margin is None else min(min_margin, margin)
        if compare:
            deviations.append({"index": index, **compare})
    return dict(
        n=len(records),
        totals=totals,
        max_difference=max_error,
        minimum_gap=min_margin,
        issues=deviations,
        total={k: quantiles(v, combined) for k, v in times.items()},
        rounds=[
            {k: quantiles(v[r::4], sample[:, :, r] // 4) for k, v in times.items()} for r in range(4)
        ],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--pack", type=Path, help="Create a new gzip archive from 48 part files")
    args = ap.parse_args()
    assert __debug__
    if args.pack:
        rows = [read(args.pack / f"part-{i:02d}.json.gz") for i in range(48)]
        result = report(rows)
        with args.data.open("xb") as out:
            out.write(
                gzip.compress(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
            )
    else:
        result = report(read(args.data))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
