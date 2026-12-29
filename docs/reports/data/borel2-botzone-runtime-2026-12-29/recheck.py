"""Paired process times for fixed Botzone requests. Only NumPy is required."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 2026122908
TYPES = ("ordinary", "tail", "synthetic")
MODELS = ("plain", "compact", "theorem")


def paired(rows: list, key: str) -> dict:
    times = np.array(
        [[[row[version][key] for version in ("old", "new")] for row in pair] for pair in rows]
    )
    assert times.shape == (len(rows), 2, 2) and np.all(times > 0)
    means = times.mean(1)
    index = np.random.default_rng(SEED).integers(len(rows), size=(10_000, len(rows)))
    old, new = means[index].mean(axis=1).T
    return dict(
        mean_s=means.mean(0).tolist(),
        median_s=np.median(means, axis=0).tolist(),
        largest_pair_mean_s=means.max(0).tolist(),
        max_s=times.max((0, 1)).tolist(),
        over6_runs=(times > 6).sum((0, 1)).tolist(),
        over6_hands=(means > 6).sum(0).tolist(),
        saved_s=float((means[:, 0] - means[:, 1]).mean()),
        saved_s_ci95=np.quantile(old - new, [0.025, 0.975]).tolist(),
        reduction=float(1 - means[:, 1].sum() / means[:, 0].sum()),
        reduction_ci95=np.quantile(1 - new / old, [0.025, 0.975]).tolist(),
        faster=int((means[:, 0] > means[:, 1]).sum()),
    )


def summary(sizes: dict, runs: list, packets: dict, models: tuple) -> dict:
    groups = defaultdict(list)
    for r in runs:
        model, kind, i = r["model"], r["kind"], r["index"]
        assert kind in TYPES and model in models
        assert r["trace"] is (r["rep"] == 2)
        assert r["old"]["core"] == r["new"]["core"] == "Haswell"
        assert r["old"]["response"] == r["new"]["response"]
        if r["trace"]:
            assert r["old"]["sha256"] == r["new"]["sha256"] and len(r["old"]["sha256"]) == 64
        assert packets[kind, i] == r["n"]
        groups[(model, kind, i)].append(r)
    result = {}
    assert set(sizes) == set(models) and len(groups) == len(models) * 35
    for key, reps in groups.items():
        assert [r["rep"] for r in reps] == [0, 1, 2]
        assert sorted(r["first"] for r in reps[:2]) == [0, 1]
        assert len({r["n"] for r in reps}) == 1
        assert all(r["old"]["response"] == reps[0]["old"]["response"] for r in reps)
    for model, files in sizes.items():
        assert len(files) == 2 and all("bot.py" in x and len(x) == 9 for x in files)
        result[model] = dict(
            weights_bytes=[sum(v[0] for k, v in x.items() if k.endswith(".npz")) for x in files]
        )
        for name, count in zip(TYPES, (12, 20, 3), strict=True):
            parts = [v[:2] for (m, group, _), v in groups.items() if m == model and group == name]
            assert len(parts) == count
            moves = [v[0]["n"] for v in parts]
            result[model][name] = dict(
                hands=len(parts),
                candidates=[min(moves), max(moves)],
                scores=sum(moves),
                cpu=paired(parts, "cpu"),
                wall=paired(parts, "wall"),
                hwm_mib=[max(r[c]["hwm"] for p in parts for r in p) for c in ("old", "new")],
            )
    assert all(
        len({group[0]["n"] for (m, name, j), group in groups.items() if name == t and i == j}) == 1
        for _, t, i in groups
    )
    return result


def check_judge(runs: list) -> dict:
    assert len(runs) == 3
    keys = ("seat", "r", "prefix", "n", "torch", "numpy", "margin")
    for run in runs:
        assert run["source"] == run["source_end"]
        assert run["checkpoint"] == runs[0]["checkpoint"] and run["digest"] == runs[0]["digest"]
        info = run["report"]
        assert info["games"] == 60 and info["seed"] == 3374400000
        assert not info["illegal"] and not info["note_samples"]
        assert info["team_a_returns"] == runs[0]["report"]["team_a_returns"]
        assert info["counts"]["agree_same"] == len(run["rows"]) == run["decisions"]
        for before, row in zip(runs[0]["rows"], run["rows"], strict=True):
            assert all(before[k] == row[k] for k in keys)
            assert 0 <= row["torch"] == row["numpy"] < row["n"]
            assert np.isfinite(row["delta"]) and row["delta"] >= 0
        assert sum(r["n"] for r in run["rows"]) == run["candidates"]
        assert max(r["delta"] for r in run["rows"]) == run["max_difference"]
    return dict(
        decisions=run["decisions"],
        scores=run["candidates"],
        max_gap_from_torch=[r["max_difference"] for r in runs],
        min_margin=min(r["margin"] for r in run["rows"]),
    )


def extra_checks(records: list) -> dict:
    assert len(records) == 34
    (case,) = [r for r in records if "matrix" in r]
    assert case["response"] == case["other_response"]
    assert case["trace"][2:] == case["other_trace"][2:]
    scores = []
    for field, raw in zip(("trace", "other_trace"), case["matrix"], strict=True):
        data = base64.b64decode(raw, validate=True)
        count, sha, first, _ = case[field]
        assert hashlib.sha256(data).hexdigest() == sha
        scores.append(np.frombuffer(data, "<f4"))
        assert len(scores[-1]) == count == case["case"][0] == 9473
        assert scores[-1].argmax() == first
    return dict(
        checked=len(records),
        scores=sum(row["trace"][0] for row in records),
        rejected_changes=int((scores[0].view("<u4") != scores[1].view("<u4")).sum()),
    )


def check(path: Path) -> dict:
    with gzip.open(path) as stream:
        data = json.load(stream)
    pairs = data["pairs"]
    assert set(pairs) == {"cold", "combo", "rank", "trials", "confirm"}
    by_case = {(kind, i): n for kind, i, n, _ in data["packets"]}
    assert len(by_case) == len(data["packets"]) == 35
    result = dict(judge=check_judge(data["judge"]), extra=extra_checks(data["extra"]))
    traces = {}
    assert pairs["trials"]["inputs"]["theorem"][0] == pairs["rank"]["inputs"]["theorem"][1]
    prototype = pairs["trials"]["inputs"]["theorem"][1]
    initial, release = pairs["confirm"]["inputs"]["theorem"]
    assert prototype["bot.py"] == release["bot.py"]
    for key, item in initial.items():
        if key != "bot.py":
            assert item == pairs["rank"]["inputs"]["theorem"][1][key]
    for name in ("cold", "combo", "rank", "trials", "confirm"):
        pair = pairs[name]
        models = ("theorem",) if name in ("trials", "confirm") else MODELS
        if models == MODELS:
            for model in models:
                assert pair["inputs"][model][0] == pairs["cold"]["inputs"][model][0]
        result[name] = summary(pair["inputs"], pair["runs"], by_case, models)
        for row in pair["runs"]:
            if row["trace"]:
                key = row["model"], row["kind"], row["index"]
                assert traces.setdefault(key, row["old"]) == row["new"]
    assert all(traces["plain", *k] == traces["compact", *k] for k in by_case)
    weights = data["weights"]
    assert len(weights) == 4
    for (a, b), count in zip((weights[:2], weights[2:]), (743, 636), strict=True):
        assert {(r["python"], r["numpy"]) for r in (a, b)} == {("3.12.3", "2.5.5"), ("3.6.5", "1.19.5")}
        assert a["arrays"] == b["arrays"] == count
        assert a["packed"] == b["packed"] > 0
        assert a["raw"] == b["raw"] and a["decoded"] == b["decoded"]
    result["weights"] = weights
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.path), allow_nan=False, indent=2))
