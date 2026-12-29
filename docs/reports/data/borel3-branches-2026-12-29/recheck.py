"""Review a fixed Borel 3 GPU benchmark. Only JSON, no CUDA or torch required."""

from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import statistics

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SOURCE = "e7988135dab4fcf334695e1cc51eae40a972e64eafaed8d296c030a863833034"
VECTOR = "d14c5a1f5a6f9c1b5c35f6a774a41310a806180fc1575bb04dda8f0eddecc1a5"
OLD = "903fcf75f8428e22caf5af5497a70185ed6b185206679d0de1c1594706008881"
NEW = "9916f3f4b8c9112148f758964b33f51fd30ccc2e8df84512196146966cd99e3e"
CONTROLS = {
    "ordinary": (False, 1, 0.1),
    "planning": (True, 2, 1.0),
    "control": (True, 0, 1.0),
    "branch_many": (True, 4, 0.25),
    "branch_one": (False, 1, 0.1),
}
MEASURES = (
    "main_trajectory",
    "branch_targets",
    "trajectory",
    "eligible",
    "rows",
    "pairs",
    "first_pairs",
    "full_pairs",
    "disagreement_pairs",
    "margin_pairs",
    "settled_pairs",
)
TESTS = ("rng", "candidate", "graphs", "triton", "grid", "snapshot")


def read(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def spread(values):
    values = list(values)
    assert values and all(math.isfinite(v) for v in values)
    return [statistics.mean(values), min(values), max(values)]


def memory(rows: list, cpu=False):
    c = rows[0]
    assert c["kind"] == "config" and c["seed"] == 3628 and c["count"] == 5272
    assert c["device"] == ("cpu" if cpu else "cuda") and c["precision"]["effective"] == "ieee"
    assert c["source"] == SOURCE and c["engine"] == ENGINE and c["before"] == OLD and c["after"] == NEW
    sequence = [0, 1] * 4
    random.Random(2026122907).shuffle(sequence)
    assert c["order"] == sequence
    iter_rows = iter(rows[1:])
    report = {}
    for feedback in (False, True):
        actor = next(iter_rows)
        assert actor["kind"] == "actor" and actor["model"]["feedback"] == feedback
        assert actor["model"]["width"] == 384 and actor["model"]["slots"] == 64
        measures = defaultdict(list)
        errors = defaultdict(list)
        fingerprints = defaultdict(set)
        for i, first in enumerate([0] + ([] if cpu else sequence), -1):
            sample = {}
            for j in (first, 1 - first):
                r = next(iter_rows)
                assert r["kind"] == "sample" and r["feedback"] == feedback
                assert r["candidate"] == bool(j) and r["i"] == i
                assert r["seconds"] > 0 and r["active"] > 0 and math.isfinite(r["loss"])
                for group in ("outputs", "gradients"):
                    fingerprints[group].add(r[group])
                    for key, number in r["errors"][group].items():
                        errors[group + "_" + key].append(number)
                if not cpu:
                    assert 0 < r["base"] <= r["live"] <= r["peak_forward"] <= r["peak"] <= r["reserved"]
                sample[j] = r
            assert abs(sample[1]["loss"] - sample[0]["loss"]) < 1e-4
            assert sample[1]["active"] == sample[0]["active"]
            if i < 0:
                continue
            for metric in ("base", "live", "peak_forward", "peak", "reserved", "retries", "seconds"):
                divisor = 1 if metric in ("seconds", "retries") else 2**20
                a, b = [sample[j][metric] / divisor for j in (0, 1)]
                measures["old_" + metric].append(a)
                measures["new_" + metric].append(b)
                measures["saved_" + metric].append(a - b)
        report[str(feedback)] = dict(
            measured={k: spread(v) for k, v in measures.items()},
            active=sample[0]["active"],
            max_errors={k: max(v) for k, v in errors.items()},
            distinct={k: len(v) for k, v in fingerprints.items()},
        )
    assert next(iter_rows)["kind"] == "done" and next(iter_rows, None) is None
    return report


def training(rows: list, name: str):
    vector = name.startswith("branch_")
    arms = ["early", "early_batch_branches"] if vector else ["fast64", "learner", "early"]
    steps = 5 if vector else 4
    planning, pairs, finish = CONTROLS[name]
    cfg = rows[0]
    assert cfg["kind"] == "config" and rows[-1]["kind"] == "done"
    assert cfg["source"] == (VECTOR if vector else SOURCE) and cfg["engine"] == ENGINE
    assert cfg["initial_precision"]["effective"] == "ieee" and cfg["model"]["feedback"] == planning
    assert cfg["model"]["slots"] == 64 and cfg["model"]["width"] == 384
    assert list(cfg["configs"]) == arms
    for arm, setting in cfg["configs"].items():
        assert setting["tables"] == 8 and setting["seed"] == 17 and setting["depth"] == 0
        assert setting["fast"] and not setting["tf32"] and setting["epochs"] == 2
        assert setting["fast_learner"] == (arm != "fast64") and setting["early_exit"] == arm.startswith(
            "early"
        )
        assert setting["branch_points"] == pairs and setting["finish_share"] == finish
        assert setting["plan_branches"] == planning and setting.get(
            "batch_branches", False
        ) == arm.endswith("_branches")
    steps_by_id = defaultdict(dict)
    verify = []
    for r in rows[1:-1]:
        if r["kind"] == "verification":
            verify.append(r)
            continue
        assert r["kind"] == "step" and r["arm"] not in steps_by_id[r["update"]]
        assert r["warmup"] == (r["update"] == 1) and r["precision"] == "ieee"
        assert r["weight_change"] > 0 and r["replay_error"] < 1e-3
        assert r["rows"] == r["eligible"] == sum(r["depths"].values())
        assert r["pairs"] == pairs and r["full_pairs"] <= r["settled_pairs"] <= pairs
        if finish == 1:
            assert r["full_pairs"] == pairs
        if not planning:
            assert not r["disagreement_pairs"]
        assert r["margin_pairs"] == (r["full_pairs"] if planning else r["settled_pairs"])
        assert (
            0 < r["learn"] and 0 < r["collect"] and math.isclose(r["seconds"], r["learn"] + r["collect"])
        )
        assert 0 < r["peak_mib"] <= r["reserved_mib"] and math.isclose(
            r["rows_s"], r["rows"] / r["seconds"]
        )
        steps_by_id[r["update"]][r["arm"]] = r
    assert list(steps_by_id) == list(range(1, steps + 1))
    (check,) = verify
    assert check["max_metric_delta"] < 1e-4
    assert (check["baseline"], check["candidate"]) == ("fast64", "learner")
    assert set(check["gradients"]) == {"actor", "critic", "aux"}
    assert check["sample_arm"] == list(steps_by_id[2])[-1]
    assert all(check[k] == steps_by_id[2][check["sample_arm"]][k] for k in MEASURES)
    differences = {}
    for i, group in steps_by_id.items():
        j = (i - 1) % len(arms)
        assert list(group) == arms[j:] + arms[:j]
        fields = list(MEASURES) + ["depths", "moves", "max_moves"]
        if vector:
            fields += ["reasoning_rows", "pair_bits", "buffer_bits", "rng_bits", "next_tables"]
            control, candidate = [group[a] for a in arms]
            assert control["batch_lines"] == 0 and control["scalar_lines"] == 2 * pairs
            assert candidate["batch_lines"] == 2 * pairs and 0 <= candidate["scalar_lines"] <= 2 * pairs
        unequal = [k for k in fields if any(r[k] != group[arms[0]][k] for r in group.values())]
        if unequal:
            differences[i] = unequal
    result = dict(
        gpu=cfg["gpu"],
        verification=check["gradients"],
        max_metric_delta=check["max_metric_delta"],
        differences=differences,
        arms={},
    )
    for arm in arms:
        step = [x[arm] for x in steps_by_id.values() if not x[arm]["warmup"]]
        summary = {
            k: spread(r[k] for r in step)
            for k in (
                "collect",
                "learn",
                "seconds",
                "rows_s",
                "peak_mib",
                "reserved_mib",
                "retries",
                "replay_error",
                "reasoning_rows",
            )
        }
        summary["effective_rows_s"] = sum(r["rows"] for r in step) / sum(r["seconds"] for r in step)
        summary["totals"] = {
            k: sum(r[k] for r in step)
            for k in (
                "rows",
                "pairs",
                "disagreement_pairs",
                "first_pairs",
                "full_pairs",
                "settled_pairs",
                "margin_pairs",
                "moves",
            )
        }
        if vector:
            summary["totals"].update(
                {k: sum(r[k] for r in step) for k in ("batch_lines", "scalar_lines")}
            )
        result["arms"][arm] = summary
    return result


def tests(rows, name):
    (r,) = rows
    assert r["case"] == name and r["engine"] == ENGINE and r["source"] == SOURCE
    assert r["gpu"] == "Tesla T4" and r["torch"] == "2.14.1+cu130"
    assert r["cuda"] == "13.0" and r["seconds"] > 0
    footer = (r["stdout"].strip() or r["stderr"].strip()).splitlines()[-1]
    passed = re.search(r"(\d+) passed", footer)
    skipped = re.search(r"(\d+) skipped", footer)
    return dict(
        status=r["status"],
        passed=int(passed[1]) if passed else 0,
        skipped=int(skipped[1]) if skipped else 0,
        footer=footer,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        result = memory(read(args.path), True)
    elif args.path.is_file():
        name = args.path.stem
        content = read(args.path)
        result = (
            memory(content)
            if name == "memory"
            else tests(content, name)
            if name in TESTS
            else training(content, name)
        )
    else:
        result = {}
        for name in ["memory", *CONTROLS, *TESTS]:
            path = args.path / (name + ".jsonl")
            if path.exists():
                content = read(path)
                result[name] = (
                    memory(content)
                    if name == "memory"
                    else tests(content, name)
                    if name in TESTS
                    else training(content, name)
                )
            else:
                result[name] = None
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
