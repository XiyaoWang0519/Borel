"""Validate a paired_probe JSONL and only then print timed rows."""

from collections import defaultdict
import json
from pathlib import Path
import sys

TARGET_FIELDS = (
    "rows",
    "main_trajectory",
    "branch_targets",
    "trajectory",
    "eligible",
    "pairs",
    "first_pairs",
    "full_pairs",
    "disagreement_pairs",
    "margin_pairs",
    "settled_pairs",
)
STEP_FIELDS = (
    *TARGET_FIELDS,
    "warmup",
    "precision",
    "depths",
    "reasoning_rows",
    "pair_bits",
    "buffer_bits",
    "rng_bits",
    "next_tables",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(entries):
    require(entries[0]["kind"] == "config" and entries[-1]["kind"] == "done", "incomplete benchmark")
    configs = entries[0]["configs"]
    control, batched = configs
    require(configs[control]["fast"] and not configs[control]["batch_branches"], "bad control")
    require(dict(configs[control], batch_branches=True) == configs[batched], "arm settings differ")
    grouped = defaultdict(dict)
    checks = []
    for row in entries:
        if row["kind"] == "verification":
            checks.append(row)
        if row["kind"] == "step":
            pair = grouped[row["update"]]
            require(row["arm"] in configs and row["arm"] not in pair, "duplicate or unknown arm")
            pair[row["arm"]] = row
    require(len(grouped) >= 2 and sorted(grouped) == list(range(1, len(grouped) + 1)), "missing steps")
    for step, pair in grouped.items():
        require(pair.keys() == configs.keys(), f"missing arm in update {step}")
        baseline, candidate = pair[control], pair[batched]
        for field in STEP_FIELDS:
            require(baseline[field] == candidate[field], f"update {step} differs in {field}")
        require(baseline["warmup"] == (step == 1), "warmup marker")
        lines = 2 * baseline["pairs"]
        require(
            lines > 0 and baseline["batch_lines"] == 0 and baseline["scalar_lines"] == lines,
            "control did not run scalar continuations",
        )
        require(
            candidate["batch_lines"] == lines and 0 <= candidate["scalar_lines"] <= lines,
            "candidate did not batch the expected lines",
        )
    require(len(checks) == 1, "expected --verify on update 2")
    check = checks[0]
    require(check["sample_arm"] == list(grouped[2])[-1], "verification did not use the final arm")
    expected = ("fast64", "learner") if configs[control]["fast_learner"] else ("reference", "fast64")
    require((check["baseline"], check["candidate"]) == expected, "unexpected replay arms")
    require(
        set(check["gradients"]) == {"actor", "critic", "aux"} and check["max_metric_delta"] < 1e-4,
        "missing or invalid gradient check",
    )
    for field in TARGET_FIELDS:
        require(
            check[field] == grouped[2][check["sample_arm"]][field], f"verification mismatch in {field}"
        )
    return {arm: [p[arm] for p in grouped.values() if not p[arm]["warmup"]] for arm in configs}


def report(path):
    data = validate(list(map(json.loads, Path(path).read_text().splitlines())))
    for arm, timed in data.items():
        values = {
            key: [t[key] for t in timed]
            for key in (
                "collect",
                "learn",
                "peak_mib",
                "retries",
                "pairs",
                "batch_lines",
                "scalar_lines",
            )
        }
        print(
            json.dumps(
                dict(
                    arm=arm,
                    rows_s=sum(t["rows"] for t in timed) / sum(t["seconds"] for t in timed),
                    **values,
                )
            )
        )


if __name__ == "__main__":
    report(sys.argv[1])
