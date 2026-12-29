"""Keep the failed bytewise check separate from a three-way reproducibility control."""

from __future__ import annotations

from base64 import b64decode
import argparse
import json
import math
from pathlib import Path

import numpy as np

from check_probe import STEP_FIELDS, TARGET_FIELDS, validate

SOURCE = "d14c5a1f5a6f9c1b5c35f6a774a41310a806180fc1575bb04dda8f0eddecc1a5"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def read(folder, name):
    rows = list(map(json.loads, (folder / name).read_text().splitlines()))
    assert rows[0]["source"] == SOURCE and rows[0]["engine"] == ENGINE
    assert rows[0]["torch"] == "2.14.1+cu130" and rows[0].get("gpu", rows[0].get("device")) == "Tesla T4"
    return rows


def pairs(a, b, count, *, duplicate=False):
    assert a["precision"] == b["precision"] == "ieee" and a["pairs"] == b["pairs"] == count
    assert a["scalar_lines"] == 2 * count and not a["batch_lines"]
    if duplicate:
        assert b["scalar_lines"] == 2 * count and not b["batch_lines"]
    else:
        assert b["batch_lines"] == 2 * count and 0 <= b["scalar_lines"] <= 2 * count


def timed(folder, case, count):
    data = read(folder, case + ".jsonl")
    try:
        validate(data)
    except ValueError as err:
        assert str(err) == "update 1 differs in buffer_bits"
    else:
        raise ValueError("the original failure was not reproduced")
    assert data[-1]["kind"] == "done"
    configs = data[0]["configs"]
    arms = list(configs)
    assert len(arms) == 2
    assert dict(configs[arms[0]], batch_branches=True) == configs[arms[1]]
    steps = [r for r in data if r["kind"] == "step"]
    (verification,) = [r for r in data if r["kind"] == "verification"]
    assert verification["sample_arm"] == steps[3]["arm"]
    assert all(verification[k] == steps[3][k] for k in TARGET_FIELDS)
    assert verification["max_metric_delta"] < 1e-4
    assert set(verification["gradients"]) == {"actor", "critic", "aux"}
    assert len(steps) == 10
    mismatch = []
    records = []
    for i in range(5):
        a, b = steps[2 * i : 2 * i + 2][:: 1 if i % 2 == 0 else -1]
        assert [a["arm"], b["arm"]] == arms
        assert a["update"] == b["update"] == i + 1 and a["warmup"] == (i == 0)
        pairs(a, b, count)
        assert all(a[key] == b[key] for key in STEP_FIELDS if key != "buffer_bits")
        if a["buffer_bits"] != b["buffer_bits"]:
            mismatch.append(i + 1)
        if i:
            records.append((a, b))
    assert mismatch
    assert all(not r["retries"] for r in steps)
    report = dict(
        mismatch_updates=mismatch,
        replayed=[r["scalar_lines"] for r in steps if r["arm"] == arms[1]],
        post_warmup_pairs=sum(a["pairs"] for a, b in records),
        post_warmup_disagreements=sum(a["disagreement_pairs"] for a, b in records),
        rows=sum(a["rows"] for a, b in records),
    )
    for key in ("seconds", "collect", "learn", "peak_mib"):
        values = np.array([[a[key], b[key]] for a, b in records])
        assert np.isfinite(values).all() and (values > 0).all()
        gain = 1 - values[:, 1] / values[:, 0]
        report[key] = dict(
            values=values.tolist(),
            relative_reduction=float(1 - values[:, 1].sum() / values[:, 0].sum()),
            range=[float(gain.min()), float(gain.max())],
        )
    report["rows_per_second"] = (report["rows"] / np.sum(report["seconds"]["values"], axis=0)).tolist()
    return configs[arms[0]], report


def check(folder, case, deterministic, config, count):
    data = read(folder, case + "-" + str(int(deterministic)) + ".jsonl")
    head = data[0]
    assert head["case"] == case and head["steps"] == 5 and head["deterministic"] is deterministic
    assert data[-1]["done"] and len(data) == 17
    arms = ["original", "duplicate", "batch"]
    assert head["configs"] == dict(
        original=config, duplicate=config, batch=dict(config, batch_branches=True)
    )
    result = {}
    for other in arms[1:]:
        changed = total = 0
        maximum = norm = param = 0.0
        affected = []
        for i in range(5):
            group = data[1 + 3 * i : 4 + 3 * i]
            offset = i % 3
            assert [v["arm"] for v in group] == arms[offset:] + arms[:offset]
            x, y = (next(v for v in group if v["arm"] == k) for k in ("original", other))
            assert x["update"] == y["update"] == i + 1
            pairs(x, y, count, duplicate=other == "duplicate")
            assert all(x[k] == y[k] for k in STEP_FIELDS if k not in ("buffer_bits", "warmup"))
            assert x["rest"] == y["rest"] and len(bytes.fromhex(x["rest"])) == 32
            a, b = (np.frombuffer(b64decode(z["logp"], validate=True), dtype="<f4") for z in (x, y))
            assert np.isfinite(a).all() and np.isfinite(b).all() and len(a) == len(b) == x["rows"]
            assert (a.tobytes() == b.tobytes()) == (x["buffer_bits"] == y["buffer_bits"])
            differing = int((a.view("<u4") != b.view("<u4")).sum())
            if differing:
                affected.append(i + 1)
            changed += differing
            total += len(a)
            maximum = max(maximum, float(abs(a - b).max()))
            assert set(y["vs_original"]) == {"actor", "critic", "aux"}
            for diff in y["vs_original"].values():
                assert all(math.isfinite(val) for val in diff.values())
                param = max(param, diff["maximum"])
                norm = max(norm, diff["relative"])
        result[other] = dict(
            total=total,
            logp_rows=changed,
            updates=affected,
            max_abs_logp=maximum,
            max_abs_parameter=param,
            max_relative_norm=norm,
        )
        if deterministic:
            assert changed == 0 and param == norm == 0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--case", choices=("branch_many", "branch_one"))
    args = p.parse_args()
    assert __debug__
    result = {}
    for key, count in [("branch_many", 4), ("branch_one", 1)]:
        if args.case and key != args.case:
            continue
        config, timing = timed(args.folder, key, count)
        result[key] = dict(
            timing=timing,
            ordinary=check(args.folder, key, False, config, count),
            deterministic=check(args.folder, key, True, config, count),
        )
    print(json.dumps(result, indent=2, allow_nan=False))
