"""Check row arithmetic and array bytes. Replayed streams must match except for CPU time."""

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def lines(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text().splitlines()]


def inspect(item: dict) -> None:
    n = item["rows"]
    k = item["candidates"]
    assert 0 <= item["samples"] <= n <= k
    # Ten int64 fields, logp, observation, hidden cards and candidates.
    core = n * (10 * 8 + 4 + 1849 + 162) + 154 * k
    # cand_start is derived and only occurs once in either implementation.
    assert item["arrays"] == [2 * core + 8 * n, core + 8 * n]
    assert re.fullmatch("[0-9a-f]{64}", item["sha256"])


def main() -> None:
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, help="optional output of comparison.py")
    args = p.parse_args()
    rows = lines(ROOT / "streams.jsonl")
    if args.replay is not None:
        actual = lines(args.replay)
        for a, b in zip(actual, rows, strict=True):
            assert a | {"buffer_cpu": None} == b | {"buffer_cpu": None}
    assert len(rows) == 8
    for i, item in enumerate(rows):
        assert item["seed"] == 3294800000 + i // 4 and item["update"] == i % 4
        assert item["decisions"] == 8192 and 0 < item["fresh"] <= item["decisions"]
        assert len(item["buffer_cpu"]) == 2 and all(
            math.isfinite(v) and v > 0 for v in item["buffer_cpu"]
        )
        previous = rows[i - 1]["carried"]["rows"] if item["update"] else 0
        inspect(item["final"])
        inspect(item["carried"])
        assert item["fresh"] + previous == item["final"]["rows"]
        assert item["final"]["rows"] - item["final"]["samples"] == item["carried"]["rows"]
        assert item["carried"]["samples"] == 0
    updates = lines(ROOT / "updates.jsonl")
    assert [row["name"] for row in updates] == ["grid", "exchange", "vrpo"]
    for row in updates:
        assert len(row["samples"]) == 2 and min(row["samples"]) > 0
        assert 0 < row["arrays"] < row["bytes"]
    for stage, expected in (("old", [6, 6, 5, 6]), ("new", [4, 4, 4, 4])):
        raw = (ROOT / f"failure-{stage}.txt").read_text().splitlines()
        assert len(raw) == 8
        for line, count in zip(raw[1::2], expected, strict=True):
            n, samples = line.split(" ", 1)
            assert n == "4" and len(json.loads(samples)) == count
            if stage == "new":
                assert json.loads(samples) == [0, 2, 1, 3]
    result = {k: sum(r[k] for r in rows) for k in ("decisions", "rounds", "fresh")}
    result.update(
        samples=sum(r["final"]["samples"] for r in rows),
        arrays=sum(r["arrays"] for r in updates),
        compared_bytes=sum(r["bytes"] for r in updates),
    )
    for phase in ("final", "carried"):
        before, after = zip(*(r[phase]["arrays"] for r in rows), strict=True)
        result[phase] = dict(
            before=[min(before), max(before)],
            after=[min(after), max(after)],
            saved=[a - b for a, b in zip(before, after, strict=True)],
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
