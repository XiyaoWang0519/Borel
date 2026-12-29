"""Verify fixed seat, counterbalanced pair reports. Recompute points before averaging."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from eval.paired import deal_scores, lineup_scores
from eval.pair_stats import bootstrap_interval, ladder_points
from plan import check, schedule, PLAYERS, LINEUPS

SEED = 2026122906
POLICY = {
    "sketch": "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d",
    "lemma": "832e7b61ff94e10349716e1024807dcd87a693a9e4ee240092485e4c51e29a16",
    "theorem": "1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
    "u16824": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "average": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
}
ARMS = [f"{p}{j}" for p in range(3) for j in range(3)]


def deals(n: int, seed: int, seen: set) -> str:
    rng = random.Random(seed)
    records = []
    for _ in range(2 * n):
        deck = [card for card in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = tuple(tuple(sorted(deck[i : i + 27])) for i in range(0, 108, 27))
        assert hands not in seen
        seen.add(hands)
        rng.randrange(4)  # Generated leader is replaced by seat zero.
        records.append([hands, 0, [0, 0], -1, 0, [-1] * 4])
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def verify(
    report: dict, arm: str, part: int, device: str, batch: int | None, expected: str
) -> np.ndarray:
    check(report, arm, part)
    players, n, _ = schedule(arm, part)
    assert report["deal_set_sha256"] == expected
    runtime = report["runtime"]
    assert runtime["policies"] == {k: POLICY[k] for k in players}
    assert runtime["precision"] == "highest" and runtime["device"] == device
    assert runtime["seconds"] > 0 and runtime["nvidia_tf32_override"] is None
    if device == "cuda":
        assert runtime["gpu"] and runtime["reserved_peak"] >= runtime["allocated_peak"] > 0
        assert batch in ((3,) if arm == "probe" else (16, 32, 64, 128))
    assert report["evaluator"] == dict(
        backend="batched" if batch else "scalar",
        device=device,
        batch_size=batch,
        workers=1,
        kv_cache=bool(batch),
    )
    scored = deal_scores(report)  # Includes finishing order, net levels, side and both legs.
    summary = report["duplicates"]
    legs = np.array(
        [[r["first"]["seat_return"][0], r["swapped"]["seat_return"][1]] for r in summary["results"]]
    )
    assert legs.shape == (n, 2)
    assert all(0 < g[k]["decisions"] <= 2000 for g in summary["results"] for k in ("first", "swapped"))
    assert (legs == 3).mean() == summary["double_win_rate"]
    assert (legs == -3).mean() == summary["opponent_double_win_rate"]
    np.testing.assert_array_equal(legs.mean(1), [scored.scores[i] for i in range(n)])
    points = ladder_points(legs.mean(1))
    for key, score in (("wins", 1), ("draws", 0.5), ("losses", 0)):
        assert np.sum(points == score) == report["pairs"][key]
    return legs


def read(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def controls(records: dict, seen: set) -> dict:
    digest = deals(4, 3292299000, seen)
    first = records["cpu-0"]
    for batch in (None, 3):
        report = records[f"cpu-{batch or 0}"]
        verify(report, "probe", 0, "cpu", batch, digest)
        assert first["duplicates"] == report["duplicates"] and first["pairs"] == report["pairs"]
    if "probe-0" not in records:
        return dict(cpu_pairs_checked=4)
    test = records["probe-0"]
    verify(test, "probe", 0, "cuda", 3, digest)
    return dict(
        cpu_pairs_checked=4,
        gpu_pairs_checked=4,
        unequal_legs=[
            [i, k]
            for i, (a, b) in enumerate(
                zip(first["duplicates"]["results"], test["duplicates"]["results"], strict=True)
            )
            for k in ("first", "swapped")
            if a[k] != b[k]
        ],
    )


def analyze(records: dict, verify_only: bool = False) -> dict:
    seen = set()
    checks = controls(records, seen)
    assert set(records) <= {"cpu-0", "cpu-3", "probe-0"} | {f"{a}-{i}" for a in ARMS for i in range(8)}
    samples, complete, incomplete = [], [], []
    for i in range(8):
        present = [a for a in ARMS if f"{a}-{i}" in records]
        if not present:
            continue
        digest = deals(256, 3292200000 + 1000 * i, seen)
        values = []
        for a in present:
            r = records[f"{a}-{i}"]
            values.append(verify(r, a, i, "cuda", r["evaluator"]["batch_size"], digest))
        if present != ARMS:
            incomplete.extend(f"{a}-{i}" for a in present)
            continue
        unit = np.asarray(values).reshape(3, 3, 256, 2)
        identities = []
        for p in range(3):
            score = lineup_scores([records[f"{p}{j}-{i}"] for j in range(3)])
            identities.append(score.identity)
            points = ladder_points(unit[p].mean(-1)).mean(0)
            np.testing.assert_array_equal(points, [score.pair_points[k] for k in range(256)])
        assert identities[0] == identities[1] == identities[2]
        samples.append(unit)
        complete.append(i)
    result = dict(checks=checks, complete=complete, incomplete=incomplete, distinct_deals=len(seen))
    if verify_only:
        return result
    assert complete and "probe-0" in records
    legs = np.concatenate(samples, axis=2)
    points = ladder_points(legs.mean(-1))
    values = dict(
        points=points,
        net=legs.mean(-1),
        first=(legs > 0).mean(-1),
        double_up=(legs == 3).mean(-1),
        double_down=(legs == -3).mean(-1),
    )

    def interval(x: np.ndarray) -> list:
        return [float(x.mean()), *bootstrap_interval(x, SEED, 10000, by_seat=True)]

    result["units"] = legs.shape[2]
    for p, b in [(0, None), (1, None), (2, None), (1, 0), (2, 0), (2, 1)]:
        name = PLAYERS[p] + ("" if b is None else "_minus_" + PLAYERS[b])
        rows = {k: v[p] if b is None else v[p] - v[b] for k, v in values.items()}
        # Each row of three lineups measures the same pair. Keep it together.
        result[name] = {k: interval(v.mean(0)) for k, v in rows.items()}
        result[name]["points_by_partner"] = {
            group[0]: interval(x) for group, x in zip(LINEUPS, rows["points"], strict=True)
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="directory containing control/ and results/, or .json.gz")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--combine", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    if args.input.is_dir():
        data = {
            f.name[:-8]: read(f)
            for key in ("control", "results")
            for f in sorted((args.input / key).glob("*.json.gz"))
        }
    else:
        data = read(args.input)
    print(json.dumps(analyze(data, args.verify_only), allow_nan=False, indent=2))
    if args.combine:
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        with args.combine.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0))
