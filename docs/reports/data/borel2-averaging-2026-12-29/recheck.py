"""Validate each duplicate leg and match pair, then bootstrap the predeclared contrasts.

Run at the repository root with PYTHONPATH=. and NumPy. No model or engine is needed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from eval.paired import deal_scores
from eval.pair_stats import bootstrap_interval, ladder_points, match_pair_score
from plan import ENGINE, POLICIES, SOURCE, schedule as gpu_schedule


CPU_SOURCE = "3ed61b208ff78255fdbc029358501e0000abd778f44229a1564717d4e1be357a"
SEED = 2026122901
SAMPLES = 10000
FILES = {
    "early": "5e1110da9045f0ad5b289fa8975079d7aa72cffad2cff9c7ef7484f459c01df9",
    "latest": "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631",
    "average": "17824ad09f6b3cde743ea1d4d25e01c780c4858d41751336ddffb2923d393633",
    "late": "af70d7e0ec43bb11e9c4ea36f79a34b3b02a57b248d96687a671e157693c80a6",
    "theorem": "4e80cc9e16134f0d9840b499d8f745ac2446a047f19296bd43a0a3cbc4b54a9f",
    "roll": "65d6ab900ab3fca81d909cc83d41fa90bc57193d1ceb74e1fa0feabe0a93347f",
}
POLICY = POLICIES
ARMS = ("direct", "late", "average", "versus", "current", "latest", "roll", "early", "rollprior")


def schedule(arm, part):
    if arm == "roll":
        assert 0 <= part < 64
        return "roll", "latest", 64, 0, 3295700000 + 1000 * part
    return gpu_schedule(arm, part)


def hands_digest(n, seed, seen):
    """Regenerate the exact order and hash of house deals without importing gd."""
    rng = random.Random(seed)
    deals = []
    for _ in range(n):
        deck = [c for c in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        key = bytes(c for hand in hands for c in hand)
        assert key not in seen
        seen.add(key)
        level, leader = rng.randrange(13), rng.randrange(4)
        deals.append([hands, level, [level, level], -1, leader, [-1] * 4])
    return hashlib.sha256(json.dumps(deals, separators=(",", ":")).encode()).hexdigest()


def check(record, arm, part):
    a, b, n, m, seed = schedule(arm, part)
    for side, name in (("candidate", a), ("baseline", b)):
        assert record[side + "_sha256"] == FILES[name]
        assert record[side + "_policy_id"] == POLICY[name]
    assert record["engine_digest"] == ENGINE and record["excluded_deals"] == 0
    assert record["seed"] == seed and record["deals"] == n
    ev, run = record["evaluator"], record["runtime"]
    assert ev["kv_cache"] is True and ev["backend"] == "batched" and ev["torch_threads"] == 1
    assert run["precision"] == "highest"
    if arm == "roll":
        assert ev["device"] == "cpu" and ev["batch_size"] == 16 and ev["source_sha256"] == CPU_SOURCE
        assert min(run[k] for k in ("cpu_s", "wall_s", "max_kib")) > 0
    else:
        assert ev["device"] == "cuda" and ev["source_sha256"] == SOURCE
        assert ev["batch_size"] in ((96, 48) if m else (128, 64, 32))
        assert (
            run["gpu"] == "Tesla T4"
            and run["seconds"] > 0
            and run["nvidia_tf32_override"] in (None, "0")
        )
    # This rejects finishing orders, team signs and aggregates inconsistent with the two legs.
    verified = deal_scores(record)
    dup = record["duplicates"]
    levels = np.array(
        [[r["first"]["seat_return"][0], r["swapped"]["seat_return"][1]] for r in dup["results"]]
    )
    assert levels.shape == (n, 2)
    assert all(0 < row[k]["decisions"] <= 2000 for row in dup["results"] for k in ("first", "swapped"))
    np.testing.assert_array_equal(levels.mean(1), [verified.scores[i] for i in range(n)])
    assert (levels > 0).mean() == dup["banker_rate"]
    assert (levels == 3).mean() == dup["double_win_rate"] and (levels == -3).mean() == dup[
        "opponent_double_win_rate"
    ]
    assert np.maximum(levels, 0).mean() == dup["mean_finish_order_award_per_round"]
    pairs = record.get("full_matches", {}).get("pairs", [])
    assert len(pairs) == m and record.get("match_pairs", m) == m
    values = []
    for i, pair in enumerate(pairs):
        key, value = match_pair_score(pair["first"], pair["swapped"])
        assert key == seed + i and pair["win_rate"] == value
        values.append(value)
    if m:
        assert np.mean(values) == record["full_matches"]["win_rate"]
    return levels, np.array(values)


def validate(records):
    batches = {a: {} for a in ARMS}
    seen = set()
    deals = {}
    for name, r in sorted(records.items()):
        arm, part = name.split("-")
        part = int(part)
        assert arm in batches and part not in batches[arm]
        _, _, n, _, seed = schedule(arm, part)
        if seed not in deals:
            deals[seed] = (n, hands_digest(n, seed, seen))
        assert deals[seed] == (n, r["deal_set_sha256"])
        batches[arm][part] = check(r, arm, part)
    assert records
    return batches, len(seen)


def metrics(legs, wins):
    net = legs.mean(1)
    values = dict(
        net=net,
        first=(legs > 0).mean(1),
        double_up=(legs == 3).mean(1),
        double_down=(legs == -3).mean(1),
        points=ladder_points(net),
        win_two_plus=(legs >= 2).mean(1),
        lose_two_plus=(legs <= -2).mean(1),
    )
    assert np.array_equal(
        net,
        2 * values["first"]
        - 1
        + values["win_two_plus"]
        - values["lose_two_plus"]
        + values["double_up"]
        - values["double_down"],
    )
    values["two_level_balance"] = values["win_two_plus"] - values["lose_two_plus"]
    values["three_level_balance"] = values["double_up"] - values["double_down"]
    if len(wins):
        values["match_wins"] = wins
    return values


def intervals(columns, seed):
    return {
        k: dict(units=len(v), mean=float(v.mean()), ci95=bootstrap_interval(v, seed, SAMPLES))
        for k, v in columns.items()
    }


def summarize(batches):
    def combine(arm, parts):
        legs, wins = zip(*(batches[arm][i] for i in parts), strict=True)
        return metrics(np.concatenate(legs), np.concatenate(wins))

    report = {}
    for arm, table in batches.items():
        parts = sorted(table)
        if parts:
            seed = 2026122925 if arm == "roll" else SEED
            report[arm] = dict(parts=parts, estimates=intervals(combine(arm, parts), seed))
    for a, b in (("average", "late"), ("latest", "late"), ("latest", "average"), ("current", "direct")):
        parts = sorted(batches[a].keys() & batches[b].keys())
        if not parts:
            continue
        for i in parts:
            assert schedule(a, i)[1:] == schedule(b, i)[1:]
        x, y = combine(a, parts), combine(b, parts)
        assert x.keys() == y.keys()
        diff = {k: x[k] - y[k] for k in x}
        report[a + "_minus_" + b] = dict(parts=parts, estimates=intervals(diff, SEED))
    return report


def read(path):
    if path.is_dir():
        results = {}
        for p in sorted(path.glob("*.json.gz")):
            key = p.name[:-8]
            if key.startswith("part-"):
                key = "roll-" + str(int(key.split("-")[1]))
            assert key not in results
            results[key] = json.loads(gzip.decompress(p.read_bytes()))
        return results
    return json.loads(gzip.decompress(path.read_bytes()))


def check_inputs():
    root = Path(__file__).parent
    raw = json.loads((root / "recipes.json").read_text())
    actors = raw["actors"]
    assert actors.keys() == POLICY.keys() == FILES.keys()
    for tag, rec in actors.items():
        assert (rec["sha256"], rec["policy_id"]) == (FILES[tag], POLICY[tag])
        if tag != "theorem":
            assert rec["input_engine"] == ENGINE
    parents = {"average": ("early", "late"), "roll": ("late", "latest")}
    for tag, pair in parents.items():
        rec, v = raw["averages"][tag], raw["validation"][tag]
        assert rec["method"] == "uniform" and rec["include_critic"] is False
        assert rec["stage"] == "history_ppo" and rec["engine_digest"] == ENGINE
        assert actors[tag]["input_sha256"] == rec["sha256"]
        for p, item, step in zip(pair, rec["averaged_from"], v["steps"], strict=True):
            assert item["updates"] == step == actors[p]["updates"]
            assert item["weight"] == 0.5 and item["lineage"] == rec["lineage"]
            assert item["sha256"] == actors[p]["input_sha256"]
        assert v["training_digest"] == rec["model_digest"]
        assert v["inference_digest"] == actors[tag]["model_digest"]
        assert v["policy"] == POLICY[tag] and v["tribute"] == "heuristic"
        assert len(v["removed"]) == v["training_tensors"] - v["inference_tensors"] == 4
        assert all(k.startswith("teaching_head.") for k in v["removed"])

    probe = read(root / "smoke.json.gz")
    reference = probe["probe-3ed61b-b16"]["duplicates"]
    assert len(probe) == 3
    for src, size in ((SOURCE, 16), (CPU_SOURCE, 4), (CPU_SOURCE, 16)):
        x = probe[f"probe-{src[:6]}-b{size}"]
        assert x["seed"] == 3295799000 and x["deals"] == 8 and x["excluded_deals"] == 0
        assert x["engine_digest"] == ENGINE and x["runtime"]["precision"] == "highest"
        assert x["deal_set_sha256"] == hands_digest(8, x["seed"], set())
        for side, tag in (("candidate", "roll"), ("baseline", "latest")):
            assert x[side + "_policy_id"] == POLICY[tag] and x[side + "_sha256"] == FILES[tag]
        ev = x["evaluator"]
        assert ev["source_sha256"] == src and ev["batch_size"] == size
        assert ev["device"] == "cpu" and ev["kv_cache"] is True and ev["torch_threads"] == 1
        assert len(deal_scores(x).scores) == 8 and x["duplicates"] == reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--combine", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O to check assertions")
    check_inputs()
    records = {}
    for path in args.inputs:
        new = read(path)
        assert not (records.keys() & new.keys())
        records.update(new)
    batches, count = validate(records)
    report = dict(files=len(records), distinct_deals=count)
    if not args.verify_only:
        report["scores"] = summarize(batches)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.combine:
        data = json.dumps(records, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        with args.combine.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
