"""Pack clean Linux results, or verify their deals and recompute paired costs with NumPy."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random

import numpy as np

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
MODEL = "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f"
ACTOR = "af70d7e0ec43bb11e9c4ea36f79a34b3b02a57b248d96687a671e157693c80a6"
DANLM = "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"
N, DEALS = 12, 8
ARMS = ("scalar", "batch", "cache")


def deals(seed):
    rng = random.Random(seed)
    specs = []
    for _ in range(DEALS):
        deck = [i for i in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        level = rng.randrange(13)
        if rng.random() < 0.5:
            order = list(range(4))
            rng.shuffle(order)
            leader = -1
        else:
            order, leader = [-1] * 4, rng.randrange(4)
        specs.append([hands, level, [level, level], -1, leader, order])
    return specs


def pack(folder, combined):
    payload = dict(meta=json.loads((folder / "metadata.json").read_text()), runs=[], combined=combined)
    for i in range(N):
        pair = {}
        for arm in ARMS if combined else ARMS[:2]:
            base = folder / f"{i:02d}-{arm}"
            receipt = json.loads(base.with_suffix(".time").read_text())
            data = base.with_suffix(".json").read_bytes()
            assert sha256(data).hexdigest() == receipt["digest"]
            report = json.loads(data)
            # A checkpoint path identifies a local machine. Keep the file and model digests.
            report.pop("checkpoint")
            pair[arm] = dict(report=report, perf=receipt)
        payload["runs"].append(pair)
    return payload


def check(report, arm, group, meta, combined):
    seed = (3292493000 if combined else 3292491000) + group
    evaluator = dict(backend="eval.danlm.pure_arena", device="cpu", workers=1, torch_threads=1)
    if arm != "scalar":
        evaluator.update(batch_size=8, kv_cache=True)
    if arm == "cache":
        evaluator.update(danlm_cache=True)
    expected = dict(
        policy_id=MODEL,
        checkpoint_sha256=ACTOR,
        danlm_weights_sha256=DANLM,
        mode="duplicate",
        engine_digest=ENGINE,
        source_sha256=meta["source"],
        referee="gd (house rules)",
        evaluator=evaluator,
        seed=seed,
        tribute_fraction=0.5,
        deal_offset=0,
        deals=DEALS,
        scored_deals=DEALS,
        round_legs=2 * DEALS,
        excluded_deals_mirror_failed=0,
        failed_legs_by_kind={},
        excluded_deal_ids=[],
    )
    assert all(report[k] == v for k, v in expected.items())
    specs = deals(seed)
    assert (
        sha256(json.dumps(specs, separators=(",", ":")).encode()).hexdigest()
        == report["deal_set_sha256"]
    )
    assert len(report["per_deal"]) == DEALS and report["elapsed_seconds"] > 0
    steps = declarations = wins = score = 0
    for i, row in enumerate(report["per_deal"]):
        assert row["deal"] == i and row["scored"] is True and len(row["legs"]) == 2
        assert row["tribute"] in ("none", "single", "double", "anti")
        assert (row["tribute"] == "none") == (specs[i][4] != -1)
        rewards = []
        for side, leg in enumerate(row["legs"]):
            order = leg["finish_order"]
            assert sorted(order) == [0, 1, 2, 3] and all(type(s) is int for s in order)
            reward = (4 - order.index((order[0] + 2) % 4)) * (1 if order[0] % 2 == side else -1)
            assert leg["status"] == "ok" and not leg["failure"] and not leg["divergences"]
            assert leg["reward"] == reward and leg["round_win"] is (reward > 0)
            assert 0 <= leg["danlm_declared_wild"] <= leg["decisions"] <= 2000
            steps += leg["decisions"]
            declarations += leg["danlm_declared_wild"]
            rewards.append(reward)
        assert row["score"] == sum(rewards) / 2 and row["round_wins"] == sum(r > 0 for r in rewards)
        wins += row["round_wins"]
        score += row["score"]
    assert steps == report["decisions"] and declarations == report["danlm_declared_wild_choices"]
    assert score / DEALS == report["levels_per_round"] and wins / (2 * DEALS) == report["round_win_rate"]


def costs(table, index):
    old, new = table[index].mean(axis=1).T
    a, b = table.mean(axis=0)
    assert np.all(table > 0) and np.isfinite(table).all()
    return dict(
        mean=table.mean(axis=0).tolist(),
        max=table.max(axis=0).tolist(),
        paired_saved=float(a - b),
        saved_ci95=np.quantile(old - new, [0.025, 0.975]).tolist(),
        fraction_saved=float(1 - b / a),
        fraction_ci95=np.quantile(1 - new / old, [0.025, 0.975]).tolist(),
        smaller_in=int(np.sum(table[:, 1] < table[:, 0])),
    )


def analyze(data):
    meta, runs = data["meta"], data["runs"]
    combined = data.get("combined", False)
    arms = ARMS if combined else ARMS[:2]
    orders = list(permutations(arms))
    assert len(runs) == N and meta["engine"] == ENGINE and meta["threads"] == 1
    assert len(meta["source"]) == 64 and len(meta["revision"]) == 40
    timings = []
    material = set()
    count, mismatches = Counter(), []
    for i, pair in enumerate(runs):
        values = []
        assert set(pair) == set(arms)
        for arm in arms:
            perf, r = pair[arm]["perf"], pair[arm]["report"]
            assert perf["pos"] == orders[i % len(orders)].index(arm)
            check(r, arm, i, meta, combined)
            assert perf["wall"] >= r["elapsed_seconds"]
            values.append(
                [
                    perf["user"] + perf["system"],
                    perf["wall"],
                    r["elapsed_seconds"],
                    perf["rss_kib"] / 1024,
                ]
            )
        timings.append(values)
        a = pair["scalar"]["report"]
        assert all(pair[k]["report"]["deal_set_sha256"] == a["deal_set_sha256"] for k in arms)
        for spec in deals(a["seed"]):
            material.add(json.dumps(spec[0], separators=(",", ":")))
        count.update(decisions=a["decisions"], declared=a["danlm_declared_wild_choices"])
        for x in a["per_deal"]:
            count[x["tribute"]] += 1
            for arm in arms[1:]:
                y = pair[arm]["report"]["per_deal"][x["deal"]]
                assert x["tribute"] == y["tribute"]
                for seat, (left, right) in enumerate(zip(x["legs"], y["legs"], strict=True)):
                    if left != right:
                        mismatches.append([i, x["deal"], seat, arm])
    assert len(material) == N * DEALS
    seed = 2026122913 if combined else 2026122912
    index = np.random.default_rng(seed).integers(N, size=(10000, N))
    metrics = {}
    for left, right in [(1, 2), (0, 2), (0, 1)] if combined else [(0, 1)]:
        comparison = np.array(timings)[:, [left, right], :]
        labels = ("cpu_s", "process_wall_s", "evaluator_wall_s", "rss_mib")
        metrics[arms[left] + "_to_" + arms[right]] = {
            name: costs(table, index)
            for name, table in zip(labels, np.moveaxis(comparison, 2, 0), strict=True)
        }
    return dict(
        groups=N,
        deals=N * DEALS,
        legs=2 * N * DEALS,
        scalar_counts=dict(count),
        unequal_legs=mismatches,
        metrics=metrics,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--combined", action="store_true", help="pack the three-arm comparison")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    if args.pack:
        data = pack(args.pack, args.combined)
        analyze(data)
        with gzip.open(args.archive, "xt") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
    with gzip.open(args.archive) as f:
        print(json.dumps(analyze(json.load(f)), indent=2))


if __name__ == "__main__":
    main()
