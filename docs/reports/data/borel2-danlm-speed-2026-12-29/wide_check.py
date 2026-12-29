"""Compare sealed, full-size duplicate runs and independently validate each new finishing order."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random

SOURCE = [
    "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e",
    "6f4eaa03376c5ff4f079add7154a7d2de27d85a386a68bcae4fae091b1510c57",
]
FIXED = dict(
    checkpoint_sha256="ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631",
    policy_id="4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    danlm_weights_sha256="5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244",
    engine_digest="2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6",
    deal_set_sha256="c6ae10a04ae231ba51aaf181c453ebcd768cfe1b5644e99bdc544294bf30941e",
    seed=2026111001,
    tribute_fraction=0.5,
    mode="duplicate",
    referee="gd (house rules)",
    deals=4000,
    round_legs=8000,
    scored_deals=4000,
    deal_offset=0,
    excluded_deals_mirror_failed=0,
    failed_legs_by_kind={},
    excluded_deal_ids=[],
)


def deals():
    rng = random.Random(FIXED["seed"])
    specs = []
    for _ in range(FIXED["deals"]):
        deck = [i for i in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        level = rng.randrange(13)
        if rng.random() < FIXED["tribute_fraction"]:
            order = list(range(4))
            rng.shuffle(order)
            leader = -1
        else:
            order, leader = [-1] * 4, rng.randrange(4)
        specs.append([hands, level, [level, level], -1, leader, order])
    assert (
        sha256(json.dumps(specs, separators=(",", ":")).encode()).hexdigest() == FIXED["deal_set_sha256"]
    )
    return specs


def check(report, new, specs):
    assert all(report[k] == v for k, v in FIXED.items())
    assert report["source_sha256"] == SOURCE[int(new)]
    evaluator = dict(backend="eval.danlm.pure_arena", device="cpu", workers=4, torch_threads=1)
    if new:
        evaluator.update(batch_size=8, kv_cache=True, danlm_cache=True)
    assert report["evaluator"] == evaluator
    assert len(report["shards"]) == 20
    for i, part in enumerate(report["shards"]):
        assert part["deal_offset"] == 200 * i and part["deals"] == 200 and part["elapsed_seconds"] > 0
    assert abs(sum(v["elapsed_seconds"] for v in report["shards"]) - report["elapsed_seconds"]) < 1e-5
    events = declared = won = score = 0
    for i, (row, spec) in enumerate(zip(report["per_deal"], specs, strict=True)):
        assert row["deal"] == i and row["scored"] is True and len(row["legs"]) == 2
        assert (row["tribute"] == "none") == (spec[4] >= 0)
        for seat, leg in enumerate(row["legs"]):
            assert leg["status"] == "ok" and leg["failure"] is None and not leg["divergences"]
            value = leg["reward"]
            assert type(value) is int and 1 <= abs(value) <= 3 and leg["round_win"] is (value > 0)
            assert 0 <= leg["danlm_declared_wild"] <= leg["decisions"] <= 2000
            assert ("finish_order" in leg) is new
            if new:
                order = leg["finish_order"]
                assert sorted(order) == list(range(4)) and all(type(x) is int for x in order)
                gain = 4 - order.index((order[0] + 2) % 4)
                assert value == (gain if order[0] % 2 == seat else -gain)
            events += leg["decisions"]
            declared += leg["danlm_declared_wild"]
            won += int(value > 0)
            score += value
        assert row["score"] == sum(x["reward"] for x in row["legs"]) / 2
        assert row["round_wins"] == sum(x["round_win"] for x in row["legs"])
    assert (events, declared) == (report["decisions"], report["danlm_declared_wild_choices"])
    assert score / 8000 == report["levels_per_round"] and won / 8000 == report["round_win_rate"]
    return dict(
        events=events, declared=declared, won=won, net=score / 8000, elapsed=report["elapsed_seconds"]
    )


def compare(payload):
    a, b = payload
    specs = deals()
    measures = [check(a, False, specs), check(b, True, specs)]
    fields = Counter()
    examples = []
    for old, new in zip(a["per_deal"], b["per_deal"], strict=True):
        assert old["tribute"] == new["tribute"]
        for side, (x, y) in enumerate(zip(old["legs"], new["legs"], strict=True)):
            assert y.keys() == x.keys() | {"finish_order"}
            changed = [key for key in x if x[key] != y[key]]
            if changed:
                fields.update(changed)
                examples.append([old["deal"], side, changed])
    return dict(
        totals=measures, different_fields=fields, different_legs=len(examples), all_differences=examples
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pack", nargs=2, type=Path, help="reference and cached merged.json")
    args = parser.parse_args()
    assert __debug__
    if args.pack:
        payload = [json.loads(p.read_text()) for p in args.pack]
        for report in payload:
            report.pop("checkpoint")
    else:
        payload = json.loads(gzip.decompress(args.archive.read_bytes()))
    result = compare(payload)
    if args.pack:
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        with args.archive.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    print(json.dumps(result, indent=2))
