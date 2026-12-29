"""Validate the double-resistance records and compute deal-level intervals. Needs only NumPy."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import zipfile

import numpy as np

SEED, REPS = 2026122914, 10_000
N, PARTS = 256, 16
SOURCE = "3ed61b208ff78255fdbc029358501e0000abd778f44229a1564717d4e1be357a"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"
IDS = dict(
    theorem="1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
    u16824="4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
)
GROUPS = ("payer", "winner")
FILES = ("draw", "positions", "answers", "roll")
METRICS = ("changed", "changed_type", "net", "first", "double_up", "double_down")


def deals(part, count):
    # Recreate the ordered deal_set_sha256 payload without importing the referee.
    rng = random.Random(3292800000 + 1000 * part)
    records = []
    for _ in range(count):
        first = rng.randrange(4)
        last = (first + rng.choice((1, 3))) % 4
        level = rng.randrange(13)
        order = [first, first ^ 2, last ^ 2, last]
        spots = rng.sample([27 * s + k for s in order[2:] for k in range(27)], 2)
        pool = list(np.repeat(np.arange(53), 2).tolist())
        rng.shuffle(pool)
        deck = [53 if idx in spots else pool.pop() for idx in range(108)]
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        assert sum(hands[s].count(53) for s in order[:2]) == 0
        records.append([hands, level, [level] * 2, -1, -1, order])
    digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    return records, digest


def payoff(record, seat):
    order = record["order"]
    assert all(type(i) is int for i in order) and sorted(order) == list(range(4))
    gain = 4 - order.index(order[0] ^ 2)
    value = gain if (order[0] ^ seat) % 2 == 0 else -gain
    assert record["net"] == value and all(type(k) is int and k >= 0 for k in record["picks"])
    return np.array((value, value > 0, value == 3, value == -3), dtype=int)


def check(data, hashes, part, smoke):
    games, positions, answers, roll = data
    meta = roll["metadata"]
    for block in (games, positions, answers, meta):
        assert block["part"] == part and block["source"] == SOURCE and block["engine"] == ENGINE
    assert positions["draw"] == hashes[0] and answers["positions"] == meta["positions"] == hashes[1]
    assert meta["answers"] == hashes[2] and meta["smoke"] is smoke
    assert meta["width"] == 96 and games["policy"] == meta["policy"] == SKETCH
    assert (
        games["cache"] is True and meta["cache"] is True and games["threads"] == answers["threads"] == 1
    )
    assert games["torch"] == answers["torch"] == "2.16.0+cpu"
    assert games["numpy"] == answers["numpy"] == "2.5.5"
    assert {k: v["policy"] for k, v in answers["players"].items()} == IDS
    assert all(v["greedy_logits"] is True for v in answers["players"].values())
    assert set(answers["answers"]) == set(IDS) and len(bytes.fromhex(answers["views"])) == 32
    assert answers["batch"] == 32 and answers["gap"] == 0.001
    count = 4 if smoke else N
    assert games["deals"] == games["batch_size"] == count and games["seed"] == 3292800000 + 1000 * part
    deck, digest = deals(part, count)
    assert digest == games["hash"] and len(games["rows"]) == count
    expected = []
    for j, (game, stats) in enumerate(zip(games["rows"], positions["totals"], strict=True)):
        assert game["i"] == stats["i"] == N * part + j
        payoff(game, 0)
        assert stats["candidates"] >= stats["events"] >= len(game["picks"]) >= 1
        assert stats.get("payer", 0) + stats.get("winner", 0) <= len(game["picks"])
        for group in GROUPS:
            eligible = stats.get(group + "_eligible", 0)
            assert 0 <= eligible <= stats.get(group + "_marked", 0) <= stats.get(group, 0)
            if eligible:
                expected.append((stats["i"], group, eligible))
    assert [(q["i"], q["group"], q["eligible"]) for q in positions["rows"]] == expected
    assert all(len(v) == len(expected) for v in answers["answers"].values())
    required = set()
    for j, q in enumerate(positions["rows"]):
        _, level, _, _, _, order = deck[q["i"] % N]
        assert q["level"] == level and 0 <= q["role"] <= 3 and order[q["role"]] == q["seat"]
        assert 1 <= q["unseen"] <= 2 and sum(q["marks"]) >= 1
        assert len(q["marks"]) == 3 and set(q["marks"]) <= {0, 1}
        if q["role"] >= 2:
            assert q["group"] == "payer" and q["marks"] == [0, 1, 0]
        else:
            assert q["group"] == "winner" and q["marks"][1] == 0
        assert q["t"] == len(q["prefix"]) < positions["totals"][q["i"] % N]["events"]
        assert q["options"] >= 2 and 0 <= q["sketch"] < q["options"]
        if smoke:
            required.update([(j, q["sketch"]), (j, (q["sketch"] + 1) % q["options"])])
        action = {}
        for tag in IDS:
            row = answers["answers"][tag][j]
            v, b, gaps = row["indices"], row["batch"], row["gaps"]
            assert len(v) == len(b) == len(gaps) == len(row["moves"]) == 2
            assert (
                all(0 <= k < q["options"] for k in v + b) and np.isfinite(gaps).all() and min(gaps) >= 0
            )
            assert row["check"] == (j % 37 == 0 or min(gaps) < 0.001 or b[0] != b[1])
            assert row["check"] or b == v
            for k, move in zip(v, row["moves"], strict=True):
                assert move == action.setdefault(k, move) and len(move[-1]) < len(q["hand"])
            if v[0] != v[1]:
                required.update((j, k) for k in v)
    assert sorted(required) == [(line["j"], line["picks"][0]) for line in roll["results"]]
    lines = {
        (r["j"], r["picks"][0]): payoff(r, positions["rows"][r["j"]]["seat"]) for r in roll["results"]
    }
    selected = []
    for j, q in enumerate(positions["rows"]):
        models = {}
        for tag in IDS:
            a = answers["answers"][tag][j]
            x, y = a["indices"]
            u, v = (m[0] for m in a["moves"])
            delta = lines[j, y] - lines[j, x] if x != y else np.zeros(4, dtype=int)
            models[tag] = (
                [int(x != y), int(u != v), *delta],
                (u, v),
                a["check"],
                a["batch"] != a["indices"],
            )
        selected.append((q, models))
    return positions["totals"], selected, len(lines), sum(len(x["picks"]) for x in roll["results"])


def bootstrap(matrix, cols, ratios=()):
    """Draw deals, never individual turns. Columns share the same resampled deals."""
    matrix = np.asarray(matrix, dtype=np.float64)
    n = len(matrix)
    assert n and np.isfinite(matrix).all()

    def estimate(values):
        return np.column_stack([*values.T, *[values[:, a] / values[:, b] for a, b in ratios]])

    center = estimate(matrix.mean(axis=0, keepdims=True))[0]
    assert len(center) == len(cols)
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPS, len(cols)))
    for block in np.split(draws, 100):
        ix = rng.integers(n, size=(len(block), n))
        weights = np.bincount(
            (ix + n * np.arange(len(block))[:, None]).ravel(), minlength=len(block) * n
        ).reshape(len(block), n)
        block[:] = estimate(weights @ matrix / n)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        c: [float(v), float(lo), float(hi)] for c, v, lo, hi in zip(cols, center, low, high, strict=True)
    }


def report(totals, selected):
    coverage = {}
    for side in (*GROUPS, "both"):
        groups = GROUPS if side == "both" else [side]
        values = []
        for row in totals:
            turns, marked, eligible = [
                sum(row.get(g + k, 0) for g in groups) for k in ("", "_marked", "_eligible")
            ]
            values.append([turns, marked, eligible, int(marked > 0), int(eligible > 0)])
        coverage[side] = dict(
            totals=np.sum(values, axis=0).tolist(),
            estimates=bootstrap(
                values,
                [
                    "turns",
                    "marked",
                    "eligible",
                    "deals_marked",
                    "deals_eligible",
                    "turns_marked_fraction",
                ],
                [(1, 0)],
            ),
        )
    results = {}
    for group in GROUPS:
        cases = [(q, a) for q, a in selected if q["group"] == group]
        if not cases:
            continue
        assert len({q["i"] for q, _ in cases}) == len(cases) == coverage[group]["totals"][4]
        results[group] = {"questions": len(cases)}
        for tag in IDS:
            answers = [a[tag] for _, a in cases]
            values = np.asarray([x[0] for x in answers])
            by_type = [Counter(a[1][i] for a in answers) for i in range(2)]
            changes = Counter("->".join(a[1]) for a in answers if a[0][0])
            summary = dict(
                estimates=bootstrap(values, METRICS),
                sums=values.sum(0).tolist(),
                by_type=by_type,
                switches=changes,
                checks=sum(x[2] for x in answers),
                corrections=sum(x[3] for x in answers),
                net_deltas=dict(sorted(Counter(map(int, values[:, 2])).items())),
            )
            if not changes:
                summary["upper_one_sided_95"] = 1 - 0.05 ** (1 / len(answers))
            # Additional descriptive checks after the primary analysis.
            transitions = []
            for metrics, (before, after), *_ in answers:
                transitions.append(
                    [
                        int(after == "Bomb") - int(before == "Bomb"),
                        int(before == "Pass" and after == "Bomb")
                        - int(before == "Bomb" and after == "Pass"),
                        int(metrics[3] != 0),
                        int(metrics[2] != 0),
                    ]
                )
            extra = ("bomb", "pass_to_bomb_minus_reverse", "first_changed", "net_changed")
            summary["exploratory"] = bootstrap(transitions, extra)
            summary["zero_event_upper_95"] = {
                key: 1 - 0.05 ** (1 / len(answers))
                for key, column in zip(extra[2:], np.asarray(transitions)[:, 2:].T, strict=True)
                if not column.any()
            }
            results[group][tag] = summary
    return dict(coverage=coverage, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path, help="assemble from an existing evidence directory")
    p.add_argument("--smoke", action="store_true", help="separate four-deal wiring test only")
    p.add_argument("--check-parts", type=int, help="integrity only, no estimates")
    args = p.parse_args()
    assert __debug__ and (args.check_parts is None or 1 <= args.check_parts <= PARTS)
    if args.smoke or args.check_parts:
        assert args.pack is None and args.archive.is_dir()
    records = {}
    totals, selected, lines, steps = [], [], 0, 0
    paths = args.pack or args.archive
    players = None
    for part in range(1 if args.smoke else (args.check_parts or PARTS)):
        batch, hashes = [], []
        for kind in FILES:
            name = f"{kind}/part-{part:02}.json.gz"
            if paths.is_dir():
                blob = (paths / name).read_bytes()
            else:
                with zipfile.ZipFile(paths) as archive:
                    blob = archive.read(name)
            records[name] = blob
            hashes.append(hashlib.sha256(blob).hexdigest())
            batch.append(json.loads(gzip.decompress(blob)))
        if not part:
            players = batch[2]["players"]
        assert batch[2]["players"] == players
        t, s, n, moves = check(batch, hashes, part, args.smoke)
        totals.extend(t)
        selected.extend(s)
        lines += n
        steps += moves
    assert len(set(r["i"] for r in totals)) == len(totals)
    if args.check_parts:
        print("Verified", len(totals), "deals")
        return
    data = dict(
        smoke=args.smoke,
        deals=len(totals),
        events=sum(t["events"] for t in totals),
        candidates=sum(t["candidates"] for t in totals),
        players=players,
        lines=lines,
        line_steps=steps,
        **report(totals, selected),
    )
    if args.pack:
        with zipfile.ZipFile(args.archive, "x") as archive:
            for name, blob in records.items():
                archive.writestr(zipfile.ZipInfo(name), blob)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
