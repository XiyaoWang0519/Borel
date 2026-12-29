"""Recompute all six choices, single-play outcomes and paired intervals. Only NumPy is required."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import zipfile

import numpy as np

from recheck import ENGINE, N, PARTS, SKETCH, SOURCE, check_deals, consequences, indicators, read_one

SEED = 2026122916
LABELS = "ABWNLP"
IDS = [
    "70743253525eff22ff9dde87e7f04e8e37c0be5a7bca4112c90edcef7bd80b97",
    "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
    "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
]
PAIRS = ("WB", "WA", "WL", "WP", "WN", "BA", "LB", "LP", "PB", "NB")


def validate_answer(row, r, j):
    n = row["options"]
    assert len(row["prefix"]) == row["t"] and n >= 2 and 0 <= row["sketch"] < n
    assert len(row["hand"]) == row["sizes"][row["seat"]] and row["options_to_sample"] > 0
    raw = np.frombuffer(base64.b64decode(r["scores"], validate=True), dtype="<f4").reshape(4, n)
    assert np.isfinite(raw).all()
    scores = raw.astype(np.float64)
    a, b = scores[:2]
    p, q = (np.exp(s - s.max()) for s in (a, b))
    combined = [*scores, (a + b) * 0.5, (p / p.sum() + q / q.sum()) * 0.5]
    assert r["choices"] == [int(s.argmax()) for s in combined]
    approx = r["batch"] or r["choices"]
    assert len(approx) == 6 and all(0 <= k < n for k in approx)
    assert min(r["small"], r["probability"]) >= 0
    assert (r["batch"] is not None) == (
        j % 37 == 0 or approx[2] not in approx[:2] or r["small"] < 0.001 or r["probability"] < 0.0001
    )
    if not r["batch"]:
        gaps = [float(np.diff(np.sort(s)[-2:])[0]) for s in combined]
        assert min(gaps[:5]) == r["small"] and gaps[5] == r["probability"]
    seen = {}
    for k, move in zip(r["choices"], r["moves"], strict=True):
        assert move == seen.setdefault(k, move)
        assert not (Counter(move[-1]) - Counter(row["hand"])) and len(move[-1]) < len(row["hand"])
    return sorted(seen) if len(seen) > 1 else []


def validate_lines(q, a, data, draw):
    needed = [
        (j, k) for j, (row, r) in enumerate(zip(q, a, strict=True)) for k in validate_answer(row, r, j)
    ]
    assert [(x["j"], x["picks"][0]) for x in data["results"]] == needed
    assert data["width"] == 96 and data["model"] == SKETCH
    lines = defaultdict(dict)
    repeated = []
    for record in data["results"]:
        j, k = record["j"], record["picks"][0]
        row, order = q[j], record["order"]
        assert sorted(order) == list(range(4)) and all(type(s) is int for s in order)
        assert record["lead"] in (-1, 0, 1, 2, 3) and all(
            type(t) is int and t >= 0 for t in record["picks"]
        )
        gain = 4 - order.index(order[0] ^ 2)
        assert record["net"] == (gain if (order[0] ^ row["seat"]) % 2 == 0 else -gain)
        if k == row["sketch"]:
            repeated.append(j)
            if j not in data["different"]:
                assert order == draw["rows"][row["i"] % N]["order"]
        lines[j][k] = record
    assert len(repeated) == data["repeats"] and set(data["different"]) <= set(repeated)
    return lines


def read(games, path, parts):
    seen, records, stats = set(), [], Counter()
    players = None
    with (
        zipfile.ZipFile(path) if path.is_file() else nullcontext(path) as out,
        zipfile.ZipFile(games) if games.is_file() else nullcontext(games) as src,
    ):
        for part in range(parts):
            game, ds = read_one(src, "draw", part)
            scored, ss = read_one(out, "score", part)
            rolled, _ = read_one(out, "roll", part)
            assert all(
                d["part"] == part and d["source"] == SOURCE and d["engine"] == ENGINE
                for d in (game, scored, rolled)
            )
            check_deals(game, part, seen)
            assert scored["draw"] == ds and scored["hash"] == game["hash"] and rolled["score"] == ss
            assert len(bytes.fromhex(scored["visible"])) == 32
            assert scored["batch"] == 32 and scored["order"] == LABELS and scored["threads"] == 1
            assert scored["torch"] == "2.16.0+cpu" and scored["numpy"] == "2.5.5"
            if players is None:
                players = scored["players"]
                assert [players[k]["policy"] for k in LABELS[:4]] == IDS
            assert players == scored["players"]
            q, answers = scored["rows"], scored["answers"]
            assert [r["i"] for r in q] == sorted({r["i"] for r in q})
            assert all(r["i"] // N == part for r in q)
            lines = validate_lines(q, answers, rolled, game)
            stats["deals"] += N
            stats["questions"] += len(q)
            stats["lines"] += len(rolled["results"])
            stats["line_moves"] += sum(len(r["picks"]) for r in rolled["results"])
            stats["original_replays"] += rolled["repeats"]
            stats["original_differences"] += len(rolled["different"])
            for j, (row, r) in enumerate(zip(q, answers, strict=True)):
                stats["candidates"] += row["options"]
                stats["checks"] += int(r["batch"] is not None)
                stats["corrections"] += int(r["batch"] is not None and r["batch"] != r["choices"])
                values = {k: r[k] for k in ("choices", "moves")}
                records.append((row, values, lines[j]))
    return records, dict(counts=stats, players=players)


def move_ranks(move):
    return (*move[:-1], tuple(sorted(c // 4 if c < 52 else c - 39 for c in move[-1])))


def measures(q, r, lines):
    picks, moves = (dict(zip(LABELS, r[k], strict=True)) for k in ("choices", "moves"))
    a, b, w, n, l, p = r["choices"]
    result = dict(
        parents_agree=a == b,
        distinct_w=w not in (a, b),
        adopts_a=w == a != b,
        same_as_b=w == b,
        distinct_despite_agreement=a == b != w,
        distinct_despite_disagreement=a != b and w not in (a, b),
        matches_both_ensembles=w == l == p,
        switches_to_current=w == n != b,
    )
    for x, y in PAIRS:
        delta = consequences(lines, picks[x], picks[y])
        delta["changed"] = int(picks[x] != picks[y])
        delta["type"] = int(moves[x][0] != moves[y][0])
        delta["suit_only"] = int(picks[x] != picks[y] and move_ranks(moves[x]) == move_ranks(moves[y]))
        result.update({x + y + "_" + k: v for k, v in delta.items()})
    for key in ("adopts_a", "distinct_despite_agreement", "distinct_despite_disagreement"):
        result[key + "_net"] = result["WB_net"] * result[key]
    for key in ("A", "B", "W", "N", "L", "P"):
        result.update({key + "_" + k: v for k, v in indicators(moves[key]).items()})
    assert result["WB_net"] == sum(
        v
        for k, v in result.items()
        if k in ("adopts_a_net", "distinct_despite_agreement_net", "distinct_despite_disagreement_net")
    )
    return result


def intervals(values):
    # Duplicates in a bootstrap sample only change the whole-deal weight.
    rng = np.random.default_rng(SEED)
    keys = list(values[0])
    x = np.asarray([[row[k] for k in keys] for row in values], dtype=np.float64)
    n = len(x)
    out = np.empty((10_000, len(keys)))
    for block in np.split(out, 100):
        draws = rng.integers(n, size=(len(block), n))
        count = np.bincount(
            (draws + n * np.arange(len(block))[:, None]).ravel(), minlength=n * len(block)
        ).reshape(len(block), n)
        block[:] = count @ x / n
    lo, hi = np.quantile(out, [0.025, 0.975], axis=0)
    return {
        k: [float(v), float(low), float(high)]
        for k, v, low, high in zip(keys, x.mean(0), lo, hi, strict=True)
    }


def analyze(records):
    values = [measures(*r) for r in records]
    groups = defaultdict(list)
    changes = Counter()
    for (q, r, _), v in zip(records, values, strict=True):
        groups["lead" if q["holder"] == -1 else "reply"].append(v)
        groups["parents_agree" if v["parents_agree"] else "parents_disagree"].append(v)
        if v["WB_changed"]:
            groups["W_changes_B"].append(v)
            for key in ("adopts_a", "distinct_despite_agreement", "distinct_despite_disagreement"):
                if v[key]:
                    groups[key].append(v)
            changes[r["moves"][1][0] + "->" + r["moves"][2][0]] += 1
    detail = {}
    for name, group in groups.items():
        keys = (
            "WB_changed",
            "WB_net",
            "WB_type",
            "WB_suit_only",
            "WB_first_team",
            "WL_changed",
            "WL_net",
            "W_bomb",
            "B_bomb",
            "distinct_w",
            "adopts_a",
            "switches_to_current",
        )
        detail[name] = dict(n=len(group), results=intervals([{k: v[k] for k in keys} for v in group]))
    return dict(all_metrics=intervals(values), by_group=detail, changes=changes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--check-parts", type=int)
    args = p.parse_args()
    assert __debug__ and (not args.check_parts or 1 <= args.check_parts <= PARTS)
    assert not (args.pack and args.check_parts)
    records, result = read(args.games, args.pack or args.archive, args.check_parts or PARTS)
    if not args.check_parts:
        result.update(analyze(records))
        if args.pack:
            with zipfile.ZipFile(args.archive, "x") as dst:
                for part in range(PARTS):
                    for folder in ("score", "roll"):
                        name = f"{folder}/part-{part:02}.json.gz"
                        dst.writestr(zipfile.ZipInfo(name), (args.pack / name).read_bytes())
    else:
        result["counts"] = {
            k: v for k, v in result["counts"].items() if k not in ("lines", "line_moves")
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
