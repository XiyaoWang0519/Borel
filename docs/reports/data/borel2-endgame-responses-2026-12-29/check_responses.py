"""Grade the fixed choices under different responders. The first move never sees a private label."""

from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from check_endings import PARTS, N, best, choices, check_deals

SEED = 2026122992
METHODS = ("base", "all", "uniform", "belief")
REPLIES = ("same", "sketch", "mixed")
POLICIES = {
    "borel": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "sketch": "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d",
    "theorem": "1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
}
FILES = {
    "borel": "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631",
    "sketch": "6ee9ff34dfffe24e0c2175f3253a5edaf928669eccc9afa8273c3db506311a99",
    "theorem": "4e80cc9e16134f0d9840b499d8f745ac2446a047f19296bd43a0a3cbc4b54a9f",
}


def select(logits, uniform, belief, matrix):
    base = int(np.argmax(logits))
    safe = (matrix >= matrix[:, base, None]).all(0)
    assert safe[base]
    mean = uniform @ matrix
    allowed = best(logits, np.where(safe, mean, -np.inf))
    if allowed != base:
        assert (matrix[:, allowed] > matrix[:, base]).any()
    return [base, allowed, best(logits, mean), best(logits, belief @ matrix)]


def proposal(q, r):
    r = {k: v for k, v in r.items() if k not in ("truth", "changed_root")}
    base, uniform, belief, _, _, u, b, v = choices(q, r)
    pick = select(r["logits"], u, b, v)
    assert [pick[0], *pick[2:]] == [base, uniform, belief]
    assert select(r["logits"], u[::-1], b[::-1], v[::-1]) == pick
    assert select(r["logits"], np.repeat(u / 2, 2), np.repeat(b / 2, 2), np.repeat(v, 2, axis=0)) == pick
    return pick


def pay(order, seat):
    assert sorted(order) == [0, 1, 2, 3]
    return (1 if (order[0] - seat) % 2 == 0 else -1) * (4 - order.index((order[0] + 2) % 4))


def raw_file(source, name):
    return (source / name).read_bytes() if isinstance(source, Path) else source.read(name)


def join(games, played, part):
    raw = games.read(f"draw/part-{part:02}.json.gz")
    draw = json.loads(gzip.decompress(raw))
    binary = raw_file(played, f"played-{part:02}.json.gz")
    data = json.loads(gzip.decompress(binary))
    q = data["questions"]
    assert draw["part"] == part == q["part"] and q["sha"] == hashlib.sha256(raw).hexdigest()
    assert draw["policy"] == POLICIES["sketch"] and data["policy"] == POLICIES["borel"]
    assert data["actor"] == FILES["borel"] and data["engine"] == draw["engine"]
    return draw, data, hashlib.sha256(binary).hexdigest()


def row_scores(q, r, pick, record, original, counts, examples):
    diff = len(set(pick)) > 1
    amounts = {}
    if diff:
        assert record["i"] == q["i"] and record["choices"] == pick
        assert set(record["routes"]) == set(REPLIES)
        rem = record["remaining"]
        assert 0 < rem <= len(original["picks"])
        for mode, lines in record["routes"].items():
            values = {}
            for move, (route, order) in zip(sorted(set(pick)), lines, strict=True):
                assert route[0] == move and all(type(k) is int and k >= 0 for k in route)
                score = pay(order, q["seat"])
                values[move] = score
                counts["lines"] += 1
                counts["actions"] += len(route)
                if mode == "same":
                    i = r["truth"] * q["legal"] + move
                    counts["repeated"] += 1
                    counts["other_route"] += int(r["lines"][i] != route)
                    counts["other_score"] += int(r["returns"][i] != score)
                if mode == "sketch" and move == original["picks"][-rem]:
                    counts["sketch_checked"] += 1
                    counts["sketch_other_route"] += int(original["picks"][-rem:] != route)
                    counts["sketch_other_order"] += int(original["order"] != order)
            amounts[mode] = np.array([values[m] for m in pick], dtype=int)
    else:
        assert record is None
        amounts = {k: np.zeros(len(pick), dtype=int) for k in REPLIES}
    hit = r["truth"]
    assert type(hit) is int and 0 <= hit < q["worlds"]
    predicted = np.array(r["returns"]).reshape(q["worlds"], q["legal"])[hit, pick]
    assert predicted[1] >= predicted[0]
    if diff:
        amounts["matrix"] = predicted
    else:
        amounts["matrix"] = np.zeros(len(pick), dtype=int)
    values = {}
    for j, m in enumerate(METHODS[1:], 1):
        values[m + "_change"] = int(pick[j] != pick[0])
        counts[m + "_change"] += values[m + "_change"]
        for mode, x in amounts.items():
            key = m + "_" + mode
            g = int(x[j] - x[0])
            values[key] = g
            values[key + "_first"] = int(x[j] > 0) - int(x[0] > 0)
            values[key + "_double_up"] = int(x[j] == 3) - int(x[0] == 3)
            values[key + "_double_down"] = int(x[j] == -3) - int(x[0] == -3)
            counts[key + "_better"] += int(g > 0)
            counts[key + "_worse"] += int(g < 0)
            counts[key + "_reversed"] += int(g < 0 and predicted[j] > predicted[0])
            if j == 1 and g < 0:
                for name in [mode, mode + "_reversed"] if predicted[j] > predicted[0] else [mode]:
                    if name not in examples:
                        examples[name] = dict(
                            i=q["i"],
                            choices=pick,
                            returns={k: y.tolist() for k, y in amounts.items()},
                            step=q["step"],
                            seat=q["seat"],
                            worlds=q["worlds"],
                        )
        for other in REPLIES[1:]:
            values[m + "_" + other + "_vs_same"] = values[m + "_" + other] - values[m + "_same"]
    for mode, x in amounts.items():
        for j, k in ((1, 2), (1, 3), (2, 3)):
            values[mode + "_" + METHODS[j] + "_vs_" + METHODS[k]] = int(x[j] - x[k])
    return values


def summarize(rows):
    assert all(list(row) == list(rows[0]) for row in rows)
    matrix = np.array([list(row.values()) for row in rows], dtype=np.int64)
    n = len(rows)
    rng = np.random.default_rng(SEED)
    means = np.empty((10000, matrix.shape[1]))
    data = matrix.astype(np.float64)
    for section in np.split(means, 100):
        k = len(section)
        ids = rng.integers(n, size=(k, n)) + n * np.arange(k)[:, None]
        counts = np.bincount(ids.ravel(), minlength=k * n).reshape(k, n)
        section[:] = counts @ data / n
    bounds = np.vstack((matrix.mean(0), np.quantile(means, [0.025, 0.975], axis=0))).T
    return dict(zip(rows[0], bounds.tolist(), strict=True))


def grade(games, played, replies, parts, audit):
    rows, seen, examples = [], set(), {}
    totals, counts = Counter(), Counter()
    sources = set()
    for part in parts:
        draw, data, source = join(games, played, part)
        check_deals(part, draw, seen)
        extra = json.loads(gzip.decompress(raw_file(replies, f"response-{part:02}.json.gz")))
        assert extra["part"] == part and extra["played"] == source
        assert extra["source"] == data["code"] and extra["engine"] == data["engine"]
        assert extra["policies"] == POLICIES and extra["files"] == FILES
        assert extra["threads"] == 1 and extra["precision"] == "highest"
        sources.add((extra["source"], extra["torch"]))
        totals.update(extra["stats"])
        selected = iter(extra["rows"])
        for j, (q, r) in enumerate(zip(data["questions"]["rows"], data["table"], strict=True)):
            assert q["i"] // N == part
            pick = proposal(q, r)
            record = None
            if len(set(pick)) > 1:
                record = next(selected)
                assert record["j"] == j
            rows.append(row_scores(q, r, pick, record, draw["rows"][q["i"] % N], counts, examples))
        assert next(selected, None) is None
    assert len(sources) == 1 and len(seen) == N * len(parts)
    assert totals["lines"] == counts["lines"] and totals["steps"] == counts["actions"] + totals["forced"]
    info = dict(
        parts=list(parts),
        deals=len(seen),
        questions=len(rows),
        engine=extra["engine"],
        runtime=sorted(sources),
        work=totals,
    )
    if not audit:
        info.update(counts=counts, estimates=summarize(rows), examples=examples)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("played", type=Path)
    p.add_argument("replies", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--audit", type=int, nargs="+")
    a = p.parse_args()
    assert __debug__ and (not a.pack or not a.audit)
    parts = a.audit or list(range(1, PARTS))
    with zipfile.ZipFile(a.games) as games:
        played = a.played if a.played.is_dir() else zipfile.ZipFile(a.played)
        replies = a.pack or (a.replies if a.replies.is_dir() else zipfile.ZipFile(a.replies))
        info = grade(games, played, replies, parts, bool(a.audit))
    if a.pack:
        assert info["questions"] == 4212
        with zipfile.ZipFile(a.replies, "x") as z:
            for part in parts:
                key = f"response-{part:02}.json.gz"
                z.writestr(key, (a.pack / key).read_bytes())
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
