"""Verify the paired pass experiment and recompute intervals. NumPy is sufficient."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import zipfile

import numpy as np

N, PARTS, SEED = 256, 64, 2026122905
MODELS = ("u16824", "u10912", "u16120", "theorem")
GROUPS = ("low", "high", "swap")
FOLDERS = ("draw", "questions", "answers", "scores")


def check_deals(part: int, draw: dict, seen: set) -> None:
    seed = 3292100000 + 1000 * part
    assert draw["seed"] == seed and draw["batch_size"] == draw["deals"] == N
    assert draw["kv_cache"] and len(draw["rows"]) == N
    rng = random.Random(seed)
    deals = []
    for j, row in enumerate(draw["rows"]):
        assert row["i"] == part * N + j and sorted(row["order"]) == [0, 1, 2, 3]
        cards = [c for c in range(54) for _ in range(2)]
        rng.shuffle(cards)
        hands = [sorted(cards[k : k + 27]) for k in range(0, 108, 27)]
        key = bytes(sum(hands, []))
        assert key not in seen
        seen.add(key)
        level = rng.randrange(13)
        deals.append([hands, level, [level] * 2, -1, rng.randrange(4), [-1] * 4])
    assert hashlib.sha256(json.dumps(deals, separators=(",", ":")).encode()).hexdigest() == draw["hash"]


def verify_row(question: dict, answers: dict, score: dict) -> dict:
    i, group = question["i"], question["group"]
    assert (score["i"], score["group"]) == (i, group)
    assert group in GROUPS and (question["key"] <= 7) == (group != "high")
    assert question["eligible"] > 0
    assert len(question["b"]) - len(question["a"]) == (0 if group == "swap" else 4)
    assert (question["earlier"] is not None) == (group == "swap")
    main = answers["u16824"]
    target = main["target"]
    for tag in MODELS:
        single = answers[tag]
        assert single["target"] == target and single["choices"] == main["choices"]
        assert (single["i"], single["group"]) == (i, group)
        assert ("reviews" in single) == (tag != "theorem")
        for name in ("a", "b", "reviews") if tag != "theorem" else ("a", "b"):
            choice = single[name]
            assert 0 <= choice["choice"] < main["choices"] and choice["gap"] >= 0
            assert 0 <= choice["pair_probability"] <= 1 + 1.0e-12
            for key in ("next_pass", "self_lead"):
                assert (key in choice) == (target is not None)
                if key in choice:
                    assert 0 < choice[key] < 1
    firsts = {main[name]["choice"] for name in ("a", "b", "reviews")}
    if target is not None:
        firsts.add(target)
        assert 0 <= target < main["choices"] and len(score["reply_class"]) == 2
        assert set(score["reply_class"]) <= {0, 1, 2}
    else:
        assert score["reply_class"] is None
    lines = score["results"]
    assert firsts == set(map(int, lines))
    for k, line in lines.items():
        order = line["order"]
        assert sorted(order) == [0, 1, 2, 3] and line["picks"][0] == int(k)
        gain = 4 - order.index((order[0] + 2) % 4)
        assert line["net"] == gain * (1 if (order[0] - question["seat"]) % 2 == 0 else -1)
    return dict(
        i=i,
        group=group,
        target=target,
        replies=score["reply_class"],
        lines=lines,
        answers=answers,
        prefix=len(question["a"]),
    )


def read(path: Path, parts: int) -> tuple[list, dict]:
    from contextlib import nullcontext

    rows, seen, counts = [], set(), Counter()
    first = None
    with zipfile.ZipFile(path) if path.is_file() else nullcontext(None) as src:
        for number in range(parts):
            names = [f"{folder}/part-{number:02}.json.gz" for folder in FOLDERS]
            blobs = [src.read(k) if src else (path / k).read_bytes() for k in names]
            draw, questions, answers, scores = (json.loads(gzip.decompress(blob)) for blob in blobs)
            assert number == draw["part"] == answers["part"] == scores["part"]
            assert draw["source"] == answers["source"] == scores["source"]
            assert draw["engine"] == answers["engine"] == scores["engine"]
            assert draw["policy"] == scores["policy"]
            assert draw["threads"] == answers["threads"] == 1
            assert not any(answers["differences"].values()) and set(answers["rows"]) == set(MODELS)
            assert hashlib.sha256(blobs[1]).hexdigest() == answers["questions_sha256"]
            assert hashlib.sha256(blobs[2]).hexdigest() == scores["answers_sha256"]
            signature = (answers["versions"], draw["policy"], draw["source"], draw["engine"])
            if first is None:
                first = signature
            assert signature == first
            check_deals(number, draw, seen)
            assert all(len(a) == len(questions) for a in answers["rows"].values())
            pairs = set()
            for j, (q, outcome) in enumerate(zip(questions, scores["records"], strict=True)):
                assert q["i"] // N == number
                choices = {name: entries[j] for name, entries in answers["rows"].items()}
                row = verify_row(q, choices, outcome)
                pairs.update((q["i"], len(q["a"]), k) for k in row["lines"])
                rows.append(row)
            assert len(pairs) == scores["lines"]
            counts.update(answers["checks"])
    assert len({(r["i"], r["group"]) for r in rows}) == len(rows)
    return rows, dict(deals=len(seen), questions=len(rows), rebatched=dict(counts), versions=first)


def measures(row: dict) -> dict:
    """All requested effects are real history minus altered history (except loss saved)."""
    result = {}
    target = row["target"]
    if target is not None:
        result["ordinary_available"] = float(row["replies"][0] == 2)
        result["cannot_beat"] = float(row["replies"][0] == 0)
        actual = row["lines"][str(target)]
        result["actual_next_pass"] = int(actual["next_pass"])
        result["actual_self_lead"] = int(actual["self_lead"])
    for name, answers in row["answers"].items():
        a = answers["a"]
        for kind in ("b", "reviews") if "reviews" in answers else ("b",):
            b = answers[kind]
            key = name + ("_" if kind == "b" else "_reviews_")
            result[key + "pair_real"] = int(a["move"] == "Pair")
            result[key + "pair_other"] = int(b["move"] == "Pair")
            result[key + "pair"] = int(a["move"] == "Pair") - int(b["move"] == "Pair")
            result[key + "single"] = int(a["move"] == "Single") - int(b["move"] == "Single")
            result[key + "switch"] = int(a["choice"] != b["choice"])
            result[key + "pair_probability"] = a["pair_probability"] - b["pair_probability"]
            if name == "u16824":
                y, z = [row["lines"][str(x["choice"])]["net"] for x in (a, b)]
                result[key + "levels"] = y - z
                result[key + "win"] = int(y > 0) - int(z > 0)
            if target is not None:
                for field in ("next_pass", "self_lead"):
                    correct = actual[field]
                    p, q = a[field], b[field]
                    result[key + field] = p - q
                    result[key + field + "_loss_saved"] = (
                        np.log(p) - np.log(q) if correct else np.log1p(-p) - np.log1p(-q)
                    )
    for other in MODELS[1:]:
        result["u16824_minus_" + other + "_pair_effect"] = (
            result["u16824_pair"] - result[other + "_pair"]
        )
    return result


def estimates(records: list[dict]) -> dict:
    out = {}
    columns = defaultdict(list)
    for row in records:
        for name, x in measures(row).items():
            columns[name].append(x)
    for n in sorted(set(map(len, columns.values()))):
        keys = [k for k, x in columns.items() if len(x) == n]
        x = np.stack([columns[k] for k in keys], axis=1)
        assert np.isfinite(x).all()
        rng = np.random.default_rng(SEED)
        draws = np.empty((10000, len(keys)))
        for begin in range(0, 10000, 200):
            ix = rng.integers(0, n, size=(200, n))
            counts = np.stack([np.bincount(indices, minlength=n) for indices in ix])
            draws[begin : begin + 200] = counts @ x / n
        ci = np.quantile(draws, [0.025, 0.975], axis=0).T
        for key, values, bounds in zip(keys, x.T, ci, strict=True):
            out[key] = dict(
                n=n,
                mean=float(values.mean()),
                ci95=bounds.tolist(),
                positive=int((values > 0).sum()),
                negative=int((values < 0).sum()),
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory of four result series or an evidence ZIP")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--check-parts", type=int, help="only check integrity of the first N parts")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    rows, meta = read(args.data, args.check_parts or PARTS)
    if args.check_parts:
        for row in rows:
            assert all(np.isfinite(x) for x in measures(row).values())
        print("Verified", meta["deals"], "deals and", len(rows), "questions")
        return
    if args.pack:
        with zipfile.ZipFile(args.pack, "x") as out:
            for part in range(PARTS):
                for folder in FOLDERS:
                    name = f"{folder}/part-{part:02}.json.gz"
                    out.writestr(zipfile.ZipInfo(name), (args.data / name).read_bytes())
    result = {g: estimates([r for r in rows if r["group"] == g]) for g in GROUPS}
    print(json.dumps(dict(metadata=meta, results=result), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
