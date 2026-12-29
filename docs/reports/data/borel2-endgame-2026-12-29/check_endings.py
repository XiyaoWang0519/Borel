"""Recompute exhaustive choices and matched returns using only NumPy and the saved tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from recheck import N, PARTS, check_deals

SEED = 2026122959


def check_unseen(q: dict, record: dict) -> np.ndarray:
    """Count how many distinct physical assignments each face-level allocation represents."""
    sizes = q["sizes"]
    assert len(sizes) == 3 and sum(sizes) <= 8 and min(sizes) >= 0 and sizes.count(0) <= 1
    copies = math.factorial(sum(sizes)) // math.prod(math.factorial(x) for x in sizes)
    assert copies == q["copies"] <= 32
    keys = record["keys"]
    assert len(keys) == q["worlds"] >= 2 and len(keys) * q["legal"] <= 96
    assert sorted(keys) == keys and len({tuple(map(tuple, x)) for x in keys}) == len(keys)
    pool = Counter(sum(keys[0], []))
    faces = sorted(pool)
    assert faces == record["faces"] and 0 <= faces[0] <= faces[-1] < 54 and max(pool.values()) <= 2
    numerator = math.prod(math.factorial(n) for n in pool.values())
    multiplicities = []
    for hands in keys:
        assert [len(v) for v in hands] == sizes and Counter(sum(hands, [])) == pool
        assert all(v == sorted(v) for v in hands)
        denom = math.prod(math.factorial(n) for v in hands for n in Counter(v).values())
        assert numerator % denom == 0
        multiplicities.append(numerator // denom)
    assert sum(multiplicities) == copies and multiplicities == record["copies"]
    return np.array(multiplicities, dtype=np.float64)


def distributions(q: dict, record: dict) -> tuple[np.ndarray, np.ndarray]:
    mult = check_unseen(q, record)
    weights = np.array(record["weights"], dtype=np.float64)
    assert weights.shape == (len(record["faces"]), 3) and np.isfinite(weights).all()
    # All feasible allocations share the same normalizer at each occurrence of a face.
    logits = dict(zip(record["faces"], weights, strict=True))
    score = np.log(mult) + np.array(
        [
            math.fsum(logits[c][j] for j, hand in enumerate(hands) for c in hand)
            for hands in record["keys"]
        ]
    )
    w = np.exp(score - score.max())
    assert np.min(w) > 0
    return mult / mult.sum(), w / w.sum()


def best(logits, mean):
    candidates = [i for i, m in enumerate(mean) if max(mean) - m <= 1e-8]
    return max(candidates, key=lambda i: logits[i])


def choices(q: dict, record: dict):
    assert 2 <= q["own"] <= 8 and 2 <= q["legal"] <= 6 and q["level"] in range(13)
    assert len(q["path"]) == q["step"] >= 0 and q["seat"] in range(4) and q["eligible"] > 0
    assert q["i"] == record["i"] and len(record["visible"]) == 64
    uniform, belief = distributions(q, record)
    assert q["worlds"] <= record["draws"] <= 4096
    logits = record["logits"]
    assert len(logits) == q["legal"] and np.isfinite(logits).all()
    values = np.array(record["returns"])
    assert set(values) <= set([-3, -2, -1, 1, 2, 3]) and values.dtype.kind == "i"
    values = values.reshape((q["worlds"], q["legal"]))
    assert len(record["lines"]) == values.size
    for j, line in enumerate(record["lines"]):
        assert line[0] == j % q["legal"] and min(line) >= 0
    assert 0 <= record["changed"] <= record["checked"] <= record["evaluated"]
    assert record["minimum_gap"] >= 0 if record["evaluated"] else record["minimum_gap"] is None
    base = int(np.argmax(logits))
    naive = uniform @ values
    learned = belief @ values
    return base, best(logits, naive), best(logits, learned), naive, learned, uniform, belief, values


def metrics(q: dict, record: dict):
    base, u, b, naive, learned, uniform, belief, values = choices(q, record)
    # Use the actual assignment only now, after both decisions are fixed.
    y = record["truth"]
    assert type(y) is int and 0 <= y < len(values)
    actual = values[y]
    moved = actual[b] - actual[base]
    equal = actual[u] - actual[base]
    diff = actual[b] - actual[u]
    others = [k for k in range(len(actual)) if k != base]

    def mse(pred):
        return np.mean(((actual[others] - actual[base]) - (pred[others] - pred[base])) ** 2)

    def brier(p):
        return float(p @ p - 2 * p[y] + 1)

    return dict(
        start=actual[base],
        conditional=actual[b],
        uniform=actual[u],
        change=b != base,
        change_uniform=u != base,
        different=b != u,
        better=moved > 0,
        worse=moved < 0,
        gain=moved,
        uniform_gain=equal,
        conditional_minus_uniform=diff,
        better_than_uniform=diff > 0,
        worse_than_uniform=diff < 0,
        switched_to_win=actual[b] > 0 > actual[base],
        switched_to_loss=actual[b] < 0 < actual[base],
        after_first_ceiling=max(actual) - actual[base],
        predicted_gain=learned[b] - learned[base],
        predicted_uniform_gain=naive[u] - naive[base],
        conditional_mse=mse(learned),
        uniform_mse=mse(naive),
        mse_reduction=mse(naive) - mse(learned),
        nll=-np.log(belief[y]),
        uniform_nll=-np.log(uniform[y]),
        nll_reduction=np.log(belief[y]) - np.log(uniform[y]),
        brier_reduction=brier(uniform) - brier(belief),
        all_continuations_equivalent=np.ptp(values, axis=1).max() == 0,
    )


def intervals(rows, seed):
    values = np.array([list(v.values()) for v in rows], dtype=np.float64)
    n = len(rows)
    assert np.isfinite(values).all() and all(list(x) == list(rows[0]) for x in rows)
    rng = np.random.default_rng(seed)
    draws = np.empty((10000, values.shape[1]))
    for dest in np.split(draws, 100):
        m = len(dest)
        sample = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        weights = np.bincount(sample.ravel(), minlength=m * n).reshape(m, n)
        dest[:] = weights @ values / n
    stats = np.vstack((values.mean(0), np.quantile(draws, [0.025, 0.975], axis=0))).T
    return dict(
        n=n,
        estimates=dict(zip(rows[0], stats.tolist(), strict=True)),
        counts={
            k: sum(int(v[k]) for v in rows)
            for k in (
                "change",
                "change_uniform",
                "different",
                "better",
                "worse",
                "better_than_uniform",
                "worse_than_uniform",
                "switched_to_win",
                "switched_to_loss",
                "all_continuations_equivalent",
            )
        },
    )


def report(games, read, parts, include_results):
    seen = set()
    meta = None
    count = Counter()
    sections = defaultdict(list)
    for part in parts:
        data = json.loads(gzip.decompress(read(f"played-{part:02d}.json.gz")))
        g = games.read(f"draw/part-{part:02d}.json.gz")
        draw = json.loads(gzip.decompress(g))
        check_deals(part, draw, seen)
        questions = data["questions"]
        assert questions["part"] == part and questions["sha"] == hashlib.sha256(g).hexdigest()
        info = {k: data[k] for k in ("code", "engine", "policy", "actor", "torch", "numpy", "threads")}
        if meta is None:
            meta = info
        assert meta == info and info["threads"] == 1 and info["engine"] == draw["engine"]
        ids = [v["i"] for v in questions["rows"]]
        assert ids == sorted(set(ids)) and ids and all(i // N == part for i in ids)
        assert np.array(data["performance"]).shape == (len(ids), 2)
        for q, r in zip(questions["rows"], data["table"], strict=True):
            if include_results:
                effect = metrics(q, r)
                sections["all"].append(effect)
                sections["three" if 0 in q["sizes"] else "four"].append(effect)
                sections["lead" if q["opened"] else "follow"].append(effect)
            else:
                choices(q, r)
            count.update(
                roots=1,
                worlds=q["worlds"],
                copied_assignments=q["copies"],
                continuations=len(r["returns"]),
                redraw_different=int(r["changed_root"]),
                evaluated=r["evaluated"],
                checked=r["checked"],
                replaced=r["changed"],
            )
    return dict(
        versions=meta,
        deals=len(seen),
        counts=count,
        outcomes={
            k: intervals(sections[k], SEED + i)
            for i, k in enumerate(("all", "three", "four", "lead", "follow"))
            if k in sections
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--verify-parts", type=int, help="Integrity only, no outcome summary")
    ap.add_argument("--pilot", action="store_true", help="Use the separate group 0 for checks")
    args = ap.parse_args()
    assert __debug__
    if args.pilot:
        assert args.archive.is_dir() and not args.pack and not args.verify_parts
        parts = [0]
    else:
        assert args.verify_parts is None or 0 < args.verify_parts < PARTS
        parts = range(1, 1 + args.verify_parts) if args.verify_parts else range(1, PARTS)
    if args.pack:
        assert not args.verify_parts
        with zipfile.ZipFile(args.archive, "x") as out:
            for part in parts:
                name = f"played-{part:02d}.json.gz"
                out.writestr(zipfile.ZipInfo(name), (args.pack / name).read_bytes())
    with zipfile.ZipFile(args.games) as games:
        if args.archive.is_dir():
            result = report(
                games, lambda name: (args.archive / name).read_bytes(), parts, not args.verify_parts
            )
        else:
            with zipfile.ZipFile(args.archive) as evidence:
                assert set(evidence.namelist()) == {f"played-{i:02d}.json.gz" for i in range(1, PARTS)}
                result = report(games, evidence.read, parts, not args.verify_parts)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
