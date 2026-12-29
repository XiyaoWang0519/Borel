"""Reweight each complete action table using the last public actions. No model is needed."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from check_endings import N, PARTS, best, choices, check_deals

SEED = 2026122989


def log_weights(q, r, events, counts):
    # Deliberately no access to the true allocation. One lookup per *own* hand.
    keys = r["keys"]
    l_pass = np.zeros(len(keys))
    l_play = np.zeros(len(keys))
    l_sketch = np.zeros(len(keys))
    accepted = np.ones(len(keys), dtype=bool)
    errors = np.zeros(len(keys), dtype=int)
    seen = set()
    last = -1
    for t, relative, passed, values in events:
        assert type(t) == int and last < t < q["step"] and 0 <= relative < 3 and q["sizes"][relative] > 0
        assert type(passed) == bool and (relative, passed) not in seen
        last = t
        seen.add((relative, passed))
        ordered = sorted({tuple(k[relative]) for k in keys})
        table = dict(zip(ordered, values, strict=True))
        counts["events"] += 1
        counts["pass_events"] += int(passed)
        for n, actual, *pairs in values:
            assert type(n) == type(actual) == int and 0 <= actual < n and len(pairs) == 6
            counts["views"] += 1
            counts["forced" if n == 1 else "questions"] += 1
            for j in (0, 3):
                pick, logp, margin = pairs[j : j + 3]
                assert type(pick) == int and 0 <= pick < n
                assert math.isfinite(logp) and logp <= 0
                if n == 1:
                    assert margin is None and logp == 0
                else:
                    assert math.isfinite(margin) and margin >= 0
                    if pick == actual:
                        assert logp >= -math.log(n) - 1e-9
                    else:
                        assert logp <= -math.log(2) + 1e-9
        for j, k in enumerate(keys):
            _, actual, pick, sketch, _, _, borel, _ = table[tuple(k[relative])]
            accepted[j] &= pick == actual
            errors[j] += int(pick != actual)
            l_sketch[j] += sketch
            if passed:
                l_pass[j] += borel
            else:
                l_play[j] += borel
    assert set((r, False) for r, n in enumerate(q["sizes"]) if n) <= seen
    return l_pass, l_play, l_sketch, accepted, errors


def evaluate(q, r, events, counts):
    base, uniform_choice, belief_choice, _, _, u, b, v = choices(q, r)
    l_pass, l_play, l_sketch, accepted, errors = log_weights(q, r, events, counts)

    def weight(terms):
        logw = np.log(u) + terms
        w = np.exp(logw - logw.max())
        return w / w.sum()

    valid = u * accepted
    variants = dict(
        uniform=u,
        belief=b,
        actor=weight(l_pass + l_play),
        passes=weight(l_pass),
        plays=weight(l_play),
        sketch=weight(l_sketch),
        greedy=valid / valid.sum() if valid.sum() > 0 else u,
    )
    picks = {k: best(r["logits"], x @ v) for k, x in variants.items()}
    assert picks["uniform"] == uniform_choice and picks["belief"] == belief_choice
    # Only now join these predictions to the real hands and their outcomes.
    hit = r["truth"]
    assert 0 <= hit < len(u)
    actual = v[hit]

    def brier(p):
        return float(p @ p - 2 * p[hit] + 1)

    metrics = {"actor_brier_saved": brier(b) - brier(variants["actor"])}
    for name, p in variants.items():
        j = picks[name]
        metrics.update(
            {
                name + "_brier": brier(p),
                name + "_true": p[hit],
                name + "_saved": brier(u) - brier(p),
                name + "_vs_belief": brier(b) - brier(p),
                name + "_change": int(j != base),
                name + "_gain": actual[j] - actual[base],
                name + "_delta": actual[j] - actual[belief_choice],
                name + "_vs_uniform": actual[j] - actual[uniform_choice],
            }
        )
    metrics["uniform_to_kept"] = valid.sum()
    metrics["consistent"] = int(accepted[hit])
    metrics["unique"] = int(accepted.sum() == 1)
    metrics["absent"] = int(accepted.sum() == 0)
    metrics["different_action"] = int(picks["actor"] != belief_choice)
    metrics["better"] = int(metrics["actor_delta"] > 0)
    metrics["worse"] = int(metrics["actor_delta"] < 0)
    counts["sketch_mismatches"] += int(errors[hit])
    counts["positions_with_error"] += int(not accepted[hit])
    counts["empty"] += int(not accepted.any())
    counts["worlds"] += len(v)
    return metrics


def estimate(rows):
    keys = list(rows[0])
    assert all(list(m) == keys for m in rows)
    n = len(rows)
    values = np.array([list(m.values()) for m in rows], dtype=np.float64)
    assert np.isfinite(values).all()
    rng = np.random.default_rng(SEED)
    means = np.empty((10000, len(keys)))
    for dst in np.split(means, 100):
        m = len(dst)
        ids = rng.integers(n, size=(m, n)) + np.arange(m)[:, None] * n
        weights = np.bincount(ids.ravel(), minlength=n * m).reshape(m, n)
        dst[:] = weights @ values / n
    bounds = np.vstack([values.mean(0), np.quantile(means, [0.025, 0.975], axis=0)]).T
    return dict(n=n, intervals=dict(zip(keys, bounds.tolist(), strict=True)))


def summarize(games, played, inv, parts, technical):
    seen = set()
    counts = Counter()
    sections = defaultdict(list)
    failures = []
    checks = {k: Counter() for k in ("sketch", "u16824")}
    meta = None
    for part in parts:
        raw = games.read(f"draw/part-{part:02d}.json.gz")
        original = json.loads(gzip.decompress(raw))
        check_deals(part, original, seen)
        entries = json.loads(gzip.decompress(inv(f"past-{part:02d}.json.gz")))
        full = json.loads(gzip.decompress(played(f"played-{part:02d}.json.gz")))
        q = full["questions"]
        assert entries["part"] == q["part"] == part and q["sha"] == hashlib.sha256(raw).hexdigest()
        assert (
            entries["code"] == full["code"] and entries["engine"] == full["engine"] == original["engine"]
        )
        assert entries["threads"] == full["threads"] == 1
        assert entries["files"]["sketch"][0] == original["policy"]
        assert entries["files"]["u16824"] == [full["policy"], full["actor"]]
        info = {k: entries[k] for k in ("files", "engine", "code", "threads", "torch", "numpy")}
        if meta is None:
            meta = info
        assert info == meta and set(checks) == set(entries["checks"])
        pilot = part == 0
        if not pilot:
            assert (
                entries["questions"]
                == hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()
            )
        records = entries["records"]
        if pilot:
            records = records[: len(q["rows"])]
        local = Counter()
        for question, r, row in zip(q["rows"], full["table"], records, strict=True):
            i, n, key, events = row
            assert i == question["i"] and i // N == part and n == question["worlds"] and len(key) == 64
            m = evaluate(question, r, events, local)
            if not m["consistent"]:
                failures.append(i)
            sections["all"].append(m)
            sections["three" if 0 in question["sizes"] else "four"].append(m)
        if not pilot:
            for k, s in entries["checks"].items():
                assert s["questions"] == local["questions"] and s.get("forced", 0) == local["forced"]
                assert s["batches"] == (s["questions"] + 47) // 48
                assert 0 <= s["changed"] <= s["checks"] <= s["questions"]
                assert max(s["close"], s["batches"]) <= s["checks"] <= s["close"] + s["batches"]
                counts[k + "_max_logp_error"] = max(counts[k + "_max_logp_error"], s["logp_error"])
                checks[k].update({x: y for x, y in s.items() if x != "logp_error"})
        counts.update(local)
    assert len(seen) == N * len(parts)
    result = dict(
        inputs=meta, parts=list(parts), deals=len(seen), roots=len(sections["all"]), checks=checks
    )
    if not technical:
        result.update(
            stats=counts, mismatches=failures, results={k: estimate(v) for k, v in sections.items()}
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("played", type=Path)
    ap.add_argument("past", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--audit", type=int, nargs="+")
    args = ap.parse_args()
    assert __debug__
    parts = args.audit or list(range(1, PARTS))
    assert parts == sorted(set(parts)) and min(parts) >= 0 and max(parts) < PARTS
    names = [f"past-{i:02d}.json.gz" for i in parts]
    if args.pack:
        assert not args.audit
        with zipfile.ZipFile(args.past, "x") as out:
            for file in names:
                out.writestr(zipfile.ZipInfo(file), (args.pack / file).read_bytes())
    with ExitStack() as stack:

        def read(file):
            if file.is_dir():
                assert args.audit
                return lambda name: (file / name).read_bytes()
            return stack.enter_context(zipfile.ZipFile(file)).read

        games = stack.enter_context(zipfile.ZipFile(args.games))
        if not args.audit:
            with zipfile.ZipFile(args.past) as z:
                assert sorted(z.namelist()) == names
        report = summarize(games, read(args.played), read(args.past), parts, bool(args.audit))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
