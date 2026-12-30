"""Rebuild timing intervals. With --engine, replay every effective move without a model."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def replayer(seed, n, digest):
    import gd
    from eval.duplicate import generate_deals, deal_set_sha256
    from eval.history_events import resolve_forced_passes
    from infra.history_artifacts import engine_digest

    assert engine_digest() == ENGINE
    hands = generate_deals(n, seed)
    assert deal_set_sha256(hands) == digest
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False

    def replay(i, trace, score):
        state = gd.MatchState()
        engine.set_deal(state, hands[i])
        prefix = 0
        for seat, t, size, _, pick in trace:
            prefix += resolve_forced_passes(engine, state)
            assert state.phase == gd.Phase.Play and state.to_move == seat and t == prefix
            moves = engine.legal_actions(state)
            assert len(moves) == size
            engine.apply(state, moves[pick])
            prefix += 1
        resolve_forced_passes(engine, state)
        assert state.phase == gd.Phase.RoundEnd
        assert list(engine.end_round(state).order) == score["order"]

    return replay


def validate(record, rep, gpu, engine):
    assert record["rep"] == rep and record["system"] == "Linux" and record["threads"] == 1
    assert record["device"] == ("Tesla T4" if gpu else "cpu")
    assert record["precision"] == "highest" and record["override"] is None
    assert record["order"] == (["reference", "batched"] if rep % 2 == 0 else ["batched", "reference"])
    n, size = (1, 1) if rep == 99 else ((4, 4) if gpu else (3, 2))
    lo, hi = (1, 4) if gpu else ((1, 4), (1, 2), (2, 4))[rep % 3]
    seed = 3294300000 + rep * 1000
    base, batched = record["reference"], record["batched"]
    left, right = base["report"], batched["report"]
    for field in ("source", "model", "engine", "deals", "config", "shallow", "deep", "seed"):
        assert left[field] == right[field]
    assert left["engine"] == ENGINE and left["seed"] == seed
    assert left["config"] == dict(
        architecture="borel3",
        slots=64,
        balance=True,
        pooled=False,
        shared=gpu or rep % 2 == 0,
        feedback=gpu or (rep // 2) % 2 == 1,
        width=384 if gpu else 32,
        head_dim=64 if gpu else 16,
        move_width=128 if gpu else 16,
    )
    replay = replayer(seed, n, left["deals"]) if engine else None
    for timing, batch in ((base, None), (batched, size)):
        report = timing["report"]
        assert (report["shallow"], report["fixed_depth"], report["deep"]) == (lo, lo, hi)
        ev = report["evaluator"]
        assert ev["batch_size"] == batch and ev["torch"] == record["torch"]
        assert ev["precision"] == "highest" and ev["dtype"] == "torch.float32"
        assert ev["device"] == ("cuda:0" if gpu else "cpu")
        assert timing["cpu"] > 0 and timing["wall"] > 0
        assert timing["peak"] > 0 if gpu else timing["peak"] is None
        if "rescored_decisions" in ev:
            assert "replayed_deals" not in ev and "rescored" in timing
            if batch is None:
                assert not timing["rescored"]
            assert len(timing["rescored"]) == ev["rescored_decisions"]
            seen = set()
            for lane, step, pick in timing["rescored"]:
                assert 0 <= lane < 3 * n and step >= 0 and (lane, step) not in seen
                seen.add((lane, step))
                arm = (0, 2, 3)[lane % 3]
                row = timing["moves"][lane // 3][arm][step]
                assert row[2] >= 2 and row[-1] == pick
            retries = []
        else:
            assert "rescored" not in timing
            retries = ev["replayed_deals"]
        assert retries == sorted(set(retries)) and len(retries) == len(timing["retries"])
        if batch is None:
            assert not retries
        for deal, attempt in zip(retries, timing["retries"], strict=True):
            assert 0 <= deal < n and len(attempt) == 3
            assert any(choice[-1] is None for line in attempt for choice in line)
        assert len(report["records"]) == len(timing["moves"]) == n
        diffs = []
        for i, (row, game) in enumerate(zip(report["records"], timing["moves"], strict=True)):
            assert game[0] == game[1] and row["shallow"]["first"] == row["shallow"]["swapped"]
            assert len(game) == 4
            for arm, trace in enumerate(game):
                outcome = row["deep" if arm >= 2 else "shallow"]["swapped" if arm % 2 else "first"]
                order = outcome["order"]
                assert sorted(order) == [0, 1, 2, 3] and outcome["winning_team"] == order[0] % 2
                assert outcome["gain"] == 4 - order.index(order[0] ^ 2)
                assert outcome["seat_return"] == [
                    outcome["gain"] * (1 if x % 2 == order[0] % 2 else -1) for x in range(4)
                ]
                assert len(trace) == outcome["decisions"] and trace[0][1] == 0
                prefix = -1
                for seat, t, count, depth, pick in trace:
                    assert 0 <= seat < 4 and t > prefix and 0 <= pick < count
                    assert depth == (hi if seat == arm - 2 else lo)
                    prefix = t
                if replay:
                    replay(i, trace, outcome)
            delta = (
                row["deep"]["first"]["seat_return"][0] + row["deep"]["swapped"]["seat_return"][1]
            ) / 2
            assert row["difference"] == delta
            diffs.append(delta)
        assert np.mean(diffs) == report["mean_gain"]
        if n > 1:
            keys = np.random.default_rng(seed).integers(0, n, (2000, n))
            means = np.array(diffs)[keys].mean(1)
            tail = (1 - 0.95) / 2
            assert np.quantile(means, [tail, 1 - tail]).tolist() == report["bootstrap_95_ci"]
        else:
            assert report["bootstrap_95_ci"] is None
    return dict(
        deals=n,
        legs=4 * n,
        decisions=sum(len(line) for game in base["moves"] for line in game),
        replayed=len(batched["retries"]),
        rescored=len(batched.get("rescored", [])),
        changed_paths=sum(
            t != u
            for a, b in zip(base["moves"], batched["moves"], strict=True)
            for t, u in zip(a, b, strict=True)
        ),
        changed_records=sum(a != b for a, b in zip(left["records"], right["records"], strict=True)),
    )


def summary(rows, gpu, engine):
    checked = {i: validate(r, i, gpu, engine) for i, r in rows.items()}
    keys = sorted(set(rows) - {99})
    sources = {r["reference"]["report"]["source"] for r in rows.values()}
    assert len(sources) == 1 and 99 in rows
    current = "rescored" in rows[99]["batched"]
    assert all(("rescored" in row["batched"]) == current for row in rows.values())
    start = 12 if gpu else 20 if current else 0
    assert keys == list(range(start, start + len(keys)))
    result = dict(parts=keys, warmup=checked[99], source=next(iter(sources)))
    if not keys:
        return result
    result["counts"] = {k: sum(checked[i][k] for i in keys) for k in checked[99]}
    for mode in ("reference", "batched"):
        if gpu:
            result[mode + "_peak"] = max(rows[i][mode]["peak"] for i in keys)
    b = np.random.default_rng(2026122987).integers(len(keys), size=(10000, len(keys)))
    for timer in ("wall", "cpu"):
        x, y = [np.array([rows[k][name][timer] for k in keys]) for name in ("reference", "batched")]

        def savings(a, c):
            return 100 * (1 - c.sum(axis=-1) / a.sum(axis=-1))

        result[timer] = dict(
            reference=x.mean(),
            batched=y.mean(),
            less=int((y < x).sum()),
            savings=[savings(x, y), *np.percentile(savings(x[b], y[b]), [2.5, 97.5]).tolist()],
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--cpu", type=Path)
    ap.add_argument("--gpu", type=Path)
    ap.add_argument("--engine", action="store_true")
    ap.add_argument("--check", action="store_true", help="Do not write when checking loose records")
    a = ap.parse_args()
    assert __debug__
    if a.cpu or a.gpu:
        blobs = {
            f"{d}/{f.name}": f.read_bytes()
            for d, p in (("cpu", a.cpu), ("gpu", a.gpu))
            if p
            for f in sorted(p.glob("rep-*.json.gz"))
        }
    else:
        with zipfile.ZipFile(a.archive) as z:
            blobs = {k: z.read(k) for k in z.namelist()}
            assert len(blobs) == len(z.namelist())
    groups = {}
    for name, blob in blobs.items():
        where, key = name.split("/")
        assert where in ("cpu", "gpu")
        row = json.loads(gzip.decompress(blob))
        rep = row["rep"]
        assert key == f"rep-{rep:02}.json.gz"
        assert rep == 99 or rep in (range(12, 20) if where == "gpu" else [*range(12), *range(20, 32)])
        groups.setdefault(where, {})[rep] = row
    assert groups
    out = {d: summary(data, d == "gpu", a.engine) for d, data in groups.items()}
    assert len({v["source"] for v in out.values()}) == 1
    print(json.dumps(out, allow_nan=False, indent=2))
    if (a.cpu or a.gpu) and not a.check:
        with zipfile.ZipFile(a.archive, "x") as z:
            for name, blob in blobs.items():
                z.writestr(zipfile.ZipInfo(name), blob)


if __name__ == "__main__":
    main()
