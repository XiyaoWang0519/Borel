"""Recompute one-decision search effects from the transcripts. --replay needs gd."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import zipfile

import numpy as np

N = 256
FIRST = 20000
POLICY = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"
CODE = "54924d7abae4527e56006c8c4ebffc9acd093fa630fa1bc8f9e9a994a4d6e9d2"
BASE = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
ACTOR = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"


def read(place, name):
    if place.is_dir():
        return (place / name).read_bytes()
    with zipfile.ZipFile(place) as z:
        return z.read(name)


def check_path(k, actions, net):
    assert actions and actions[0] == k
    assert all(type(i) is int and i >= 0 for i in actions)
    assert net in (-3, -2, -1, 1, 2, 3)


def validate(r, game):
    q, record = r["q"], r["record"]
    assert q["i"] == game["i"]
    sizes = q["sizes"]
    assert 0 <= q["seat"] < 4 and len(sizes) == 3 and min(sizes) >= 0
    assert 2 <= q["own"] <= 8 and sum(sizes) <= 8 and sizes.count(0) <= 1
    assert 2 <= q["legal"] <= 6 and 2 <= q["worlds"] <= q["copies"] <= 32
    assert q["worlds"] * q["legal"] <= 96
    assert q["copies"] * math.prod(math.factorial(x) for x in sizes) == math.factorial(sum(sizes))
    assert len(q["path"]) == q["step"] >= q["explicit"] >= 0
    assert record["unseen"] == sum(sizes) and record["own_cards"] == q["own"]
    assert record["min_cards"] == min([q["own"], *sizes])
    assert 0 <= record["elapsed_ms"] < 60000 and not record["budget_exhausted"]
    assert record["worlds"] == len(r["worlds"]) == 4 and record["sampler"] == "conditional"
    assert record["legal_actions"] == q["legal"] == len(r["logp"])
    assert abs(sum(math.exp(x) for x in r["logp"]) - 1) < 1e-5
    base = record["baseline"]
    assert 0 <= base < q["legal"] and math.isclose(
        math.exp(r["logp"][base]), record["baseline_probability"]
    )
    assert max(r["logp"]) - r["logp"][base] < 0.001
    top = [base] + sorted((i for i in range(q["legal"]) if i != base), key=lambda i: -r["logp"][i])[:2]
    n = len(top)
    assert r["top"] == top and record["candidates"] == n
    pool = None
    for world in r["worlds"]:
        assert list(map(len, world)) == sizes
        assert all(hand == sorted(hand) for hand in world)
        cards = sorted(c for hand in world for c in hand)
        assert min(cards) >= 0 and max(cards) < 54 and max(Counter(cards).values()) <= 2
        assert pool is None or pool == cards
        pool = cards
    weights = np.asarray(r["weights"])
    assert weights.shape == (3, sum(sizes)) and np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(0), 1, atol=1e-6, rtol=0)
    for j in range(1, len(pool)):
        if pool[j - 1] == pool[j]:
            assert np.array_equal(weights[:, j - 1], weights[:, j])
    for k, p, ret in zip(top * 4, r["paths"], r["returns"], strict=True):
        check_path(k, p, ret)
    means = np.asarray(r["returns"]).reshape(4, n).mean(0)
    assert record["means"] == means.tolist()
    best = int(means.argmax())
    assert r["choice"] == record["choice"] == top[best]
    with_prior = np.log([0.7] + [0.3 / (n - 1)] * (n - 1)) + means
    winner = int(with_prior.argmax())
    default = winner if means[winner] >= means[0] + 0.5 else 0
    assert default in (0, best)
    different = base != game["picks"][q["explicit"]]
    original = game["net"] * (-1 if q["seat"] % 2 else 1)
    before = after = original
    if best or different:
        grade = r["grade"]
        before, after = grade["net"]
        for k, p, net in zip([base, top[best]], grade["paths"], grade["net"], strict=True):
            check_path(k, p, net)
        if best == 0:
            assert before == after
    else:
        assert r["grade"] is None
    return dict(
        found=1,
        changed=int(best != 0),
        default_changed=int(default != 0),
        better=int(after > before),
        worse=int(after < before),
        won=int(before < 0 < after),
        lost=int(before > 0 > after),
        gain=after - before,
        default_gain=(after - before if default else 0),
        over_default=(0 if default else after - before),
        original_pick_diff=int(different),
        original_net_diff=int(original != before),
        original_gain=after - original,
        expected=float(means[best] - means[0]),
    )


def replay(games, part, records, pilot):
    from four_worlds import Root, engine, hand_key, match_result, source
    from select_endings import public_pool

    ref = engine()
    sha, tasks = source(games, part)
    assert records["sha"] == sha
    for (deal, game, q), r in zip(tasks[:16] if pilot else tasks, records["rows"], strict=True):
        assert r["q"] == json.loads(json.dumps(q)) and game["i"] == q["i"]
        root = Root(ref, deal, q)
        seat = q["seat"]
        assert root.visible == r["visible"]
        truth = hand_key(root.truth, seat)
        assert r["redrawn_different"] == (truth != hand_key(root.redrawn, seat))
        # Use the original state instead of the independent shuffle in solve().
        pool = public_pool(root.truth, seat)
        w = np.zeros((3, 54))
        w[:, pool] = r["weights"]
        rng = random.Random(3350000000 + q["i"])
        n = len(r["top"])
        for j, seen in enumerate(r["worlds"]):
            state = root.truth.determinize_weighted(
                seat, rng.getrandbits(64), w.ravel().tolist(), conditional=True
            )
            assert [list(h) for h in hand_key(state, seat)] == seen
            for idx in range(n * j, n * (j + 1)):
                assert match_result(ref, state, r["paths"][idx], seat) == r["returns"][idx]
        if (grade := r["grade"]) is not None:
            for path, expected in zip(grade["paths"], grade["net"], strict=True):
                assert match_result(ref, root.truth, path, seat) == expected


def intervals(rows, total):
    fields = list(rows[0])
    v = np.zeros((total, len(fields)))
    v[: len(rows)] = [[row[field] for field in fields] for row in rows]
    x, counts = np.unique(v, axis=0, return_counts=True)
    rng = np.random.default_rng(2026122998)
    # One multinomial count for every distinct vector, including the zero effect.
    b = rng.multinomial(total, counts / total, 10000) @ x / total
    summary = np.vstack([v.mean(0), np.quantile(b, [0.025, 0.975], axis=0)])
    return dict(zip(fields, summary.T.tolist(), strict=True))


def inspect(games, path, pilot, full):
    meta = None
    all_rows = []
    rows = []
    parts = [FIRST] if pilot else range(FIRST + 1, FIRST + 17)
    for part in parts:
        name = f"part-{part}.json.gz"
        draw = read(games, "draw/" + name)
        g = json.loads(gzip.decompress(draw))
        assert g["seed"] == 3292100000 + 1000 * part and g["part"] == part and g["kv_cache"]
        assert (g["source"], g["engine"], g["policy"], g["file"]) == (BASE, ENGINE, POLICY, ACTOR)
        assert [x["i"] for x in g["rows"]] == list(range(N * part, N * (part + 1)))
        p = json.loads(gzip.decompress(read(path, name)))
        assert p["part"] == part and p["sha"] == hashlib.sha256(draw).hexdigest()
        if meta is None:
            meta = p["meta"]
        assert p["meta"] == meta
        assert (meta["code"], meta["engine"], meta["policy"], meta["actor"]) == (
            CODE,
            ENGINE,
            POLICY,
            ACTOR,
        )
        assert meta["threads"] == 1
        config = meta["config"]
        assert config["top_actions"] == 3 and config["rollout_kv_cache"]
        assert config["min_worlds"] == config["max_worlds"] == 4
        assert config["sampler"] == "conditional" and config["selection"] == "mean"
        assert config["value_margin"] == config["belief_floor"] == config["max_rollout_steps"] == 0
        assert config["prior_blueprint"] == 0.7 and config["kl_temperature"] == 1
        assert config["time_ms"] == 60000 and config["rollout_batch_size"] == 12
        if full:
            from four_worlds import CFG

            assert config == asdict(CFG)
            replay(games, part, p, pilot)
        previous = part * N - 1
        for j, r in enumerate(p["rows"]):
            i = r["q"]["i"]
            assert previous < i < N * (part + 1) and r["recheck"] == (j == 0)
            previous = i
            rows.append(validate(r, g["rows"][i % N]))
            all_rows.append(r)
    total = N * len(parts)
    times = [r["record"]["elapsed_ms"] for r in all_rows]
    return dict(
        meta=meta,
        deals=None if pilot else total,
        questions=len(rows),
        rechecks=sum(r["recheck"] for r in all_rows),
        redrawn=sum(r["redrawn_different"] for r in all_rows),
        four_alive=sum(0 not in r["q"]["sizes"] for r in all_rows),
        opened=sum(r["q"]["opened"] for r in all_rows),
        worlds=4 * len(all_rows),
        distinct=sum(len(set(map(str, r["worlds"]))) for r in all_rows),
        lines=sum(len(r["paths"]) for r in all_rows),
        real_lines=2 * sum(r["grade"] is not None for r in all_rows),
        path_lengths=sum(len(p) for r in all_rows for p in r["paths"]),
        time_ms=np.percentile(times, [0, 50, 95, 100]).tolist(),
        counts={k: sum(row[k] for row in rows) for k in rows[0]},
        default_better=sum(row["default_gain"] > 0 for row in rows),
        default_worse=sum(row["default_gain"] < 0 for row in rows),
        per_deal=None if pilot else intervals(rows, total),
        per_question=intervals(rows, len(rows)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    assert __debug__ and not (a.pilot and a.pack)
    report = inspect(a.games, a.pack or a.archive, a.pilot, a.replay)
    if a.pack:
        with zipfile.ZipFile(a.archive, "x") as z:
            for part in range(FIRST + 1, FIRST + 17):
                name = f"part-{part}.json.gz"
                z.writestr(zipfile.ZipInfo(name), (a.pack / name).read_bytes())
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
