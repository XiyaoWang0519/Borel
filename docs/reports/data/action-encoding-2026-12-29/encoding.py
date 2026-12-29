"""Compare one Python call per action with one call on the original list. No model needed."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

SEED = 2026122995
GROUPS = 12
REPS = 6
BANDS = ("2-9", "10-99", "100+")


def scalar(engine, state, seat, actions):
    return np.stack([engine.encode_action(a, state, seat) for a in actions])


def batch(engine, state, seat, actions):
    return engine.encode_actions(actions, state, seat)


def record(group, count, seed, profile="house"):
    import gd

    engine = gd.Engine(getattr(gd.RuleConfig, profile)(), gd.ActionConfig.full())
    engine.auto_pass = False
    steps = Counter()
    digest = hashlib.sha256()
    bands = [[] for name in BANDS]
    samples = 0
    for match in range(count):
        state = gd.MatchState()
        engine.new_match(state, seed + match)
        for k in range(3):
            if k:
                engine.begin_round(state)
            while state.phase != gd.Phase.RoundEnd:
                actions = engine.legal_actions(state)
                seat = int(state.to_move)
                assert len(actions) and 0 <= seat < 4
                before = state.serialize()
                row = (engine, state, seat, actions)
                a, b = scalar(*row), batch(*row)
                assert before == state.serialize() and a.dtype == b.dtype == np.float32
                assert a.shape == b.shape == (len(actions), gd.ACT_DIM)
                assert b.flags.c_contiguous and b.flags.owndata
                assert a.tobytes() == b.tobytes()
                digest.update(len(actions).to_bytes(8, "little"))
                digest.update(b.tobytes())
                samples += len(actions)
                steps[state.phase.name] += 1
                if len(actions) > 1:
                    index = int(len(actions) >= 10) + int(len(actions) >= 100)
                    bands[index].append((engine, gd.MatchState.deserialize(before), seat, actions))
                pick = engine.greedy(state)
                assert 0 <= pick < len(actions)
                engine.apply(state, actions[pick])
            engine.end_round(state)
            if state.winner >= 0:
                break

    observations = []
    for rows in bands:
        assert rows
        times = []
        for rep in range(REPS):
            ns = [None, None]
            first = (rep + group) % 2
            for i in (first, 1 - first):
                make = (scalar, batch)[i]
                start = time.process_time_ns()
                for args in rows:
                    make(*args)
                ns[i] = time.process_time_ns() - start
            times.append(ns)
        observations.append(
            dict(
                n=len(rows),
                candidates=sum(len(t[-1]) for t in rows),
                widest=max(len(t[-1]) for t in rows),
                ns=times,
            )
        )
    return dict(
        group=group,
        seed=seed,
        matches=count,
        profile=profile,
        actions=samples,
        events=dict(steps),
        digest=digest.hexdigest(),
        bands=observations,
    )


def summarize(rows):
    assert len(rows) == GROUPS
    events = Counter()
    total = 0
    for group, item in enumerate(rows):
        assert item["group"] == group and item["matches"] == 4 and item["profile"] == "house"
        assert item["seed"] == 3319200000 + 100 * group and len(bytes.fromhex(item["digest"])) == 32
        assert len(item["bands"]) == 3
        singles = sum(item["events"].values()) - sum(b["n"] for b in item["bands"])
        assert singles >= 0 and singles + sum(b["candidates"] for b in item["bands"]) == item["actions"]
        for (low, high), b in zip(((2, 9), (10, 99), (100, 10**6)), item["bands"], strict=True):
            assert (
                0 < b["n"] and low * b["n"] <= b["candidates"] <= b["widest"] * b["n"] <= high * b["n"]
            )
        total += item["actions"]
        events.update(item["events"])
    assert set(events) == {"Tribute", "BackTribute", "Play"}
    t = np.array([[band["ns"] for band in row["bands"]] for row in rows])
    assert t.shape == (GROUPS, 3, REPS, 2) and t.dtype.kind == "i" and t.min() > 0
    ns = t.sum(2)
    idx = np.random.default_rng(SEED).integers(GROUPS, size=(10000, GROUPS))

    def stats(pairs, bands):
        s = pairs.sum(0)
        a, b = pairs[idx].sum(1).T
        return dict(
            n=sum(v["n"] for v in bands),
            candidates=sum(v["candidates"] for v in bands),
            widest=max(v["widest"] for v in bands),
            ms=(s / REPS / 1e6).tolist(),
            saved=[1 - s[1] / s[0], *np.quantile(1 - b / a, [0.025, 0.975]).tolist()],
        )

    output = dict(events=dict(events), actions=total)
    output["all"] = stats(ns.sum(1), [v for row in rows for v in row["bands"]])
    for j, label in enumerate(BANDS):
        output[label] = stats(ns[:, j], [r["bands"][j] for r in rows])
    return output


def stress(file):
    """Re-use the independent Botzone openings, never the players' scores."""
    import gd
    from infra.history_artifacts import engine_digest

    packet = json.loads(file.read_text())
    assert packet["engine"] == engine_digest()
    rows = packet["rows"]
    assert len(rows) == len({r["seed"] for r in rows}) == 96
    engine = gd.Engine(gd.RuleConfig.botzone())
    engine.auto_pass = False
    state = gd.MatchState()
    for row in rows:
        engine.new_match(state, row["seed"])
        seat = int(state.to_move)
        actions = engine.legal_actions(state)
        assert len(actions) == row["choices"] >= 4000
        encoded = engine.encode_actions(actions, state, seat)
        assert encoded.shape == (len(actions), gd.ACT_DIM) and encoded.dtype == np.float32
        assert hashlib.sha256(encoded.tobytes()).hexdigest() == row["matrix"]
        assert encoded.tobytes() == scalar(engine, state, seat, actions).tobytes()
    return dict(
        n=len(rows), total=sum(v["choices"] for v in rows), widest=max(v["choices"] for v in rows)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--run", action="store_true")
    m.add_argument("--pilot", choices=["house", "ogd", "botzone"])
    p.add_argument("--compare", type=Path)
    p.add_argument("--wide", type=Path, help="Also replay the independent wide-opening draw.json")
    a = p.parse_args()
    assert __debug__
    if a.pilot:
        item = record(0, 1, 3319100000, a.pilot)
        with a.file.open("x") as f:
            print(json.dumps(item), file=f)
        return
    if a.run:
        with a.file.open("x") as f:
            for j in range(GROUPS):
                item = record(j, 4, 3319200000 + 100 * j)
                print(json.dumps(item), file=f, flush=True)
    rows = [json.loads(r) for r in a.file.read_text().splitlines()]
    stats = summarize(rows)
    if a.compare:
        other = [json.loads(r) for r in a.compare.read_text().splitlines()]
        summarize(other)
        for x, y in zip(rows, other, strict=True):
            for item in (x, y):
                for v in item["bands"]:
                    del v["ns"]
            assert x == y
    if a.wide:
        stats["stress"] = stress(a.wide)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
