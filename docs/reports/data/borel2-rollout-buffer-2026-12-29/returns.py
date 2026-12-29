"""Time only target assignment on self-play trajectories reconstructed from the original deals."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

SEED = 2026122993
GAMES = "4c5e607703d64435f4c0de66e0406775223f59ea0f1de82556d93d857ee9b315"
FILES = [
    "6bb89e237591a363a0fa05ab2a92b498a56cec2d857bf34f25b40f2a906bc5c7",
    "bf69ac7f5f8f73de1ba6fd19f5f9b8e660d3b7cfe413958fcb0754b6dd56a6be",
]


def layout(games, group):
    import gd
    from eval.duplicate import generate_deals, deal_set_sha256
    from train.common.buffer import Trajectory

    # All seats count as learners. Reproduce interleaved row numbers from the actual choices.
    by_team = {}
    seats = []
    for part in range(4 * group, 4 * group + 4):
        raw = json.loads(gzip.decompress(games.read(f"draw/part-{part:02}.json.gz")))
        assert raw["part"] == part and raw["seed"] == 3292100000 + 1000 * part
        deals = generate_deals(256, raw["seed"])
        assert deal_set_sha256(deals) == raw["hash"]
        env = gd.VecEnv(256, 1, raw["seed"], encode=False)
        env.reset(deals)
        logs = raw["rows"]
        active = np.ones(256, bool)
        ptr = np.zeros(256, int)
        for _ in range(500):
            wave = env.pending()
            for end in env.drain_finished_rounds():
                i = int(end.env_id)
                if not active[i]:
                    continue
                assert int(end.match_id) == 0 and list(end.order) == logs[i]["order"]
                assert end.seat_return[0] == logs[i]["net"] and ptr[i] == len(logs[i]["picks"])
                active[i] = False
            if not active.any():
                break
            slots = np.asarray(wave.env_id)
            widths = np.diff(wave.offsets)
            actions = np.asarray(wave.greedy_choice).copy()
            players = np.asarray(wave.seat)
            assert (np.asarray(wave.phase)[active[slots]] == int(gd.Phase.Play)).all()
            for k in np.flatnonzero(active[slots]):
                i = int(slots[k])
                pick = logs[i]["picks"][ptr[i]]
                ptr[i] += 1
                assert 0 <= pick < widths[k]
                actions[k] = pick
                if widths[k] > 1:
                    s = int(players[k])
                    team = s % 2
                    key = (part * 256 + i, team)
                    if key not in by_team:
                        sign = 1 - 2 * team
                        by_team[key] = Trajectory(
                            *key, 0, 0, complete=True, reward=sign * logs[i]["net"]
                        )
                    by_team[key].rows.append(len(seats))
                    seats.append(s)
            env.step(actions)
        assert not active.any()
        del env
    return list(by_team.values()), dict(
        seat=np.array(seats), phase=np.full(len(seats), int(gd.Phase.Play))
    )


def run(games, files, group):
    from comparison import init

    paths, data = layout(games, group)
    n = len(data["seat"])
    values = np.random.default_rng(SEED + group).normal(size=n).astype(np.float32)
    pair = [init(path) for path in files]
    for buf in pair:
        buf.trajectories = paths
        buf.n_rows = n
        buf.data = data
        assert buf.finalize(values) == n
    results = []
    for rep in range(6):
        seconds = [None, None]
        first = (rep + group) % 2
        for i in (first, 1 - first):
            start = time.process_time_ns()
            assert pair[i].finalize(values) == n
            seconds[i] = time.process_time_ns() - start
        results.append(seconds)
        h = hashlib.sha256()
        for key in ("samples", "done", "reward", "advantage", "returns", "value"):
            x, y = (getattr(p, key) for p in pair)
            assert x.dtype == y.dtype and x.shape == y.shape == (n,)
            assert x.tobytes() == y.tobytes() and np.isfinite(x).all()
            h.update(x.tobytes())
        assert pair[0].done.sum() == len(paths)
        assert np.array_equal(np.sort(pair[0].samples), np.arange(n))
    return dict(
        group=group,
        n=n,
        paths=len(paths),
        width=max(len(p.rows) for p in paths),
        digest=h.hexdigest(),
        ns=results,
    )


def check(runs):
    assert len(runs) == 16
    for j, r in enumerate(runs):
        assert r["group"] == j and r["n"] >= r["paths"] >= 1024 and r["width"] > 0
        assert r["n"] <= r["width"] * r["paths"] and len(bytes.fromhex(r["digest"])) == 32
    t = np.asarray([x["ns"] for x in runs])
    assert t.shape == (16, 6, 2) and t.min() > 0 and t.dtype.kind == "i"
    speed = t.sum(1)
    draws = np.random.default_rng(SEED).integers(16, size=(10000, 16))
    a, b = speed[draws].sum(1).T
    return dict(
        rows=sum(r["n"] for r in runs),
        paths=sum(r["paths"] for r in runs),
        mean_ms=(t.mean((0, 1)) / 1e6).tolist(),
        saved=[
            1 - speed[:, 1].sum() / speed[:, 0].sum(),
            *np.quantile(1 - b / a, [0.025, 0.975]).tolist(),
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--run", nargs=3, type=Path, metavar=("GAMES", "BEFORE", "AFTER"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--compare", type=Path, help="Compare every replayed digest. Ignore CPU time.")
    a = p.parse_args()
    assert __debug__
    if a.run:
        import torch

        torch.set_num_threads(1)
        assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in a.run] == [GAMES, *FILES]
        with zipfile.ZipFile(a.run[0]) as z, a.record.open("x") as out:
            for group in range(1 if a.smoke else 16):
                row = run(z, a.run[1:], group)
                print(json.dumps(row), file=out, flush=True)
                print(group, row["n"], flush=True)
    if not a.smoke:
        runs = [json.loads(row) for row in a.record.read_text().splitlines()]
        results = check(runs)
        if a.compare:
            reference = [json.loads(row) for row in a.compare.read_text().splitlines()]
            check(reference)
            for actual, saved in zip(runs, reference, strict=True):
                assert actual | {"ns": None} == saved | {"ns": None}
        print(json.dumps(results))


if __name__ == "__main__":
    main()
