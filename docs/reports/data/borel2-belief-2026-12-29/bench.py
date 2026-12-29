"""Alternate the two conditioned redeal implementations on fixed, untouched positions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import subprocess
import sys
import time
import os

import numpy as np

SEED = 2026122922
REPEAT = 2
BLOCKS = 16


def time_one(episodes, beliefs, original, part):
    import torch
    import gd
    from check_belief import load, verify, N
    from check_worlds import read
    from frames import source, find
    from train.rollout_targets import hidden_counts

    torch.set_num_threads(1)
    assert (
        Path(gd.__file__).resolve().parent.parent
        == Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).resolve()
    )
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    draw, deals, digest = source(episodes, part)
    data, info = load(beliefs, part)
    logits = verify(data, info, part, N)["u16824"]
    old = read(original, part)
    assert digest == info["sha256"] == old["draw"].item()
    elapsed = []
    samples = []
    rows = np.flatnonzero(data["rows"][:, 0] % 4 == 1)
    for j, row in enumerate(rows):
        i, prefix, seat, level, count = map(int, data["rows"][row])
        assert np.array_equal(data["rows"][row], old["rows"][j, :5])
        view, state = find(engine, deals[i % N], draw["rows"][i % N])
        assert view.identity() == data["inputs"][row].tobytes() and view.seat == seat
        rng = random.Random(3294200000 + i)
        seeds = [rng.getrandbits(64) for _ in range(32)]
        p = torch.from_numpy(logits[row].astype(np.float32)).softmax(-1)
        weights = p.T.contiguous().view(-1).tolist()
        start = time.process_time()
        worlds = [state.determinize_weighted(seat, s, weights, conditional=True) for s in seeds]
        elapsed.append(time.process_time() - start)
        hands = np.stack([hidden_counts(world, seat) for world in worlds]).astype(np.uint8)
        del worlds
        np.testing.assert_array_equal(hands, old["hands"][j, 2])
        samples.append(hands)
    return dict(
        seconds=elapsed,
        indices=data["rows"][rows, 0].tolist(),
        sha256=hashlib.sha256(np.stack(samples).tobytes()).hexdigest(),
    )


def check(rows):
    assert len(rows) == BLOCKS * REPEAT
    wall = []
    seen = set()
    for part in range(BLOCKS):
        items = [row for row in rows if row["part"] == part]
        assert [row["repeat"] for row in items] == [0, 1]
        assert [row["first"] for row in items] == [part % 2, 1 - part % 2]
        all_runs = [run for row in items for run in row["results"]]
        assert len(all_runs) == 4 and len({run["sha256"] for run in all_runs}) == 1
        ids = all_runs[0]["indices"]
        assert sorted(set(ids)) == ids and all(i // 256 == part and i % 4 == 1 for i in ids)
        assert not seen.intersection(ids)
        seen.update(ids)
        assert all(run["indices"] == ids for run in all_runs)
        values = np.array([run["seconds"] for run in all_runs])
        assert values.shape == (4, len(ids)) and np.isfinite(values).all() and (values > 0).all()
        wall.append(values.reshape(REPEAT, 2, -1).mean(0))
    totals = np.stack([a.sum(1) for a in wall])
    rng = np.random.default_rng(SEED)
    sims = totals[rng.integers(BLOCKS, size=(10000, BLOCKS))].sum(1)
    lower, upper = np.quantile(1 - sims[:, 1] / sims[:, 0], [0.025, 0.975])
    a, b = totals.sum(0)
    return dict(
        deals=len(seen),
        samples=32 * len(seen),
        counts=[m.shape[1] for m in wall],
        median_ms=np.median(np.concatenate(wall, axis=1) * 1000, axis=1).tolist(),
        total_s=[a, b],
        saved=[1 - b / a, lower, upper],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--part", type=int)
    p.add_argument("--inputs", type=Path, nargs=3, metavar=("EPISODES", "BELIEFS", "WORLDS"))
    p.add_argument("--builds", type=Path, nargs=2, metavar=("LOG", "FAST"))
    args = p.parse_args()
    assert __debug__
    if args.part is not None:
        print(json.dumps(time_one(*args.inputs, args.part), allow_nan=False))
        return
    if args.builds:
        runs = []
        for repeat in range(REPEAT):
            for part in range(BLOCKS) if repeat == 0 else reversed(range(BLOCKS)):
                name = args.output / f"timing-{part:02}-{repeat}.json"
                if name.is_file():
                    continue
                first = (part + repeat) % 2
                results = [None, None]
                for arm in [first, 1 - first]:
                    env = dict(os.environ)
                    env["PYTHONPATH"] = (
                        str(args.builds[arm].resolve() / "python") + os.pathsep + env["PYTHONPATH"]
                    )
                    cmd = [
                        sys.executable,
                        __file__,
                        args.output,
                        "--part",
                        str(part),
                        "--inputs",
                        *args.inputs,
                    ]
                    results[arm] = json.loads(subprocess.check_output(cmd, env=env))
                row = dict(repeat=repeat, part=part, first=first, results=results)
                with name.open("x") as f:
                    json.dump(row, f, separators=(",", ":"), allow_nan=False)
                print(part, repeat, len(results[0]["indices"]), flush=True, file=sys.stderr)
    if args.output.is_dir():
        runs = [json.loads(p.read_text()) for p in sorted(args.output.glob("timing-*.json"))]
    else:
        runs = json.loads(args.output.read_text())
    result = check(runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
