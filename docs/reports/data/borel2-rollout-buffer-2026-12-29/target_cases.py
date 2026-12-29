"""Compare interleaved open, closed, one-row and simultaneous trajectories, including padding."""

import argparse
import hashlib
import json
from pathlib import Path

import gd
import numpy as np

from comparison import init
from returns import FILES
from train.common.buffer import Trajectory


def test_case(rng, n, readers):
    play = int(gd.Phase.Play)
    phases = (int(gd.Phase.Tribute), int(gd.Phase.BackTribute))
    count = int(rng.integers(2, 80))
    rows = np.repeat(np.arange(count), rng.integers(1, 60, count))
    rng.shuffle(rows)
    profiles = [Trajectory(i, i % 2, 0, 0) for i in range(count)]
    for j, i in enumerate(rows.tolist()):
        profiles[i].rows.append(j)
    seat = rows % 2 + 2 * rng.integers(2, size=len(rows))
    phase = np.full_like(rows, play)
    values = rng.normal(size=len(rows)).astype(np.float32)
    opened = []
    joined = 0
    for i, path in enumerate(profiles):
        if i == rows[0] or n % 23 == 0 or rng.uniform() < 0.18:
            opened.extend(path.rows)
            continue
        path.complete = True
        path.reward = float(rng.choice([-3, -2, -1, 1, 2, 3]))
        if len(path.rows) > 1 and n % 3 and rng.uniform() < 0.45:
            a, b = path.rows[:2]
            phase[a] = phase[b] = phases[i % 2]
            seat[b] = seat[a] ^ 2
            joined += 1
    values[opened] = np.nan
    data = dict(seat=seat, phase=phase)
    gamma = float(rng.choice([0.0, 0.98, 1.0]))
    lam = float(rng.choice([0.0, 0.7, 0.95, 1.0]))
    for buf in readers:
        buf.data = data
        buf.trajectories = profiles
        buf.n_rows = len(rows)
        assert buf.finalize(values, gamma, lam) == len(rows) - len(opened)
        assert not buf.done[opened].any()
        assert not buf.advantage[opened].any() and not buf.returns[opened].any()
        assert np.isfinite(buf.advantage).all() and np.isfinite(buf.returns).all()
    for key in ("reward", "done", "samples", "advantage", "returns"):
        a, b = (getattr(buf, key) for buf in readers)
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    return len(rows), len(opened), joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path)
    args = parser.parse_args()
    assert __debug__ and [hashlib.sha256(f.read_bytes()).hexdigest() for f in args.files] == FILES
    rng = np.random.default_rng(2026122994)
    buffers = [init(f) for f in args.files]
    results = np.array([test_case(rng, n, buffers) for n in range(256)])
    assert (results[:, 1] > 0).all() and results[:, 2].sum() and np.any(results[:, 1] == results[:, 0])
    rows, open_rows, shared = results.sum(0).tolist()
    print(json.dumps(dict(cases=len(results), rows=rows, open_rows=open_rows, simultaneous=shared)))


if __name__ == "__main__":
    main()
