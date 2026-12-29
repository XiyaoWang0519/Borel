"""Compare 32-draw distributions. Needs the recorded belief and world archives."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path
import zipfile

import numpy as np

from check_belief import N, PARTS, load, paired_sums, verify

SEED = 2026122917
WORLDS = 32
ARMS = ("uniform", "belief", "conditional")


def read(source: Path, i: int):
    member = f"worlds-{i:02}.npz"
    if source.is_dir():
        blob = (source / member).read_bytes()
    else:
        with zipfile.ZipFile(source) as z:
            blob = z.read(member)
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def check_block(source, beliefs, number, *, limit=N):
    data = read(source, number)
    public, receipt = load(beliefs, number)
    raw = verify(public, receipt, number, N)["u16824"]
    assert data["draw"].item() == receipt["sha256"]
    assert data["scores"].item() == hashlib.sha256(raw.tobytes()).hexdigest()
    choice = np.flatnonzero(public["rows"][:, 0] % 4 == 1)[:limit]
    assert np.array_equal(data["rows"][:, :5], public["rows"][choice])
    n = len(choice)
    truth = data["truth"]
    assert np.array_equal(truth.transpose(0, 2, 1), public["labels"][choice])
    assert data["hands"].shape == (n, 3, WORLDS, 3, 54)
    assert data["hands"].dtype == np.uint8
    assert (data["hands"].sum(-2) == public["unseen"][choice, None, None, :]).all()
    assert (data["hands"].sum(-1) == public["sizes"][choice, None, None, :]).all()
    assert data["seconds"].shape == (n, 3) and np.isfinite(data["seconds"]).all()
    assert (data["seconds"] > 0).all()
    ids, t, seat, level, count, move, reply = data["rows"].T
    assert ((move >= 0) & (move < count)).all()
    valid = reply >= 0
    assert ((-2 <= reply) & (reply <= 2)).all()
    assert data["replies"].shape == (n, 3, WORLDS)
    assert ((data["replies"][valid] >= 0) & (data["replies"][valid] <= 2)).all()
    assert (data["replies"][~valid] == reply[~valid, None, None]).all()
    return data


def ranks(cards: np.ndarray) -> np.ndarray:
    suit = cards[..., :52].reshape(*cards.shape[:-1], 13, 4).sum(-1)
    return np.concatenate([suit, cards[..., 52:]], axis=-1)


def corrected(error: np.ndarray, prob: np.ndarray):
    return error**2 - prob * (1 - prob) / (WORLDS - 1)


@lru_cache(maxsize=None)
def uniform(n: int, k: int, size: int, actual: int) -> float:
    score = 0.0
    for j in range(k + 1):
        p = math.comb(k, j) * math.comb(n - k, size - j) / math.comb(n, size) if size >= j else 0.0
        score += (p - float(j == actual)) ** 2
    return score


def measure(data):
    truth = ranks(data["truth"]).astype(np.int64)
    samples = ranks(data["hands"])
    error = np.zeros((len(truth), 3, 3, 15))
    for k in range(9):
        pred = (samples == k).mean(2)
        actual = truth[:, None] == k
        error += corrected(pred - actual, pred)
    # Independent analytic check for the uniform arm.
    sizes = truth.sum(-1)
    remaining = truth.sum(1)
    total = sizes.sum(1)
    exact = np.vectorize(uniform, otypes=[float])(
        total[:, None, None], remaining[:, None], sizes[:, :, None], truth
    )
    value = np.concatenate([error, exact[:, None]], axis=1)
    active = (sizes > 0)[:, None, :, None]
    per_rank = (value * active).sum(2) / active.sum(2)
    cols = np.arange(15)
    mask = (cols == data["rows"][:, 3, None]) | (cols >= 13)
    high = (per_rank * mask[:, None]).sum(-1) / 3
    actual = data["rows"][:, 6, None]
    target = data["replies"]
    metrics = dict(rank=per_rank.mean(2), power=high)
    for label, k in [("any", 1), ("ordinary", 2)]:
        p = (target >= k).mean(2)
        metrics[label] = corrected(p - (actual >= k), p)
    return metrics


def summary(ids, x, seed):
    keys = list(ARMS)
    if x.shape[-1] == 4:
        keys += ["analytic_uniform"]
    columns = {name: x[:, i] for i, name in enumerate(keys)}
    columns.update(
        conditional_minus_belief=x[:, 2] - x[:, 1], conditional_minus_uniform=x[:, 2] - x[:, 0]
    )
    if len(keys) == 4:
        columns["uniform_minus_analytic"] = x[:, 0] - x[:, 3]
    values = paired_sums(ids, np.column_stack(list(columns.values())), seed) / len(ids)
    out = dict(deals=len(ids))
    for key, a in zip(columns, values.T, strict=True):
        out[key] = [float(a[0]), *np.quantile(a[1:], [0.025, 0.975]).tolist()]
    return out


def check(path, beliefs, parts, *, limit=N, verify_only=False):
    stats = {}
    rows = []
    timing = []
    for i in range(parts):
        data = check_block(path, beliefs, i, limit=limit)
        rows.append(data["rows"])
        timing.append(data["seconds"])
        for name, scores in measure(data).items():
            stats.setdefault(name, []).append(scores)
    frame = np.concatenate(rows)
    times = np.concatenate(timing)
    assert verify_only or (parts == PARTS and limit == N)
    return report(frame, times, stats, verify_only)


def report(frame, times, stats, verify_only=False):
    ids = frame[:, 0]
    valid = frame[:, 6] >= 0
    assert len(set(ids)) == len(ids)
    out = dict(
        deals=len(ids),
        samples=len(frame) * 3 * WORLDS,
        reply_questions=int(valid.sum()),
        passes=int((frame[:, 6] == -2).sum()),
        finished=int((frame[:, 6] == -1).sum()),
        seconds=times.sum(0).tolist(),
        median_ms_per_32=np.median(times * 1000, axis=0).tolist(),
    )
    if not verify_only:
        for j, (label, vals) in enumerate(stats.items()):
            x = np.concatenate(vals)
            keep = valid if label in ("any", "ordinary") else np.ones(len(x), bool)
            out[label] = summary(ids[keep], x[keep], SEED + j)
        out["by_start"] = {}
        for i, begin in enumerate((12, 36, 60)):
            subset = ids % 3 == i
            out["by_start"][begin] = summary(
                ids[subset], np.concatenate(stats["rank"])[subset], SEED + 10 + i
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beliefs", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--verify-parts", type=int)
    args = parser.parse_args()
    if args.pack:
        assert args.path.is_dir() and args.verify_parts is None
        with zipfile.ZipFile(args.pack, "x") as f:
            for j in range(PARTS):
                name = f"worlds-{j:02}.npz"
                f.writestr(zipfile.ZipInfo(name), (args.path / name).read_bytes())
        args.path = args.pack
    result = check(
        args.path, args.beliefs, args.verify_parts or PARTS, verify_only=args.verify_parts is not None
    )
    print(json.dumps(result, indent=2, allow_nan=False))
