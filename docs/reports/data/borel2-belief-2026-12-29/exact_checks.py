"""Compare sampled and exact rank errors. Pack needs PyTorch, checking uses NumPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_belief import PARTS, N, SCALES, load, verify, paired_sums
from check_worlds import check_block, measure, ranks
from marginal import check_small, exact, hypergeom
from probability import adjust

SEED = 2026122921


def generate(episodes: Path, worlds: Path, parts: int):
    import torch

    torch.set_num_threads(1)
    raw, logits, contents = [], [], []
    for part in range(parts):
        data, info = load(episodes, part)
        scores = verify(data, info, part, N)["u16824"]
        block = check_block(worlds, episodes, part)
        metrics = measure(block)["rank"]
        selected = data["rows"][:, 0] % 4 == 1
        val = scores[selected].astype(np.float32)
        prob = torch.from_numpy(val).softmax(-1).numpy()
        count = block["truth"].sum(1)
        assert np.array_equal(count, data["unseen"][selected])
        raw.append(prob[count > 0])
        logits.append(val[count > 0])
        contents.append((block["rows"], block["truth"], metrics))
    rows, truth, metrics = map(np.concatenate, zip(*contents, strict=True))
    return dict(
        parts=np.int64(parts),
        rows=rows,
        truth=truth,
        sampled=metrics,
        p=np.concatenate(raw),
        scores=np.concatenate(logits),
    )


def per_hand(marginal, truth):
    actual = np.eye(9)[truth]
    active = truth.sum(2) > 0
    mass = ((marginal - actual) ** 2).sum(-1)
    result = dict(rank=(mass.mean(2) * active).sum(1) / active.sum(1))
    for k, name in [(2, "pair"), (4, "four")]:
        error = (marginal[:, :, :13, k:].sum(-1) - (truth[:, :, :13] >= k)) ** 2
        result[name] = (error.mean(2) * active).sum(1) / active.sum(1)
    return result


def figures(inputs: dict, scale: float):
    ids = inputs["rows"][:, 0]
    n = len(ids)
    assert np.all(ids % 4 == 1) and np.all(np.diff(ids) > 0)
    assert inputs["truth"].shape == (n, 3, 54)
    assert inputs["sampled"].shape == (n, 4)
    unseen = inputs["truth"].sum(1)
    sizes = inputs["truth"].sum(2)
    assert np.max(unseen) <= 2 and np.max(sizes) <= 27
    p = np.full((n, 54, 3), 1 / 3)
    raw = np.zeros_like(p)
    p[unseen > 0] = inputs["p"]
    raw[unseen > 0] = inputs["scores"]
    softmax = np.exp(raw - raw.max(-1, keepdims=True))
    softmax /= softmax.sum(-1, keepdims=True)
    np.testing.assert_allclose(softmax, p, atol=2e-7, rtol=1e-6)
    assert np.all(p > 0)
    truth = ranks(inputs["truth"]).astype(int)
    values = {}
    for start in range(0, n, 64):
        s = slice(start, start + 64)
        hands = sizes[s].astype(np.int64)
        counts = unseen[s].astype(np.int64)
        uniform = hypergeom(counts, hands)
        physical = exact(p[s], counts, hands)
        calibrated = exact(adjust(raw[s] * scale, counts, hands), counts, hands)
        for label, d in [("uniform", uniform), ("conditional", physical), ("calibrated", calibrated)]:
            for key, v in per_hand(d, truth[s]).items():
                values.setdefault(label + "_" + key, []).append(v)
    out = {k: np.concatenate(v) for k, v in values.items()}
    np.testing.assert_allclose(out["uniform_rank"], inputs["sampled"][:, 3], atol=1e-12, rtol=0)
    out["draws_minus_exact"] = inputs["sampled"][:, 2] - out["conditional_rank"]
    for k in ("rank", "pair", "four"):
        out["conditional_minus_uniform_" + k] = out["conditional_" + k] - out["uniform_" + k]
        out["calibrated_minus_conditional_" + k] = out["calibrated_" + k] - out["conditional_" + k]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Compressed arrays")
    p.add_argument("--pack", type=Path, nargs=2, metavar=("BELIEFS", "WORLDS"))
    p.add_argument("--verify-parts", type=int)
    p.add_argument("--scale", type=float, choices=SCALES)
    args = p.parse_args()
    assert __debug__
    parts = args.verify_parts or PARTS
    if args.pack:
        assert 0 < parts <= PARTS
        arrays = generate(*args.pack, parts)
        with args.path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(args.path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive}
    assert data["parts"] == parts
    if args.verify_parts:
        data = select(data)
        figures(data, 1.0)
        print("Smoke checks passed.")
        return
    assert args.scale is not None
    metrics = figures(data, args.scale)
    ids = data["rows"][:, 0]
    totals = paired_sums(ids, np.stack(list(metrics.values()), 1), SEED) / len(ids)
    report = dict(validation=check_small(), deals=len(ids), scale=args.scale)
    for name, a in zip(metrics, totals.T, strict=True):
        report[name] = [float(a[0]), *np.quantile(a[1:], [0.025, 0.975]).tolist()]
    print(json.dumps(report, allow_nan=False, indent=2))


def select(data):
    mask = data["rows"][:, 0] < N
    m = int((data["truth"][mask].sum(1) > 0).sum())
    return {
        k: v[:m] if k in ("p", "scores") else v if k == "parts" else v[mask] for k, v in data.items()
    }


if __name__ == "__main__":
    main()
