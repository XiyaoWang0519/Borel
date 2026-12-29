"""A finer single-view scale control. Fit only on the original calibration split."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from check_belief import N, PARTS, load, paired_sums, verify
from check_orbit import sha
from probability import joint, softmax

GRID = np.arange(32, 49) / 40
BASE = 8
SEED = 2026122977


def sweep(prior, data):
    cols = [joint(softmax(prior * s), data["unseen"], data["sizes"], data["labels"]) for s in GRID]
    return np.column_stack(cols)


def compute(path, raw, part):
    data, info = load(path, part)
    prior = verify(data, info, part, N)["u16824"]
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        actor = f["belief"][:, 0].astype(float)
    subset = data["rows"][:, 0] % 4 == 1
    error = np.abs(prior[subset] - actor)[data["unseen"][subset] > 0].max()
    assert error < 5e-4
    original = sweep(prior, data)
    scores = sweep(actor, {k: data[k][subset] for k in ("unseen", "sizes", "labels")})
    return original, scores


def collect(a):
    if not a.pack:
        with np.load(a.archive, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["grid"], GRID)
            ids = saved["ids"].tolist()
            all_scores, paired = saved["original"], saved["paired"]
            receipts = saved["sources"].tolist()
    rows, raw_scores, matched, gains, checks = [], [], [], [], []
    ni = nj = 0
    with ZipFile(a.views) as z, ZipFile(a.reference) as b:
        versions = json.loads(b.read("manifest.json"))["records"]
        assert len(versions) == PARTS
        for part, version in enumerate(versions):
            blob = b.read(f"scores-{part:02}.npz")
            assert sha(blob) == version["scores"]
            with np.load(BytesIO(blob), allow_pickle=False) as scores:
                numbers = scores["rows"][:, 0]
                base = scores["belief_u16824_joint"]
                fit = scores["calibration"][4]
            meta = json.loads(z.read(f"rows-{part:02}.json"))["details"]
            aligned = meta["rows"]
            assert [r["i"] for r in aligned] == numbers[numbers % 4 == 1].tolist()
            checks.append([version["raw"][f"part-{part:02}.npz"], meta["raw_sha256"]])
            if a.pack:
                source, views = a.pack
                raw = (views / f"part-{part:02}.npz").read_bytes()
                assert sha(raw) == checks[-1][1]
                assert sha((source / f"part-{part:02}.npz").read_bytes()) == checks[-1][0]
                x, y = compute(source, raw, part)
            else:
                x = all_scores[ni : ni + len(numbers)]
                y = paired[nj : nj + len(aligned)]
            if part == 0:
                for actual, ref in zip(
                    (x, y), compute(a.reference, z.read("first.npz"), part), strict=True
                ):
                    np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=1e-10)
            truth = np.array([r["gains"] for r in aligned])[:, :, 0]
            assert x.shape == (len(numbers), len(GRID)) and y.shape == (len(aligned), len(GRID))
            np.testing.assert_allclose(x[numbers % 4 != 0, BASE], base, rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(x[numbers % 4 == 0, BASE], fit, rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(y[:, BASE], truth[:, 0], rtol=1e-10, atol=1e-9)
            for table in (x, y):
                assert np.isfinite(table).all() and np.diff(table, n=2, axis=1).max() < 1e-8
            gains.append(truth[:, -1] - truth[:, 0])
            raw_scores.append(x)
            matched.append(y)
            rows.extend(numbers.tolist())
            ni += len(numbers)
            nj += len(aligned)
            if a.pack:
                print(part, len(numbers), len(aligned), file=sys.stderr, flush=True)
    assert len(set(rows)) == ni == 16170 and nj == 4042
    if a.pack:
        with a.archive.open("xb") as dst:
            np.savez_compressed(
                dst,
                ids=rows,
                grid=GRID,
                sources=checks,
                original=np.vstack(raw_scores),
                paired=np.vstack(matched),
            )
    else:
        assert len(all_scores) == ni and len(paired) == nj and receipts == checks and ids == rows
    return np.array(rows), np.vstack(raw_scores), np.vstack(matched), np.concatenate(gains)


def select(grid):
    # Favor 1, then the lower scale at equal distance.
    order = np.array(sorted(range(len(GRID)), key=lambda k: (abs(k - BASE), k)))
    return order[grid[:, order].argmax(1)]


def summarize(ids, original, paired, gains):
    rng = np.random.default_rng(SEED)

    def resample(idx, table):
        return paired_sums(idx, table, int(rng.integers(2**63))) / len(idx)

    fit = ids % 4 == 0
    chosen = ids % 4 == 1
    other = ids % 4 >= 2
    assert (int(fit.sum()), int(chosen.sum()), int(other.sum())) == (4048, 4042, 8080)
    calibration = resample(ids[fit], original[fit])
    winner = select(calibration)
    gain = original - original[:, BASE, None]
    change = paired - paired[:, BASE, None]
    same = resample(ids[chosen], np.column_stack((change, gain[chosen], gains)))
    n = len(GRID)
    data = same[:, :n]
    held = same[:, n : 2 * n]
    rest = resample(ids[other], gain[other])
    all_test = (held * chosen.sum() + rest * other.sum()) / (~fit).sum()

    def report(matrix):
        q = matrix[np.arange(len(winner)), winner]
        fixed = matrix[:, winner[0]]
        return dict(
            delta=float(q[0]),
            refit=np.quantile(q[1:], [0.025, 0.975]).tolist(),
            fixed=np.quantile(fixed[1:], [0.025, 0.975]).tolist(),
        )

    return dict(
        seed=SEED,
        grid=GRID.tolist(),
        selection=Counter(GRID[winner[1:]].tolist()),
        winner=GRID[winner[0]],
        calibration=calibration[0].tolist(),
        combined_minus_scale=report(same[:, [-1]] - data),
        scale_vs_original=report(data),
        remaining=report(rest),
        validation=report(all_test),
        max_score_difference=float(np.abs(paired - original[chosen]).max()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path, nargs=2, metavar=("RAW_BELIEFS", "RAW_VIEWS"))
    args = p.parse_args()
    assert __debug__ and GRID[BASE] == 1
    print(json.dumps(summarize(*collect(args)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
