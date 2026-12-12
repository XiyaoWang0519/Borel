"""Reproduce the 22k split fractions and quantify the change to row averaging.

Inputs are only the number of rows and legal moves per match fragment.
This intentionally runs independently of PyTorch and GuanZero.
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
SIZE = 8


def rearrange(ids: np.ndarray, costs: np.ndarray, target: int) -> np.ndarray:
    """Try a whole-match swap from the highest load to the lowest load."""
    new = ids.copy()
    batches = new[:len(ids) // SIZE * SIZE].reshape(-1, SIZE)
    for _ in range(len(batches)):
        load = costs[batches].sum(axis=1)
        high, low = load.argmax(), load.argmin()
        if load[high] <= target or load[low] >= target:
            break
        pair = None
        best = load[high] - load[low]
        for i, a in enumerate(batches[high]):
            for j, b in enumerate(batches[low]):
                transfer = costs[a] - costs[b]
                smaller = load[low] + transfer
                gap = abs(load[high] - transfer - smaller)
                if smaller <= target and gap < best:
                    pair = (i, j)
                    best = gap
        if pair is None:
            break
        i, j = pair
        batches[high, i], batches[low, j] = batches[low, j], batches[high, i]
    return new


def trial(step, target: int, rng: np.random.Generator) -> np.ndarray:
    """Compare the same epoch with and without balancing, holding its data fixed."""
    where, examples = [], []
    for samples in step:
        counts, costs = np.asarray(samples).T
        original = rng.permutation(len(counts))
        changed = rearrange(original, costs, target)
        assert sorted(changed) == list(range(len(counts)))
        end = len(counts) // SIZE * SIZE
        assert np.array_equal(changed[end:], original[end:])
        where.append(np.argsort([original, changed], axis=1) // SIZE)
        examples.append(counts)
    before, after = np.concatenate(where, axis=1)
    n = np.concatenate(examples)
    assert before.max() == after.max()
    length = int(before.max()) + 1
    splits = np.zeros((2, length), bool)
    influence = []
    for k, positions in enumerate((before, after)):
        # A single complete match above the target would be kept intact.
        for local, samples in zip(np.split(positions, np.cumsum(list(map(len, step)))[:-1]), step):
            weights = np.asarray(samples)[:, 1]
            limit = len(local) // SIZE + int(len(local) % SIZE > 0)
            load = np.bincount(local, weights, minlength=limit)
            splits[k, :len(load)] |= (load > target) & (np.bincount(local) > 1)
        # Weight per row in a global row mean. Each optimizer step receives
        # equal total weight here. This cannot model the Adam update or GAE.
        size = np.bincount(positions, n)
        w = n / size[positions]
        np.testing.assert_allclose(w.sum(), length)
        influence.append(w)
    distance = np.abs(influence[1] - influence[0]).sum() / 2
    return np.array([length, *splits.sum(axis=1), n.sum(), n[after != before].sum(), distance])


def run(step_list, meta, cap=22000):
    rng = np.random.default_rng(meta["seed"])
    reps = []
    for _ in range(meta["repetitions"]):
        aggregate = sum(trial(step, cap, rng) for step in step_list for _ in range(meta["epochs"]))
        length, old, new, total, moved, diff = aggregate
        assert length == meta["trials"]["eight"]["optimizer_steps"]
        assert total == meta["samples"] * meta["epochs"]
        reps.append([old / length, new / length, moved / total, diff / length])
    table = np.array(reps)
    point = table.mean(axis=0)
    original = meta["trials"][str(cap)]
    new = meta["trials"][f"{cap}-swap"]
    np.testing.assert_allclose(point[:3], [original["global_split"], new["global_split"],
                                          new["moved_samples"]], atol=5.1e-8, rtol=0.)
    return {key: [round(float(x), 8) for x in [point[j], *np.percentile(table[:, j], [5, 95])]]
            for j, key in enumerate(("original_split", "balanced_split", "moved_rows", "row_weight_tv"))}


def main() -> None:
    counts = json.loads((ROOT / "match-counts.json").read_text())
    studies = json.loads((ROOT / "occupancy.json").read_text())
    path = ROOT / "weighting.json"
    result = {name: run(steps, studies[name]) for name, steps in counts.items()}
    if path.exists():
        expected = json.loads(path.read_text())
        for key, values in result.items():
            for field, vector in values.items():
                np.testing.assert_allclose(vector, expected[key][field], atol=1e-8)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
