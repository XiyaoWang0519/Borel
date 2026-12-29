"""Recompute exact ordinary pair reply probabilities from paired public forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from pair_chance import check_small, holds_pair, probability
from probability import adjust

PARTS, N, SEED = 64, 256, 2026122923
GROUPS = ("low", "high", "swap")
ACTORS = ("u16824", "u10912", "theorem")
ARMS = [f"{name}_{case}" for name in ACTORS for case in ("A", "B")] + ["u16824_Z"]


def read(path, name):
    if path.is_file():
        with zipfile.ZipFile(path) as archive:
            return archive.read(name)
    return (path / name).read_bytes()


def one(root, source, part):
    blob = read(source, f"questions/part-{part:02}.json.gz")
    questions = json.loads(gzip.decompress(blob))
    with np.load(io.BytesIO(read(root, f"pair-{part:02}.npz")), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    info = json.loads(str(data["metadata"]))
    assert info["part"] == part and info["questions"] == hashlib.sha256(blob).hexdigest()
    assert info["batch"] == 32 and info["threads"] == 1
    assert set(info["versions"]) == set(ACTORS) and set(info["checks"]) == set(ARMS)
    assert all(0 <= x < 5e-4 for x in info["checks"].values())
    n = len(questions)
    rows = data["rows"]
    assert rows.shape == (n, 6) and data["inputs"].shape == (n, 64)
    assert np.any(data["inputs"][:, :32] != data["inputs"][:, 32:], axis=1).all()
    ids, group, prefix, seat, level, top = rows.T
    assert (ids // N == part).all() and ((0 <= seat) & (seat < 4)).all()
    for row, q in zip(rows, questions, strict=True):
        assert row[[0, 1, 2, 3, 5]].tolist() == [
            q["i"],
            GROUPS.index(q["group"]),
            len(q["a"]),
            q["seat"],
            q["key"],
        ]
        assert (q["key"] <= 7) == (q["group"] != "high")
    truth = data["truth"]
    assert truth.dtype == np.uint8 and truth.shape == (n, 3, 54)
    sizes = truth.sum(-1).astype(int)
    unseen = truth.sum(1).astype(int)
    assert np.min(sizes) >= 1 and np.max(sizes) <= 27 and np.max(unseen) <= 2
    labels = np.array(
        [[holds_pair(h, int(l), int(k)) for h in t] for t, l, k in zip(truth, level, top, strict=True)]
    )
    assert np.array_equal(data["labels"], labels)
    values = {"actual": labels.astype(float)}
    for arm in ARMS + ["uniform"]:
        raw = np.zeros((n, 54, 3))
        if arm != "uniform":
            pred = data[arm]
            assert pred.dtype == np.float32 and pred.shape == ((unseen > 0).sum(), 3)
            assert np.isfinite(pred).all()
            raw[unseen > 0] = pred
        p = adjust(raw, unseen, sizes)
        values[arm] = probability(p, unseen, sizes, level, top)
    return rows, values, info


def intervals(values, seed):
    ids = values["actual"]
    n = len(ids)
    result = {}
    for name, seats in (("opponents", [0, 2]), ("partner", [1])):
        truth = ids[:, seats]
        scores = {"prevalence": truth.mean(1)}
        for key, prob in values.items():
            if key == "actual":
                continue
            pred = prob[:, seats]
            scores[key + "_prob"] = pred.mean(1)
            scores[key + "_error"] = ((pred - truth) ** 2).mean(1)
        for lhs, rhs in (
            ("u16824_A", "u16824_B"),
            ("u16824_A", "uniform"),
            ("u16824_A", "u16824_Z"),
            ("u16824_A", "theorem_A"),
            ("u16824_A", "u10912_A"),
            ("theorem_A", "theorem_B"),
            ("u10912_A", "u10912_B"),
        ):
            for metric in ("_error", "_prob"):
                scores[lhs + "_minus_" + rhs + metric] = scores[lhs + metric] - scores[rhs + metric]
        a = np.column_stack(list(scores.values()))
        rng = np.random.default_rng(seed)
        totals = np.empty((10000, len(scores)))
        for batch in np.split(totals, 100):
            sample = rng.integers(n, size=(len(batch), n)) + n * np.arange(len(batch))[:, None]
            freq = np.bincount(sample.ravel(), minlength=len(batch) * n).reshape(len(batch), n)
            batch[:] = freq @ a / n
        result[name] = {
            k: [float(m), float(l), float(h)]
            for k, m, l, h in zip(
                scores, a.mean(0), *np.quantile(totals, [0.025, 0.975], axis=0), strict=True
            )
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("questions", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--verify-parts", type=int)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    assert __debug__
    header = dict(enumeration=check_small())
    rows = []
    outputs = {}
    versions = None
    max_error = 0
    parts = args.verify_parts or PARTS
    assert 0 < parts <= PARTS
    for part in range(parts):
        index, values, info = one(args.predictions, args.questions, part)
        rows.append(index)
        for k, v in values.items():
            outputs.setdefault(k, []).append(v)
        reference = {key: info[key] for key in ("source", "engine", "torch", "numpy", "versions")}
        if versions is None:
            versions = reference
        assert versions == reference
        max_error = max(max_error, *info["checks"].values())
    allrows = np.concatenate(rows)
    assert len(set(map(tuple, allrows[:, :2]))) == len(allrows)
    header.update(
        counts=Counter(GROUPS[k] for k in allrows[:, 1]), versions=versions, scalar_error=max_error
    )
    if not args.verify_parts:
        for index, group in enumerate(GROUPS):
            keep = allrows[:, 1] == index
            assert keep.any()
            header[group] = intervals(
                {k: np.concatenate(v)[keep] for k, v in outputs.items()}, SEED + index
            )
        if args.pack:
            with zipfile.ZipFile(args.pack, "x") as archive:
                for i in range(PARTS):
                    name = f"pair-{i:02}.npz"
                    archive.writestr(zipfile.ZipInfo(name), read(args.predictions, name))
    print(json.dumps(header, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
