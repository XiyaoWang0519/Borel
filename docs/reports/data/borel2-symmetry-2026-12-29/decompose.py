"""Separate a label-independent change in normalization from changes in relative log scores."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from check_belief import PARTS, paired_sums
from check_orbit import ARMS, GROUPS, SEED, sha
from probability import joint, shuffle, softmax

METRICS = ("gain", "normalization", "mean_individual_delta", "uniform_gain", "relative_to_uniform")
COLUMNS = ("truth", "truth_minus_uniform", "truth_minus_shuffle")


def scores(logits, labels, random):
    """Individual log scores on fixed sizes. Uniform expected counts are exact."""
    sizes = labels.sum(1, dtype=np.int64)
    unseen = labels.sum(2, dtype=np.int64)
    expected = unseen[:, :, None] * (sizes / sizes.sum(1)[:, None])[:, None, :]
    w = logits.astype(np.float64)
    v = np.column_stack([joint(softmax(l), unseen, sizes, labels) for l in w.transpose(1, 0, 2, 3)])
    return np.stack(
        (
            v,
            np.einsum("nvfs,nfs->nv", w, labels - expected),
            np.einsum("nvfs,nfs->nv", w, labels.astype(float) - random),
        ),
        axis=2,
    )


def extract(reference, part, record, raw):
    assert sha(raw) == record["raw_sha256"]
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        p = z["belief"]
        assert tuple(p.shape) == (len(record["rows"]), 24, 54, 3)
        assert np.isfinite(p).all() and p.dtype == np.float32
    payload = reference.read(f"scores-{part:02}.npz")
    manifest = json.loads(reference.read("manifest.json"))["records"][part]
    assert sha(payload) == manifest["scores"]
    with np.load(BytesIO(payload), allow_pickle=False) as z:
        mask = z["rows"][:, 0] % 4 == 1
        idx = z["rows"][mask, 0]
        assert idx.tolist() == [r["i"] for r in record["rows"]]
        labels = z["labels"][mask]
    rnd = shuffle(labels.sum(2, dtype=np.int64), labels.sum(1, dtype=np.int64), idx)
    return scores(p, labels, rnd)


def calculate(table, values):
    """The same probability normalizer is shared by all assignments of one deal."""
    assert values.shape == (len(table), 24, 3) and np.isfinite(values).all()
    np.testing.assert_allclose(values[:, 0, 0], table[:, 0, 0], atol=1e-9, rtol=1e-10)
    base = values[:, 0]
    pieces = []
    for j, group in enumerate(GROUPS[1:], 1):
        avg = values[:, group].mean(1)
        truth = table[:, j, 0]
        gap = truth - avg[:, 0]
        assert gap.min() > -1e-9
        # Difference of normalized log probabilities for any two labels is linear in logits.
        prior = table[:, j, 1] - (avg[:, 0] - avg[:, 2])
        np.testing.assert_allclose(prior, gap, atol=1e-9, rtol=1e-10)
        expected = truth - avg[:, 1]
        relative = avg[:, 1] - base[:, 1]
        gain = truth - base[:, 0]
        independent = avg[:, 0] - base[:, 0]
        uniform = expected - (base[:, 0] - base[:, 1])
        np.testing.assert_allclose(gain, gap + independent, atol=1e-9)
        np.testing.assert_allclose(gain, uniform + relative, atol=1e-9)
        pieces.append(np.column_stack((gain, gap, independent, uniform, relative)))
    return np.column_stack([*pieces, pieces[2] - pieces[0]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path, help="directory with 64 original score blocks")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    assert __debug__
    if not a.pack:
        with np.load(a.archive, allow_pickle=False) as store:
            assert tuple(store["columns"]) == COLUMNS
            content = store["scores"]
            ids = store["ids"].tolist()
            hashes = store["sources"].tolist()
    numbers, raw_parts, rows, report = [], [], [], []
    with ZipFile(a.views) as views, ZipFile(a.reference) as ref:
        for part in range(PARTS):
            record = json.loads(views.read(f"rows-{part:02}.json"))["details"]
            assert record["part"] == part and record["groups"] == GROUPS
            keys = [r["i"] for r in record["rows"]]
            values = np.array([r["gains"] for r in record["rows"]])
            assert values.shape == (len(keys), 4, 2) and np.isfinite(values).all()
            if a.pack:
                scores_part = extract(ref, part, record, (a.pack / f"part-{part:02}.npz").read_bytes())
            else:
                scores_part = content[len(numbers) : len(numbers) + len(keys)]
            if part == 0:
                test = extract(ref, part, record, views.read("first.npz"))
                np.testing.assert_allclose(scores_part, test, rtol=1e-11, atol=1e-10)
            report.append(calculate(values, scores_part))
            rows.append(scores_part)
            numbers.extend(keys)
            raw_parts.append(record["raw_sha256"])
    assert len(numbers) == len(set(numbers)) == 4042
    if a.pack:
        with a.archive.open("xb") as out:
            np.savez_compressed(
                out, scores=np.vstack(rows), ids=numbers, sources=raw_parts, columns=COLUMNS
            )
    else:
        assert numbers == ids and raw_parts == hashes and len(numbers) == len(content)
    if a.check_only:
        print("verified", len(numbers))
        return
    draws = paired_sums(np.asarray(numbers), np.vstack(report), SEED) / len(numbers)
    results = np.column_stack([draws[0], np.quantile(draws[1:], [0.025, 0.975], axis=0).T])
    runs = results.reshape(4, len(METRICS), 3)
    d = {
        k: dict(zip(METRICS, v.tolist(), strict=True))
        for k, v in zip((*ARMS[1:], "combined_minus_suits"), runs, strict=True)
    }
    print(json.dumps(d, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
