"""Reconstruct the five public-clue contrasts using only NumPy and two archives."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARCHIVE = "ac82aa22c28cf7941de09420400c7096572657abd2be76fb4235168ca414983f"
SITES = {1: "observation", 2: "decoder", 4: "initial", 8: "after_one", 16: "after_three"}
LABELS = {**SITES, 24: "reviews", 31: "all"}
TAGS = ("u16824", "u10912", "u16120", "u3844", "avg2")
SEED = 2026122904
SAMPLES = 10000


def value_table(archive: dict) -> np.ndarray:
    """One value per legal choice, in the original question, over eight redeals."""
    rows = archive["pairs"]
    offsets = {r["i"]: j for j, r in enumerate(rows)}
    assert len(rows) == len(offsets) == 355
    gains = np.full((len(rows), 2, 5, 8), np.nan)
    for i, side, world, action, gain, _, order, picks in archive["records"]:
        j = offsets[i]
        assert side in (0, 1) and 0 <= action < len(rows[j]["actions"]) and picks[0] == action
        assert 0 <= world < 8 and np.isnan(gains[j, side, action, world])
        assert sorted(order) == [0, 1, 2, 3]
        steps = 4 - order.index((order[0] + 2) % 4)
        assert gain == steps * (1 if (order[0] - rows[j]["seat"]) % 2 == 0 else -1)
        gains[j, side, action, world] = gain
    assert len(archive["records"]) == 16176
    for row, scores in zip(rows, gains, strict=True):
        assert np.isfinite(scores[:, :len(row["actions"])]).all()
    return gains.mean(axis=3).reshape(-1, 5)


def columns(tag: str, run: dict, archive: dict, scores: np.ndarray) -> tuple[dict, np.ndarray]:
    meta = run["metadata"]
    assert meta["archive_sha256"] == ARCHIVE
    assert not meta["old_mismatches"] and not meta["rebatched_choice_differences"]
    choices = np.asarray(run["choices"])
    assert choices.shape == (710, 32) and np.issubdtype(choices.dtype, np.integer)
    assert (choices >= 0).all()
    assert np.array_equal(choices[::2], choices[1::2, ::-1])
    old = "B" + tag[1:]
    if old in archive["choices"]:
        assert archive["report"]["metadata"][old]["policy"] == meta["policy"]
        assert np.array_equal(np.asarray(archive["choices"][old])[:, :, -1].ravel(), choices[:, 0])
    values = np.take_along_axis(scores, choices, axis=1)
    assert np.isfinite(values).all()
    pair_values = values.reshape(-1, 2, 32).mean(1)
    direct = pair_values[:, [0]] - pair_values
    increments = {}
    for bit, name in SITES.items():
        increments[name] = sum((pair_values[:, s] - pair_values[:, s | bit])
                               / (5 * math.comb(4, s.bit_count())) for s in range(32) if not s & bit)
    assert np.allclose(sum(increments.values()), direct[:, 31], atol=1.e-13, rtol=0)
    outputs = {"normal": pair_values[:, 0], "opposite": pair_values[:, 31]}
    for mask, name in LABELS.items():
        outputs["gain_" + name] = direct[:, mask]
        outputs["switch_" + name] = (choices[:, mask] != choices[:, 0]).reshape(-1, 2).mean(1)
    outputs.update({"shapley_" + name: column for name, column in increments.items()})
    return outputs, choices


def intervals(columns: dict) -> dict:
    values = np.stack(list(columns.values()), axis=1)
    n = len(values)
    rng = np.random.default_rng(SEED)
    draws = np.empty((SAMPLES, values.shape[1]))
    # Whole pairs, with shared bootstrap indices for all columns.
    for k in range(0, SAMPLES, 100):
        ix = rng.integers(0, n, size=(100, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in ix])
        draws[k:k+100] = counts @ values / n
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    return {key: {"mean": float(x.mean()), "lo": float(low), "hi": float(high),
                  "positive_pairs": int((x > 1.e-12).sum()),
                  "negative_pairs": int((x < -1.e-12).sum())}
            for key, x, (low, high) in zip(columns, values.T, bounds.T, strict=True)}


def summarize(data: dict, archive: dict) -> dict:
    scores = value_table(archive)
    result = {}
    choices = {}
    all_columns = {}
    for tag, run in data.items():
        all_columns[tag], choices[tag] = columns(tag, run, archive, scores)
        result[tag] = intervals(all_columns[tag])
        result[tag]["counts_changed_out_of_710"] = {
            name: int(np.sum(choices[tag][:, 0] != choices[tag][:, mask]))
            for mask, name in LABELS.items()}
    if "u16824" in data:
        for tag in data:
            if tag == "u16824":
                continue
            paired = {k: all_columns["u16824"][k] - all_columns[tag][k]
                      for k in ("normal", "gain_all", "gain_reviews")}
            paired["different"] = (choices["u16824"][:, 0] != choices[tag][:, 0]).reshape(-1, 2).mean(1)
            result["u16824_minus_" + tag] = intervals(paired)
    return result


def main() -> None:
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help="borel2-planning-2026-12-25.json.gz")
    parser.add_argument("results", type=Path, help="directory of probe outputs, or combined .json.gz")
    parser.add_argument("--combine", type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE
    with gzip.open(args.archive) as src:
        archive = json.load(src)
    if args.results.is_dir():
        data = {}
        for tag in TAGS:
            path = args.results / (tag + ".json.gz")
            if not path.is_file():
                continue
            with gzip.open(path) as src:
                data[tag] = json.load(src)
            with np.load(args.results / (tag + ".npz")) as src:
                logits, counts = src["logits"], src["counts"]
            assert np.array_equal(counts, np.repeat([len(r["actions"]) for r in archive["pairs"]], 2))
            assert hashlib.sha256(logits.tobytes()).hexdigest() == data[tag]["metadata"]["logit_sha256"]
            winners = [x.argmax(axis=1) for x in np.split(logits, counts.cumsum()[:-1], axis=1)]
            assert np.array_equal(winners, data[tag]["choices"])
    else:
        with gzip.open(args.results) as src:
            data = json.load(src)
        assert set(data) == set(TAGS)
    assert data
    result = summarize(data, archive)
    if args.combine:
        assert set(data) == set(TAGS)
        args.combine.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
