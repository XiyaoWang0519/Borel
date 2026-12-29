"""Inspect switches and their sensitivity to individual deals without loading a model."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from recheck import ARCHIVE, intervals, value_table


def main() -> None:
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE
    archive, choices, extra, fresh = [
        json.loads(gzip.decompress(f.read_bytes()))
        for f in (args.archive, *(args.directory / (k + ".json.gz") for k in ("choices", "observation", "fresh")))
    ]
    a = np.asarray(choices["u16824"]["choices"]).reshape(355, 2, 32)
    b = np.asarray(extra["choices"]).reshape(355, 2, 16)
    assert np.array_equal(a[:, :, [0, 1, 30, 31]], b[:, :, [0, 7, 8, 15]])
    series = {"normal": a[:, :, 0], "both_reviews": a[:, :, 24], "full": a[:, :, 31],
              "observation": a[:, :, 1], "unseen": b[:, :, 1]}
    print("Choices across 710 questions")
    for k, x in series.items():
        changed = x != series["normal"]
        print(k, "changed", int(changed.sum()), "agree with full", int((x == series["full"]).sum()),
              "changed when full also changed", int((changed & (series["normal"] != series["full"])).sum()))
    rows = archive["pairs"]
    index = {row["i"]: j for j, row in enumerate(rows)}
    reviews = np.argwhere(series["normal"] != series["both_reviews"])
    print("Review-only switches, by original deal and side")
    for j, side in reviews:
        row = rows[j]
        print(row["i"], int(side), [row["actions"][series[k][j, side]] for k in ("normal", "both_reviews")])

    old = value_table(archive).reshape(355, 2, 5)
    new = np.full_like(old, np.nan)
    for record in fresh:
        for side, branches in enumerate(record["sides"]):
            for k in {r[1] for r in branches}:
                outcomes = [r[2] for r in branches if r[1] == k]
                assert len(outcomes) == 64
                new[index[record["i"]], side, k] = np.mean(outcomes)
    different = series["normal"] != series["full"]
    for label, values in (("original", old), ("new", new)):
        def selected(name: str) -> np.ndarray:
            return np.take_along_axis(values, series[name][:, :, None], axis=2).squeeze(2)
        levels = np.stack([selected("normal"), selected("full")], axis=-1)
        assert np.isfinite(levels[different]).all()
        impact = np.where(different, levels[:, :, 0] - levels[:, :, 1], 0).mean(axis=1)
        leave_one_out = (impact.sum() - impact) / (len(rows) - 1)
        print(label, "mean", impact.mean(), "leave-one-out range", leave_one_out.min(), leave_one_out.max())
        k = np.abs(impact).argmax()
        print("Omitting largest absolute effect", rows[k]["i"],
              intervals({"gain": np.delete(impact, k)})["gain"])
        for i in sorted({329, 220, rows[impact.argmax()]["i"], rows[impact.argmin()]["i"]}):
            j = index[i]
            print(i, "normal and switched payoff on both sides", levels[j].tolist(), "effect", impact[j])
            print("state", {k: rows[j][k] for k in ("level", "seat", "hand", "n", "old", "new", "top")})
            print("moves", {k: [rows[j]["actions"][m] for m in x[j]] for k, x in series.items()})


if __name__ == "__main__":
    main()
