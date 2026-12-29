"""Store one side per pair and check that both sides' exact FP32 scores reconstruct."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from observation import OVERLAP
from recheck import ARCHIVE, TAGS


def main() -> None:
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path, help="combined choices, observation and scores")
    parser.add_argument("--pack", type=Path, help="source directory of raw npz files")
    args = parser.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE
    archive, choices, obs = [json.loads(gzip.decompress(path.read_bytes())) for path in (
        args.archive, args.directory/"choices.json.gz", args.directory/"observation.json.gz")]
    assert set(choices) == set(TAGS)
    choices["observation"] = obs
    offsets = np.cumsum([len(row["actions"]) for row in archive["pairs"]])
    path = args.directory/"scores.npz"
    if args.pack:
        data = {}
        for tag in choices:
            name = "observation.json" if tag == "observation" else tag
            with np.load(args.pack / (name + ".npz"), allow_pickle=False) as src:
                rows = np.split(src["logits"], np.repeat(np.diff(np.r_[0, offsets]), 2).cumsum()[:-1], 1)
            data[tag] = np.concatenate(rows[::2], axis=1)
        with path.open("xb") as out:
            np.savez_compressed(out, **data)
    with np.load(path, allow_pickle=False) as src:
        assert set(src) == set(choices)
        for tag, run in choices.items():
            left = src[tag]
            assert left.dtype == np.dtype("<f4") and np.isfinite(left).all()
            assert left.shape == (16 if tag == "observation" else 32, offsets[-1])
            rows = [side for row in np.split(left, offsets[:-1], axis=1) for side in (row, row[::-1])]
            logits = np.concatenate(rows, axis=1)
            meta = run.get("metadata", run)
            assert hashlib.sha256(logits.tobytes()).hexdigest() == meta["logit_sha256"]
            assert np.array_equal([row.argmax(axis=1) for row in rows], run["choices"])
            print(tag, logits.size, "scores, complete SHA-256 and all choices verified")
        for mask, other in OVERLAP.items():
            np.testing.assert_array_equal(src["observation"][mask], src["u16824"][other])


if __name__ == "__main__":
    main()
