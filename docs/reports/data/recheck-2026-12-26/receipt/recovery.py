"""Reproduce the Dec 23 comparison from original logs, excluding the recovery.

Usage: pass the directory .../borel2-formal-20261221 as the only argument.
The archived matrix and the six pinned logs are read-only inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def reproduce(root: Path) -> dict:
    with np.load(root / "recovery26769/compare.npz", allow_pickle=False) as archive:
        keys = archive["ks"].tolist()
        saved = archive["Borel2"]
    if saved.shape != (3839, 29) or len(keys) != 29:
        raise ValueError("unexpected pre-recovery matrix")
    values = np.full((len(saved), 8, len(keys)), np.nan)
    seen = np.zeros(values.shape[:2], dtype=bool)
    runs = [root / "snapshots/borel2-26377/train"]
    runs.extend(root / "chain" / f"borel2-{job}/train" for job in (26381, 26427, 26434, 26687, 26769))
    sources = []
    for folder in runs:
        job = folder.parent.name.split("-")[-1]
        first, last, extra = len(saved) + 1, 0, 0
        for rank in range(8):
            log = (folder if rank == 0 else folder / f"rank-{rank}") / "metrics.jsonl"
            with log.open("rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    u = row["update"]
                    first, last = min(first, u), max(last, u)
                    if u > len(saved):
                        extra += 1
                        continue
                    if u < 1 or row["global_decisions"] != u * 65536 or seen[u - 1, rank]:
                        raise ValueError(f"unexpected or duplicate update {u} in job {job}, rank {rank}")
                    values[u - 1, rank] = [row.get(k) for k in keys]
                    seen[u - 1, rank] = True
        sources.append(dict(job=job, first=first, last=last, duplicate_rank_rows=0,
                            beyond_fixed_size=extra))
    if not seen.all():
        raise ValueError("missing pre-recovery updates")
    means = np.nanmean(values, axis=1)
    return dict(original_shape=saved.shape, sources=sources,
                selected_jobs_reproduce_archive=np.array_equal(means, saved, equal_nan=True),
                max_absolute_error=float(np.nanmax(abs(means - saved))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = reproduce(parser.parse_args().root)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["selected_jobs_reproduce_archive"]:
        raise SystemExit("diagnostic matrix differs")
