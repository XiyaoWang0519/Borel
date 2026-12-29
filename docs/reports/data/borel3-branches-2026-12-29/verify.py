"""Recompute the GPU checks and screening experiment on a CPU with NumPy."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import check_audit
import check_census
import check_margins
import recheck


def review(folder):
    def series(name):
        return recheck.read(folder / (name + ".jsonl"))

    first = recheck.tests(series("rng-start"), "rng")
    assert first["status"] == 4 and "tests.helpers" in first["footer"]
    tests = {k: recheck.tests(series(k), k) for k in recheck.TESTS}
    assert all(t["status"] == 0 and t["passed"] > 0 for t in tests.values())
    benchmarks = {name: recheck.training(series(name), name) for name in recheck.CONTROLS}
    for key in ("ordinary", "planning", "control"):
        assert not benchmarks[key]["differences"]

    audits = {}
    for key, count in (("branch_many", 4), ("branch_one", 1)):
        config, timed = check_audit.timed(folder, key, count)
        assert benchmarks[key]["differences"] == {i: ["buffer_bits"] for i in timed["mismatch_updates"]}
        audits[key] = dict(
            timing=timed,
            ordinary=check_audit.check(folder, key, False, config, count),
            deterministic=check_audit.check(folder, key, True, config, count),
        )
    with gzip.open(folder / "census.json.gz") as src:
        data = json.load(src)
    with gzip.open(folder / "margins.json.gz") as src:
        margins = json.load(src)
    survey = check_census.analyze(data, series("planning"))
    screening = check_margins.check(margins, data)
    assert not survey["changes_from_original"] and not screening["changed_steps"]
    return dict(
        original_import=first,
        tests=tests,
        memory=recheck.memory(series("memory")),
        cpu=recheck.memory(series("memory-cpu"), True),
        benchmarks=benchmarks,
        audits=audits,
        survey=survey,
        screening=screening,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    assert __debug__
    with ZipFile(args.bundle) as bundle, TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for entry in bundle.infolist():
            name = entry.filename
            if Path(name).name != name or not name.endswith((".jsonl", ".json.gz")):
                continue
            with (folder / name).open("xb") as out:
                out.write(bundle.read(entry))
        print(json.dumps(review(folder), indent=2, allow_nan=False))
