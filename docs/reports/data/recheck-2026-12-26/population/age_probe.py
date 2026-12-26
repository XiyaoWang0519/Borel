"""Replay 100 new tables and a longer synthetic test on both archive versions.

Run from the repository root with PYTHONPATH=.:python and a built gd.
Git supplies the two original sampler modules. No training or checkpoint I/O.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from train.history_model import HistoryPolicyConfig, fresh_player
from train.population import archive


BASE = "db24f42"
FILES = ("train/history_population.py", "train/population/archive.py")


def admission_trace(population, actor, mode: str, age: int) -> dict:
    """Exercise capacity, replacement and age checks. Only archive updates are modeled."""
    pool = population(actor, "trace", 12, archive_every=32, archive_filter=mode, archive_max_age_updates=age)
    rng = np.random.default_rng(9)
    trace = hashlib.sha256()
    for i in range(1, 321):
        pool.snapshot(i * 32, rng.dirichlet(np.ones(8)), 1)
        pool.prune({})
        tables = [pool.assignment(n, i) for n in range(10)]
        trace.update(json.dumps([pool.archive, tables, pool.rng.bit_generator.state]).encode())
    return dict(max_age=age, admissions=320, tables=3200, evictions=pool.archive_age_evictions,
                replacements=pool.archive_replacements, archive_seats_rng_sha256=trace.hexdigest())


def probe(root: Path, actor) -> dict:
    result = {"sha256": {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in FILES}}
    selector = runpy.run_path(str(root / FILES[1]))["select_archive"]
    with patch.object(archive, "select_archive", selector):
        population = runpy.run_path(str(root / FILES[0]))["HistoryPopulation"]
    for mode in ("thin", "nearest_pair"):
        pool = population(actor, "age", 12, recent=1, snapshot_probability=1,
                          archive_every=1, archive_share=1, archive_filter=mode, archive_max_age_updates=1)
        for update, fingerprint in enumerate(np.eye(6), 1):
            pool.snapshot(update, fingerprint, 1)
        seats = Counter(pool.metadata[i]["update"] for n in range(100) for i in pool.assignment(n, 0) if i)
        assert sum(seats.values()) == 300
        result[mode] = dict(members=pool.metrics()["archive"], evictions=pool.archive_age_evictions,
                            seats_by_update=dict(sorted(seats.items())),
                            seats_older_than_limit=sum(n for u, n in seats.items() if 6 - u > 1))
    result["synthetic"] = {m: admission_trace(population, actor, m, a)
                           for m, a in (("nearest_pair", 4000), ("thin", 0))}
    return result


if __name__ == "__main__":
    actor, _ = fresh_player(HistoryPolicyConfig(width=32, layers=1), 9)
    with TemporaryDirectory() as temp:
        for f in FILES:
            path = Path(temp) / f
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(subprocess.check_output(["git", "show", f"{BASE}:{f}"]))
        before = probe(Path(temp), actor)
    after = probe(Path("."), actor)
    assert before["synthetic"] == after["synthetic"]
    assert before["nearest_pair"] == after["nearest_pair"] == after["thin"]
    print(json.dumps(dict(base=BASE, archive_max_age_updates=1, before=before, after=after), indent=2))
