"""Extract the eight reviewed continuations. Run with this repository on PYTHONPATH."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.velocity.borel2_audit import audit


PIN = "342468efda9d44aaad93fafb70dae712547cac031e143542a236e19c2f016c88"
JOBS = (26381, 26427, 26434, 26687, 26769, 27296, 27457, 27769)
FIELDS = ("step_matches", "step_learner_rows", "update_samples", "carried_rows",
          "archive_age_evictions", "archive_replacements", "archive_rejects")
CONFIG = dict(tribute_policy="heuristic", snapshot_updates=2, snapshot_probability=0.5,
              snapshot_greedy=True, population_recent=4, population_archive_share=0.5,
              population_archive_every=32, population_archive_size=16,
              population_archive_filter="nearest_pair", population_archive_max_age_updates=4000)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def events(folder: Path, start: int, end: int):
    tables = defaultdict(list)
    labels = {}
    seen = set()
    with (folder / "population.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "assignment" and row["version"] < end:
                version = row["version"]
                key = row["env"], row["match"]
                assert start <= version and key not in seen
                seen.add(key)
                seats = row["seats"]
                assert len(seats) == 4 and 0 in seats and all(type(x) is int and 0 <= x <= 8412 for x in seats)
                tables[version + 1].append(seats)
            if row["event"] == "snapshot" and row["update"] <= end:
                identity = row["identity"]
                assert identity not in labels and row["update"] == 2 * identity
                labels[identity] = row["sha256"]
    assert set(labels) == set(range(start // 2 + 1, end // 2 + 1))
    return tables, labels


def counters(pop: dict) -> list[int]:
    return [pop["decisions"]["0"], pop["seat_matches"]["0"],
            pop["snapshot_decisions"], pop["snapshot_seat_matches"]]


def collect(root: Path, archive: Path) -> None:
    if not __debug__:
        raise RuntimeError("assertions required")
    receipt = audit(root, sync_reviews=[PIN])
    segments = {job: receipt["participation"][job] for job in JOBS}
    assert segments[27769]["reviewed_through"] == 16824
    first = root / "snapshots/borel2-26377/train"
    with (first / "metrics.jsonl").open("rb") as stream:
        prior = json.loads(list(stream)[-1])
    assert prior["update"] == 13 and prior["population"]["eligible_snapshots"] == [3, 4, 5, 6]
    with (first / "population.jsonl").open("rb") as stream:
        assert [(r["identity"], r["update"]) for r in map(json.loads, stream) if r["event"] == "snapshot"] == [
            (i, 2 * i) for i in range(1, 7)]
    hashes = {str(f.relative_to(root)): digest(f) for f in (first / "metrics.jsonl", first / "population.jsonl")}
    sources = {}
    size = 16824 - 13
    rows = np.zeros((8, size, len(FIELDS)), dtype=np.int32)
    pools = np.zeros((8, size, 20), dtype=np.uint16)
    seconds = np.zeros(size, dtype=np.float64)
    initial = counters(prior["population"])
    population = np.zeros((8, size, 4), dtype=np.int32)
    global_counts = np.zeros((16824 - 12506, 4), dtype=np.int32)
    seats = []
    for job, segment in segments.items():
        start, end = segment["start"], segment["reviewed_through"]
        print(job, start, end, flush=True)
        assert prior["update"] == start
        train = root / f"chain/borel2-{job}/train"
        for rank in range(8):
            folder = train if not rank else train / f"rank-{rank}"
            for name in ("manifest.json", "metrics.jsonl", "population.jsonl"):
                path = folder / name
                hashes[str(path.relative_to(root))] = digest(path)
            manifest = json.loads((folder / "manifest.json").read_bytes())
            assert CONFIG.items() <= manifest["config"].items()
            sources[job] = manifest["source"]["source_sha256"]
            tables, labels = events(folder, start, end)
            if not rank:
                writer_labels = labels
            assert labels == writer_labels
            before = prior["population"]
            inherited = not rank or job != 27769
            old_seats = before["snapshot_seat_matches"] if inherited else 0
            with (folder / "metrics.jsonl").open("rb") as stream:
                for update in range(start + 1, end + 1):
                    row = json.loads(next(stream))
                    assert row["update"] == update
                    idx = update - 14
                    pop = row["population"]
                    rows[rank, idx] = [row[k] if k in row else pop[k] for k in FIELDS]
                    population[rank, idx] = counters(pop)
                    if not rank and job == 27769:
                        global_counts[update - 12507] = [
                            row["global_step_snapshot_decisions"], row["global_step_snapshot_seat_matches"],
                            row["global_snapshot_decisions"], row["global_snapshot_seat_matches"]]
                    if not rank:
                        seconds[idx] = row["global_update_seconds"]
                    assert seconds[idx] == row["global_update_seconds"]
                    recent = before["eligible_snapshots"]
                    archived = before["archive"]
                    assert len(recent) == 4 and len(archived) <= 16 and all(u % 32 == 0 for u in archived)
                    pools[rank, idx, :4] = recent
                    pools[rank, idx, 4:4 + len(archived)] = [u // 2 for u in archived]
                    hand = tables.pop(update, [])
                    assert len(hand) == row["step_matches"] + 128 * (update == start + 1)
                    actual = sum(4 - ids.count(0) for ids in hand)
                    assert pop["snapshot_seat_matches"] - old_seats == actual
                    old_seats = pop["snapshot_seat_matches"]
                    seats.extend(hand)
                    before = pop
            assert not tables
            if not rank:
                next_prior = row
        prior = next_prior
    raw = np.array(seats, dtype=np.uint16)
    assert len(raw) == sum(x["assigned_tables"] for x in segments.values())
    metadata = dict(segments=segments, fields=FIELDS, sources=sources, config=CONFIG,
                    sha256=hashes, engine=receipt["identity"]["engine"], initial=initial)
    np.savez_compressed(archive, metadata=json.dumps(metadata), rows=rows, seats=raw, pools=pools,
                        seconds=seconds, population=population, global_counts=global_counts)
    print(len(raw), digest(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    collect(args.root, args.archive)
