"""Reconstruct the accepted Borel 2 population counts from original logs.

Run with --root pointing to the checkout's .work directory. Each historical
rank inherited rank zero's checkpoint counters. Exclude the discarded suffix
of job 26769 and both precision trials. No checkpoints or GPUs are needed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


SEGMENTS = ((26377, 13), (26381, 800), (26427, 1600), (26434, 2400),
            (26687, 3200), (26769, 3720), (27296, 10241))


def assigned_seats(path: Path, start: int, end: int) -> Counter:
    """Assignment version is the number of updates completed before collection."""
    seats = Counter()
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "assignment" and start <= event["version"] < end:
                seats[event["version"] + 1] += sum(i != 0 for i in event["seats"])
    return seats


def recount(root: Path) -> dict:
    start = 0
    previous = [0] * 8
    checkpoint_seats = 0
    samples = decisions = seats = 0
    raw, corrected, segments = [], [], []
    evictions = {}
    lineage = None
    for job, end in SEGMENTS:
        folder = "snapshots" if not start else "chain"
        train = root / "borel2-formal-20261221" / folder / f"borel2-{job}" / "train"
        final, run_seats = [], 0
        source = None
        local_samples, logged_samples = Counter(), {}
        for rank in range(8):
            path = train / f"rank-{rank}" if rank else train
            manifest = json.loads((path / "manifest.json").read_bytes())
            lineage = lineage or manifest["lineage"]
            source = source or manifest["source"]["source_sha256"]
            assert manifest["source"]["source_sha256"] == source
            assert manifest["lineage"] == lineage and manifest["distributed"]["rank"] == rank
            assert manifest["distributed"]["world_size"] == 8
            assignments = assigned_seats(path / "population.jsonl", start, end)
            count, seat_count = previous[0], checkpoint_seats
            with (path / "metrics.jsonl").open() as stream:
                for update in range(start + 1, end + 1):
                    row = json.loads(next(stream))
                    assert row["update"] == update and row["step_decisions"] == 8192
                    assert row["global_decisions"] == update * 8192 * 8
                    local_samples[update] += row["update_samples"]
                    logged = row["global_update_samples"]
                    logged_samples.setdefault(update, logged)
                    assert logged_samples[update] == logged
                    pop = row["population"]
                    assert pop["archive_filter"] == "nearest_pair" and pop["archive_max_age_updates"] == 4000
                    evictions.setdefault(update, pop["archive_age_evictions"])
                    assert evictions[update] == pop["archive_age_evictions"]
                    delta = pop["snapshot_decisions"] - count
                    assert 0 <= delta <= row["step_decisions"] - row["step_learner_rows"]
                    assert pop["snapshot_seat_matches"] - seat_count == assignments[update]
                    if start and update == start + 1:
                        corrected.append(delta)
                        if rank:
                            raw.append(pop["snapshot_decisions"] - previous[rank])
                    count, seat_count = pop["snapshot_decisions"], pop["snapshot_seat_matches"]
            if not rank:
                saved_seats = seat_count
            final.append(count)
            run_seats += seat_count - checkpoint_seats
        assert local_samples == logged_samples
        run_decisions = sum(final) - 8 * previous[0]
        decisions += run_decisions
        seats += run_seats
        samples += sum(local_samples.values())
        segments.append(dict(job=job, first=start + 1, last=end, snapshot_decisions=run_decisions,
                             snapshot_seat_matches=run_seats, source_sha256=source))
        previous, checkpoint_seats, start = final, saved_seats, end
    return dict(segments=segments, ranks=8, rows=start * 8, non_writer_handoffs=len(raw),
                negative_raw=sum(x < 0 for x in raw), above_8192_raw=sum(x > 8192 for x in raw),
                non_writer_raw_range=[min(raw), max(raw)],
                all_ranks_corrected_range=[min(corrected), max(corrected)],
                snapshot_decisions=decisions, naive_last_rank_sum=sum(previous),
                snapshot_seat_matches=seats, global_update_samples_sum=samples,
                archive_filter="nearest_pair", archive_max_age_updates=4000,
                first_age_eviction=min(u for u, n in evictions.items() if n), age_evictions=evictions[start])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    print(json.dumps(recount(parser.parse_args().root), indent=2))
