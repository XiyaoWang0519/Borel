"""Archive age cutoffs and snapshot participation across rank and checkpoint boundaries."""
import json

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers import tiny_actor
from tests.support.models import small_config
from train.ckpt import save_checkpoint
from train.history_ddp import HistoryDDPTrainer, rank_output
from train.history_population import HistoryPopulation
from train.history_ppo import HistoryTrainer


def test_thin_age_expires_before_capacity_without_changing_pinned_or_recent_seats():
    pool = HistoryPopulation(tiny_actor(), "age", 12, recent=1, snapshot_probability=1,
                             archive_every=2, archive_size=3, archive_share=1, archive_max_age_updates=4)
    first = pool.snapshot(2)
    pinned = pool.assignment(0, 0)
    assert pinned.count(first) == 3
    for update in (4, 6, 7):
        pool.snapshot(update)
    assert pool.metrics()["archive"] == [2, 4, 6]  # no admission at update 7
    pool.snapshot(8)
    pool.prune({(0, 0): pinned})
    assert pool.metrics()["archive"] == [4, 6, 8]  # boundary included, no capacity thinning
    assert pool.archive_age_evictions == 1
    assert first in pool.models and first not in pool.archive
    assert all(first not in pool.assignment(n, 0) for n in range(1, 101))
    pool.prune({})
    assert first not in pool.models

    # The age cap belongs to the archive only.
    recent = HistoryPopulation(tiny_actor(), "recent", 12, recent=3, archive_every=1,
                               snapshot_probability=1, archive_share=0, archive_max_age_updates=1)
    for update in (1, 2, 3):
        recent.snapshot(update)
    recent.prune({})
    assert recent.archive == [2, 3] and 1 in recent.models
    assert any(1 in recent.assignment(n, 0) for n in range(20))


def test_old_thin_archive_repaired_once_without_drawing_or_expiring_between_admissions():
    actor = tiny_actor()
    opts = dict(archive_every=2, archive_share=1, snapshot_probability=1)
    old = HistoryPopulation(actor, "age", 12, **opts)
    fixed = HistoryPopulation(actor, "age", 12, archive_max_age_updates=2, **opts)
    for update in (2, 4, 6, 7):
        old.snapshot(update)
        fixed.snapshot(update)
    legacy = old.state_dict()
    legacy["archive_max_age_updates"] = 2  # old trainer stored the limit without enforcing it
    legacy.pop("archive_age_evictions")
    loaded = HistoryPopulation(actor, "age", 99, archive_max_age_updates=2, **opts)
    loaded.load_state_dict(legacy)
    loaded.load_state_dict(loaded.state_dict())
    assert loaded.metrics()["archive"] == [4, 6]
    assert loaded.archive_age_evictions == fixed.archive_age_evictions == 1
    for i in range(100):
        assert loaded.assignment(i, 0) == fixed.assignment(i, 0)
    assert loaded.rng.bit_generator.state == fixed.rng.bit_generator.state


@pytest.mark.parametrize("mode, max_age, expected", [
    ("thin", 0, [1, 2, 3, 4, 5, 6]), ("thin", 1, [5, 6]), ("nearest_pair", 1, [5, 6]),
])
def test_archive_draws_match_seeded_reference(mode, max_age, expected):
    pool = HistoryPopulation(tiny_actor(), "check", 12, recent=1, archive_every=1,
                             archive_filter=mode, archive_max_age_updates=max_age,
                             snapshot_probability=1, archive_share=1)
    for update, fingerprint in enumerate(np.eye(6), 1):
        pool.snapshot(update, fingerprint, 1)
    assert pool.archive == expected
    rng = np.random.default_rng(12)
    for table in range(100):
        anchor = int(rng.integers(4))
        seats = [0] * 4
        for seat in range(4):
            if seat != anchor:
                rng.random(2)  # snapshot and archive draws
                seats[seat] = rng.choice(expected)
        assert pool.assignment(table, 0) == seats
    assert pool.rng.bit_generator.state == rng.bit_generator.state


def _resume_rank(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "group").as_uri())
    try:
        trainer = HistoryDDPTrainer(small_config(updates=12), rank_output(root, rank),
                                    rank=rank, world_size=2, resume=root / "old.pt")
        for _ in range(2):
            trainer.update()
        if not rank:
            trainer.save()
    finally:
        dist.destroy_process_group()


def test_old_writer_only_checkpoint_then_two_ranks_then_single_rank(tmp_path):
    cfg = small_config(num_envs=2, steps_per_update=8, snapshot_probability=1, torch_threads=1)
    old = HistoryTrainer(cfg, tmp_path / "old")
    old.progress["updates"] = 10
    identity = old.population.snapshot(10)
    old.population.decisions[identity] = 12345
    old.population.seat_matches[identity] = 456
    old.population.archive_replacements = 7
    old.save(tmp_path / "old.pt")

    mp.spawn(_resume_rank, args=(tmp_path,), nprocs=2)
    logs = [[json.loads(line) for line in (rank_output(tmp_path, rank) / "metrics.jsonl").read_text().splitlines()]
            for rank in range(2)]
    totals = {"snapshot_decisions": 0, "snapshot_seat_matches": 0}
    for step, rows in enumerate(zip(*logs, strict=True)):
        for key in totals:
            increment = sum(row[f"step_{key}"] for row in rows)
            totals[key] += increment
            for row in rows:
                assert row["global_snapshot_counts_since_update"] == 10
                assert row[f"global_step_{key}"] == increment
                assert row[f"global_{key}"] == totals[key]
        for rank, row in enumerate(rows):
            pop = row["population"]
            assert pop["counts_since_update"] == (10 if rank else 0)
            assert pop["archive_replacements"] == 7
            assert row["step_snapshot_seat_matches"] == (0 if step else 6)
            assert pop["snapshot_seat_matches"] == (6 if rank else 462)
            assert pop["seat_matches"][str(identity)] == pop["snapshot_seat_matches"]
            assert row["step_snapshot_decisions"] == row["step_decisions"] - row["step_learner_rows"]
            base = (0 if rank else 12345)
            assert pop["snapshot_decisions"] == base + sum(
                r["step_snapshot_decisions"] for r in logs[rank][:step + 1])
            assert pop["decisions"][str(identity)] == pop["snapshot_decisions"]

    resumed = HistoryTrainer(cfg, tmp_path / "single", resume=tmp_path / "latest.pt")
    assert resumed.progress["global_snapshot_counts_through_update"] == 12
    line = resumed.update()
    assert line["global_snapshot_counts_since_update"] == 10
    assert resumed.payload()["progress"]["global_snapshot_counts_through_update"] == 13
    for key, total in totals.items():
        assert line[f"global_{key}"] == total + line[f"step_{key}"]
        assert line[f"global_{key}"] == resumed.progress[f"global_{key}"]


@pytest.mark.parametrize("gap", ["missing_count", "stale_marker", "unmarked_change"])
def test_snapshot_totals_restart_on_gaps_without_resetting_local_population(tmp_path, gap):
    cfg = small_config(num_envs=2, steps_per_update=8, snapshot_probability=1, torch_threads=1)
    first = HistoryTrainer(cfg, tmp_path / "first")
    first.population.snapshot(0)
    first.update()
    saved = first.payload()
    # A trainer without global counters still copies unknown progress fields.
    saved["progress"]["updates"] = 2
    if gap == "missing_count":
        del saved["progress"]["global_snapshot_decisions"]
        saved["progress"]["global_snapshot_counts_through_update"] = 2
    elif gap == "unmarked_change":
        del saved["progress"]["global_snapshot_counts_through_update"]
        saved["source_changes"] = [dict(at_update=1)]
    save_checkpoint(tmp_path / "gap.pt", saved)
    with pytest.warns(RuntimeWarning, match="Restarting global snapshot counts after update 2"):
        trainer = HistoryTrainer(cfg, tmp_path / "resume", resume=tmp_path / "gap.pt")
    assert trainer.population.seat_matches == first.population.seat_matches
    assert trainer.population.decisions == first.population.decisions
    assert trainer.progress["decisions"] == first.progress["decisions"]
    line = trainer.update()
    assert line["global_snapshot_counts_since_update"] == 2
    for name in ("snapshot_decisions", "snapshot_seat_matches"):
        assert line[f"global_{name}"] == line[f"step_{name}"] > 0


def test_unmarked_totals_survive_source_change_at_the_start_of_coverage(tmp_path):
    cfg = small_config(num_envs=2, steps_per_update=8, snapshot_probability=1, torch_threads=1)
    first = HistoryTrainer(cfg, tmp_path / "first")
    first.progress["updates"] = first.session_first_update = 10
    first.population.snapshot(10)
    first.update()
    saved = first.payload()
    del saved["progress"]["global_snapshot_counts_through_update"]
    saved["source_changes"] = [dict(at_update=10)]
    save_checkpoint(tmp_path / "old.pt", saved)
    trainer = HistoryTrainer(cfg, tmp_path / "resume", resume=tmp_path / "old.pt")
    line = trainer.update()
    assert line["global_snapshot_counts_since_update"] == 10
    for name in ("snapshot_decisions", "snapshot_seat_matches"):
        assert line[f"global_{name}"] == first.progress[f"global_{name}"] + line[f"step_{name}"]
