"""Accounting tests for full-process Borel 2 comparisons."""
import json

import pytest

from bench import borel2_wall as wall


def _write(path, data):
    path.write_text(json.dumps(data))


def _segment(root, ranks=2, stretch=1., change=None):
    cfg = dict(num_envs=128, steps_per_update=64, minibatch_matches=8, tf32=False,
               epochs=2, candidate_router_width=384, candidate_router_rounds=4,
               checkpoint_updates=124, profile_collection=False, profile_learn=False)
    for rank in range(ranks):
        path = root / f"rank-{rank}" if rank else root
        path.mkdir()
        m = dict(lineage="test", engine_digest="engine", torch="1", model_config={},
                 config=cfg, source={"source_sha256": "sha"})
        if ranks > 1:
            m["distributed"] = dict(rank=rank, world_size=ranks, gpu_leaders=[0, 1],
                                    ddp_backend="ipc")
        _write(path / "manifest.json", m)
        t = 500 + 100 * rank
        with (path / "metrics.jsonl").open("w") as stream:
            # U124 saves. The extra four seconds appear in the next interval.
            for i, d in enumerate([15, 1, 5, 1, 1]):
                t += stretch * d
                r = dict.fromkeys(wall.TRAJECTORY, 0.0)
                r.update(update=123 + i, elapsed_seconds=t, step_decisions=8192,
                         update_samples=10 + rank, decisions=(123+i) * ranks * 8192,
                         global_update_samples=sum(10 + j for j in range(ranks)),
                         global_step_decisions=ranks * 8192, minibatches=32, microbatches=33,
                         cuda_peak_reserved_bytes=123, cuda_peak_allocated_bytes=100,
                         cuda_allocation_retries=0, collect_seconds=.3 + rank * .05,
                         learn_seconds=.4, cuda_trim_seconds=.05, float32_precision="ieee",
                         collection_profile_synchronized=False, learn_phase_seconds={},
                         critic_seat_lookup_misses=0)
                if i == 2 and change and rank == ranks - 1:
                    r.update(change)
                print(json.dumps(r), file=stream)
    _write(root / "start.json", dict(checkpoint_sha256="a"*64, gpu_names=["L40S"] * min(2, ranks)))
    return root


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_global_rows_counted_once_with_saves_and_paired_intervals(tmp_path, ranks):
    a = wall.measure(_segment(tmp_path / "a", ranks), 1, 4)
    b = wall.measure(_segment(tmp_path / "b", ranks, .5), 1, 4)
    assert a.stats["seconds"] == 8
    assert a.stats["samples"] == 4 * sum(10 + j for j in range(ranks))
    assert a.stats["decisions"] == 8192 * ranks * 4
    assert a.stats["optimizer_steps_per_network"] == 32 * 4
    assert a.stats["routine_saves"] == [124]
    assert a.stats["collect_seconds"]["spread_sum"] == pytest.approx((ranks-1) * .2)
    assert a.stats["card_hours_per_100m"] == pytest.approx(
        1e8 * min(ranks, 2) / a.stats["samples_per_hour"])
    result = wall.compare([(a, b)], block=2, draws=100)
    assert result["hours_for_100h"] == pytest.approx(50)
    assert result["hours_for_100h_ci95"] == pytest.approx([50, 50])
    assert result["pooled"]["samples"] == {"ratio": 2., "ci95": [2., 2.]}
    assert result["card_hours_saved"]["1000000000"] == pytest.approx(
        5 * a.stats["card_hours_per_100m"])


@pytest.mark.parametrize("change", [
    dict(update_samples=12), dict(update=126), dict(float32_precision="tf32"),
    dict(critic_seat_lookup_misses=1), dict(collection_profile_synchronized=True),
    dict(learn_phase_seconds={"backward": 1.}), dict(value_loss=float("nan")),
    dict(minibatches=31), dict(elapsed_seconds=1),
])
def test_refuse_bad_update(tmp_path, change):
    with pytest.raises(ValueError):
        wall.measure(_segment(tmp_path / "bad", change=change), 1, 4)


def test_refuse_mixed_recipes_and_unmatched_resumes(tmp_path):
    a = wall.measure(_segment(tmp_path / "a"), 1, 4)
    b = wall.measure(_segment(tmp_path / "b"), 1, 4)
    b.manifest["config"]["minibatch_matches"] = 4
    with pytest.raises(ValueError, match="recipe"):
        wall.compare([(a, b)])
    b.manifest["config"]["minibatch_matches"] = 8
    b.manifest["config"]["rollout_trim_cuda_cache"] = False
    wall.compare([(a, b)], draws=10)
    b.start["checkpoint_sha256"] = "b"*64
    with pytest.raises(ValueError, match="checkpoint"):
        wall.compare([(a, b)])


def test_no_partial_window_or_crossing_missing_rank(tmp_path):
    root = _segment(tmp_path / "a")
    with pytest.raises(ValueError, match="complete"):
        wall.measure(root, 1, 3)
    with pytest.raises(ValueError, match="warmup"):
        wall.measure(root, 0, 5)
    with pytest.raises(ValueError, match="longer"):
        s = wall.measure(root, 1, 4)
        wall.compare([(s, s)], block=5)


def test_cli(tmp_path):
    a, b = _segment(tmp_path / "a"), _segment(tmp_path / "b", stretch=.75)
    out = tmp_path / "measurement.json"
    assert wall.main(["--pair", str(a), str(b), "--updates", "4", "--warmup", "1",
                      "--output", str(out)]) == 0
    assert json.loads(out.read_text())["hours_for_100h"] == pytest.approx(75)


def test_full_process_cost_includes_startup_and_final_save(tmp_path):
    root = _segment(tmp_path / "r")
    receipt = dict(source="sha", started_update=122, stop=127, returncode=0,
                   wall_s=27, marks=list(zip(range(123, 128), [15, 16, 21, 22, 23])))
    _write(root / "segment.json", receipt)
    segment = wall.measure(root, 1, 4)
    all_rows = segment.stats["whole_process"]
    assert segment.stats["seconds"] == 8
    assert all_rows["final_save_and_exit_s"] == 4
    assert all_rows["launch_to_first_update_s"] == 15
    assert all_rows["samples_per_hour"] == pytest.approx(105 * 3600 / 27)
    assert all_rows["decisions_per_hour"] == pytest.approx(5 * 8192 * 2 * 3600 / 27)
    for bad in (dict(returncode=1), dict(wall_s=22), dict(started_update=0),
                dict(marks=receipt["marks"][:-1]), dict(source="different")):
        _write(root / "segment.json", {**receipt, **bad})
        with pytest.raises(ValueError, match="process"):
            wall.measure(root, 1, 4)


def test_validate_receipts_and_nonleader_counts(tmp_path):
    root = _segment(tmp_path / "r")
    start = json.loads((root / "start.json").read_text())
    for changes in (dict(world_size=3), dict(update=0)):
        _write(root / "start.json", {**start, **changes})
        with pytest.raises(ValueError):
            wall.measure(root, 1, 4)
    for changes in (dict(global_update_samples=1), dict(update_samples=-1),
                    dict(global_step_decisions=1)):
        with pytest.raises(ValueError):
            wall.measure(_segment(tmp_path / next(iter(changes)), change=changes), 1, 4)
