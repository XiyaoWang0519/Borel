"""Accounting tests for full-process Borel 2 comparisons."""
import json

import numpy as np
import pytest

from bench import borel2_wall as wall


def _write(path, data):
    path.write_text(json.dumps(data))


def test_circular_resampling_preserves_draws_and_rng_across_pairs():
    # The last block wraps and is truncated. The last batch is partial too.
    n, block, draws = 53, 7, 2501
    raw = np.random.default_rng(17).random((n, 2, 3))
    reference = np.random.default_rng(91)
    starts = reference.integers(n, size=(draws, 8))
    ix = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    expected = np.concatenate((raw.sum(axis=0, keepdims=True), raw[ix].sum(axis=1)))

    rng = np.random.default_rng(91)
    actual = wall._paired_totals(raw, block, draws, rng)
    assert actual.tobytes() == expected.tobytes()
    assert rng.bit_generator.state == reference.bit_generator.state


def test_replay_audit_cannot_be_used_for_timing(tmp_path):
    _segment(tmp_path / "audited")
    (tmp_path / "audited" / "trajectory.jsonl").touch()
    with pytest.raises(ValueError, match="trajectory audit"):
        wall.measure(tmp_path / "audited", 1, 4)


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
                dict(complete=False), dict(memory_guard=True),
                dict(marks=receipt["marks"][:-1]), dict(source="different")):
        _write(root / "segment.json", {**receipt, **bad})
        with pytest.raises(ValueError, match="process"):
            wall.measure(root, 1, 4)


def test_invalid_checkpoint_cadence(tmp_path):
    root = _segment(tmp_path / "broken", ranks=1)
    path = root / "manifest.json"
    m = json.loads(path.read_text())
    m["config"]["checkpoint_updates"] = 0
    _write(path, m)
    with pytest.raises(ValueError, match="positive checkpoint period"):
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


def _completed_slice(root):
    _segment(root)
    _write(root / "segment.json", dict(source="sha", started_update=122, stop=127, returncode=0,
                                       wall_s=27, marks=list(zip(range(123, 128), [15, 16, 21, 22, 23]))))
    return wall.measure(root, 1, 4)


def test_pair_totals_weight_time_and_require_every_process_receipt(tmp_path):
    first = [_completed_slice(tmp_path / s) for s in ("base1", "opt1")]
    second = [_completed_slice(tmp_path / s) for s in ("base2", "opt2")]
    for seg in second:
        seg.start["checkpoint_sha256"] = "d" * 64
        seg.manifest["config"].update(seed=42, updates=200)
    second[1].stats["whole_process"]["seconds"] = 54
    pairs = [tuple(first), tuple(second)]
    r = wall.compare(pairs, draws=10)
    assert r["distinct_checkpoints"] == 2
    assert r["timed_totals"]["baseline"]["samples"] == 168
    for arm in ("baseline", "candidate"):
        for key in ("samples_per_hour", "decisions_per_hour", "card_hours_per_100m"):
            window = r["timed_totals"][arm]
            assert window[key + "_ci95"] == pytest.approx([window[key]] * 2)
            assert key + "_ci95" not in r["process_totals"][arm]
    assert r["process_totals"]["candidate"]["seconds"] == 81
    assert r["process_totals"]["candidate"]["samples_per_hour"] == pytest.approx(210 * 3600 / 81)
    del second[0].stats["whole_process"]
    assert wall.compare(pairs, draws=10)["process_totals"] is None


@pytest.mark.parametrize("field", ["optimizer", "source", "device", "flag"])
def test_do_not_pool_mixed_conditions_with_matching_pairs(tmp_path, field):
    first = [_completed_slice(tmp_path / s) for s in ("a", "b")]
    second = [_completed_slice(tmp_path / s) for s in ("c", "d")]
    if field == "flag":
        second[1].manifest["config"]["learner_adam_graph"] = True
    elif field == "source":
        second[1].stats["source"] = "another"
    elif field == "device":
        for s in second:
            s.start["gpu_names"] = ["another"] * 2
    else:
        for s in second:
            s.manifest["config"]["fused_adam"] = False
    with pytest.raises(ValueError, match="cannot pool"):
        wall.compare([tuple(first), tuple(second)], draws=10)


def test_schedule_removes_periodic_cost_and_counts_full_slice_including_last_save(tmp_path):
    from bench.borel2_schedule import break_even_wait, project

    run = _completed_slice(tmp_path / "run")
    timing = dict(reserve_s=3, stage_s=2, sync_s=5, queue_s=9, save_s=4)
    short = project(run, limit_s=37, **timing)
    assert short["projected_periodic_saves"] == 1
    assert short["projected_updates"] == 5
    assert short["projected_samples"] == run.stats["whole_process"]["samples"]
    assert short["allocated_s"] == 34 and short["calendar_s"] == 43
    assert short["update_s_excluding_periodic_saves"] == 1
    assert short["projected_decisions"] == 5 * 8192 * 2
    assert break_even_wait(short, short) == pytest.approx(9)
    assert short["card_hours_per_100m"] == pytest.approx(1e8 * 34 * 2 / (3600 * 105))
    # Start at 122. A slice ending on 248 pays both periodic saves (124 and 248)
    # as well as the final forced save, with zero loss of tail updates.
    long = project(run, limit_s=162, **timing)
    assert long["projected_updates"] == 126 and long["projected_periodic_saves"] == 2
    assert long["allocated_s"] == 159
    assert break_even_wait(short, long) < 0
    smaller = project(run, limit_s=161, **timing)
    assert smaller["projected_updates"] == 125 and smaller["projected_periodic_saves"] == 1


def test_schedule_rejects_incoherent_and_missing_timings(tmp_path):
    from bench.borel2_schedule import project

    timing = dict(limit_s=3600, reserve_s=100, stage_s=4, sync_s=5, queue_s=0, save_s=4)
    run = _completed_slice(tmp_path / "run")
    for key, val in (("save_s", 8), ("limit_s", 100), ("queue_s", -1), ("stage_s", float("nan"))):
        with pytest.raises(ValueError):
            project(run, **{**timing, key: val})
    incomplete = wall.measure(_segment(tmp_path / "short"), 1, 4)
    with pytest.raises(ValueError, match="process"):
        project(incomplete, **timing)


def test_schedule_cli_keeps_observations_separate(tmp_path, capsys):
    from bench.borel2_schedule import main

    root = tmp_path / "run"
    _completed_slice(root)
    assert main([str(root), "--warmup", "1", "--updates", "4", "--queue-s", "20",
                 "--stage-s", "1", "--sync-s", "7", "--reserve-s", "2",
                 "--save-s", "4", "--limit-s", "3600"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["observed"]["seconds"] == 8
    assert data["projection"]["assumptions"]["queue_s"] == 20
    assert data["projection"]["calendar_s"] - data["projection"]["allocated_s"] == 20
    assert "checkpoint_space" not in data["projection"]


def test_schedule_caps_on_exact_save_boundaries_and_recomputes_time(tmp_path):
    from bench.borel2_schedule import project

    run = _completed_slice(tmp_path / "run")
    timing = dict(limit_s=3600, reserve_s=3, stage_s=2, sync_s=5, queue_s=9, save_s=4)
    by_time = project(run, **timing)
    many = project(run, checkpoint_mib=3072, **timing)
    space = many.pop("checkpoint_space")
    assert not space["limited"] and many == by_time
    assert space["retained_files"] == many["projected_periodic_saves"] + 1
    # Start at 122. The first numbered file is 124, the second 248.
    for budgets in (dict(home_budget_gib=9), dict(node_budget_gib=12),
                    dict(home_budget_gib=9, node_budget_gib=100)):
        r = project(run, checkpoint_mib=3072, **budgets, **timing)
        s = r["checkpoint_space"]
        assert s["limited"] and s["time_only_updates"] == by_time["projected_updates"]
        assert r["projected_updates"] == 125 and s["stop_update"] == 247
        assert r["projected_periodic_saves"] == 1
        assert s["retained_files"] == 2 and s["retained_output_gib"] == 6
        assert s["home_peak_budget_gib"] == 9 and s["node_peak_budget_gib"] == 12
        assert r["allocated_s"] == 154 and r["calendar_s"] == 163
        assert r["projected_samples"] == 125 * 21
        assert r["calendar_samples_per_hour"] == pytest.approx(125 * 21 * 3600 / 163)
    short = project(run, checkpoint_mib=3072, home_budget_gib=8.99, **timing)
    assert short["projected_updates"] == 1 and short["projected_periodic_saves"] == 0


def test_storage_models_a_fresh_start_without_staging_an_input():
    from bench.borel2_schedule import _storage

    n, space = _storage(0, 1000, 25, 124, 1024, None, 3)
    assert n == 247 and space["home_peak_budget_gib"] == space["node_peak_budget_gib"] == 3
    # The warmup itself already crosses a save here.
    with pytest.raises(ValueError, match="warmup"):
        _storage(120, 1000, 25, 124, 1024, 2, None)


@pytest.mark.parametrize("settings", [
    dict(node_budget_gib=10), dict(checkpoint_mib=0), dict(checkpoint_mib=-1),
    dict(checkpoint_mib=float("inf")), dict(checkpoint_mib=1024, home_budget_gib=float("nan")),
    dict(checkpoint_mib=1024, home_budget_gib=-1), dict(checkpoint_mib=1024, node_budget_gib=2),
])
def test_schedule_rejects_invalid_storage_scenarios(tmp_path, settings):
    from bench.borel2_schedule import project

    run = _completed_slice(tmp_path / "run")
    with pytest.raises(ValueError, match="storage|checkpoint"):
        project(run, limit_s=3600, reserve_s=3, stage_s=2, sync_s=5, queue_s=9, save_s=4, **settings)


def test_schedule_storage_options_are_estimates_only(tmp_path, capsys):
    from bench.borel2_schedule import main

    root = tmp_path / "run"
    _completed_slice(root)
    assert main([str(root), "--warmup", "1", "--updates", "4", "--queue-s", "20",
                 "--stage-s", "1", "--sync-s", "7", "--reserve-s", "2", "--save-s", "4",
                 "--limit-s", "3600", "--checkpoint-mib", "1024", "--node-budget-gib", "4",
                 "--home-budget-gib", "3"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["projection"]["checkpoint_space"]["stop_update"] == 247
    assert data["observed"]["last"] == 127 and "checkpoint_space" not in data["observed"]


def test_tf32_opt_in_and_no_mixed_pool(tmp_path):
    ieee = wall.measure(_segment(tmp_path / "ieee"), 1, 4, allow_tf32=True)
    assert ieee.stats["precision"] == "ieee"
    root = _segment(tmp_path / "tf32")
    for folder in (root, root / "rank-1"):
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["config"]["tf32"] = True
        manifest["float32_precision"] = {"effective": "tf32"}
        _write(path, manifest)
        metrics = folder / "metrics.jsonl"
        metrics.write_text(metrics.read_text().replace('"ieee"', '"tf32"'))
    with pytest.raises(ValueError, match="allow-tf32"):
        wall.measure(root, 1, 4)
    tf32 = wall.measure(root, 1, 4, allow_tf32=True)
    out = tmp_path / "tf32.json"
    assert wall.main(["--allow-tf32", "--pair", str(root), str(root), "--updates", "4",
                      "--warmup", "1", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["precision"] == tf32.stats["precision"] == "tf32"
    for pairs in ([(ieee, tf32)], [(ieee, ieee), (tf32, tf32)]):
        with pytest.raises(ValueError, match="precisions"):
            wall.compare(pairs, draws=2)
    metrics.write_text(metrics.read_text().replace('"tf32"', '"ieee"', 1))
    with pytest.raises(ValueError, match="training path"):
        wall.measure(root, 1, 4, allow_tf32=True)
