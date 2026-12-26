from dataclasses import replace
import json

import pytest

from bench import borel2_gpu_bench as bench
from bench import history_steady_breakdown as steady


@pytest.mark.parametrize("borel2", [False, True])
def test_steady_breakdown_tracks_present_regions(tmp_path, single_thread, borel2):
    trace = tmp_path / "trace.json" if borel2 else None
    result = steady.run(checkpoint=None, device="cpu", output_dir=str(tmp_path / "run"),
                        num_envs=2, steps=64, target_prefix=5, max_collections=4,
                        minibatches=1, warmup=0, repeats=1, tf32=False,
                        width=32, layers=1, seed=7, borel2=borel2, trace_out=trace)
    added = {"rank_encoder", "belief_grid", "grid_exchange", "teaching_head"}
    expected = {"stream_encoder", "private_decoder", "action_tower", "critic", "candidate_router"}
    if borel2:
        expected = (expected - {"action_tower"}) | added
        assert len(result["top_ops"]["self_cpu"]) == 20
        assert result["top_ops"]["self_cuda"] == []
        assert json.loads(trace.read_text())["traceEvents"]
    assert set(result["regions"]) >= expected
    if not borel2:
        assert not added.intersection(result["regions"])
    for name in expected:
        assert result["regions"][name]["forward_ms"] > 0
        assert result["regions"][name]["forward_backward_ms"] > 0
    assert all(result["minibatch_detail"][0][key] == 0 for key in steady.CUDA_MEMORY_KEYS)


def test_benchmark_cpu_json(tmp_path, single_thread, monkeypatch):
    # Stagger round completions across the timed and profiled updates. Run the
    # real learner in both without tracing a second epoch of the same samples.
    def short_trace(*args, **kwargs):
        return replace(steady.fresh_borel2_config(*args, **kwargs),
                       num_envs=3, steps_per_update=36, epochs=1)

    monkeypatch.setattr(bench, "fresh_borel2_config", short_trace)
    output = tmp_path / "bench.json"
    assert bench.main(["--scale", "tiny", "--device", "cpu", "--arms", "ref",
                       "--warmup-updates", "1", "--measure-updates", "1",
                       "--profile-ops", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert (result["device"], result["scale"], result["world_size"]) == ("cpu", "tiny", 1)
    assert set(result["arms"]) == {"ref"}
    arm = result["arms"]["ref"]
    assert arm["config"]["grid_layers"] == 2 and not arm["config"]["tf32"]
    assert len(arm["samples"]) == 1
    for key in ("update_seconds", "collect_seconds", "learn_seconds", "decisions_per_sec",
                "learn_decisions_per_sec", "mean_prefix", "mean_effective_prefix"):
        stat = arm["summary"][key]
        assert stat["min"] == stat["median"] == stat["max"] == arm["samples"][0][key] > 0
    for key in steady.CUDA_MEMORY_KEYS:
        assert arm["summary"][key] == {"min": 0, "median": 0, "max": 0}
    assert arm["summary"]["population_snapshots"]["median"] == 1
    assert arm["summary"]["phase_seconds"] and arm["summary"]["learn_phase_seconds"]
    assert arm["summary"]["single_gpu_hours_per_1b_decisions"] is None
    profile = arm["profile_ops"]
    assert profile["aten_dispatches"] == sum(profile["aten_counts"].values()) > 0
    assert any("backward" in name for name in profile["aten_counts"])
    assert profile["top_ops"]["self_cpu"]
