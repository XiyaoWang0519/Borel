"""The all-off comparison must detect changes outside the final learner weights."""
import pickle

import pytest

from scripts import borel2_off_equivalence as off
from train.history_config import HistoryPPOConfig
from train.history_model import fresh_player


def test_all_off_initial_weights_precision_and_pool(tmp_path, exact_torch) -> None:
    path = tmp_path / "dump.pkl"
    assert off.main(["dump", str(path), "--run-dir", str(tmp_path / "run"),
                     "--configs", "tiny", "--set", "updates=1"]) == 0
    original = pickle.loads(path.read_bytes())["runs"]
    changed = pickle.loads(path.read_bytes())["runs"]
    run = changed["tiny"]
    config = HistoryPPOConfig(**dict(off.CONFIGS["tiny"], updates=1))
    actor, critic = fresh_player(config.policy_config(), config.seed)
    for key, model in (("actor", actor), ("critic", critic)):
        initial = run["initial_" + key]
        assert initial.keys() == model.state_dict().keys()
        for name, tensor in model.state_dict().items():
            assert initial[name].tobytes() == tensor.numpy().tobytes()
        assert any(v.tobytes() != run[key][k].tobytes() for k, v in initial.items())
        next(iter(initial.values())).flat[0] += 1
    assert run["initial_precision"]["effective"] == run["float32_precision"]["effective"] == "ieee"
    assert run["lines"][0]["float32_precision"] == "ieee"
    run["initial_precision"]["effective"] = "tf32"
    run["float32_precision"]["effective"] = "tf32"
    run["lines"][0]["float32_precision"] = "tf32"
    assert not run["initial_population"]["snapshots"]
    snapshot, = run["population"]["snapshots"].values()
    next(iter(snapshot["model"].values())).flat[0] += 1
    mismatches = off.differences(original, changed)
    assert {m[1] for m in mismatches} == {
        "initial_actor", "initial_critic", "initial_precision", "float32_precision",
        "metrics", "population",
    }
    assert ("tiny", "metrics", 0, ["float32_precision"]) in mismatches
    legacy = original["tiny"]
    del legacy["initial_actor"], legacy["population"], legacy["lines"][0]["float32_precision"]
    assert off.differences(original, original)


def test_pool_lineage_and_metric_filters() -> None:
    pool = {"lineage": "stage-3-a", "snapshots": {1: {"metadata": {"lineage": "stage-3-b"}}}}
    with pytest.raises(ValueError, match="population"):
        off._population(pool, "stage-3-a")
    assert off._metrics({"cuda_trim": {"learn": {"seconds": 2, "allocated_before": 4}},
                         "learn_phase_seconds": {}, "decisions_per_sec": 4, "phase_count": 3,
                         "cuda_allocation_retries": 1, "float32_precision": "tf32"}) == {
        "cuda_trim": {"learn": {"allocated_before": 4}}, "phase_count": 3,
        "cuda_allocation_retries": 1, "float32_precision": "tf32",
    }
