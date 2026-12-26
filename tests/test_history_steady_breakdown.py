"""CPU smoke test of ``bench.history_steady_breakdown``: it advances collections with
the buffer's real API (no ``clear_completed``), keeps the matches' growing
prefixes, and times every submodule region on real minibatches."""
import torch

from bench import history_steady_breakdown as steady


def test_advance_and_breakdown_on_cpu(tmp_path, monkeypatch):
    # Exercise resume here. test_borel2_bench also runs both fresh recipes.
    config = steady.fresh_config(32, 1, 4, 40, 3)
    checkpoint = str(steady.HistoryTrainer(config, tmp_path / "source").save())
    load = torch.load
    mapped = []

    def record_read(file, **kwargs):
        if str(file) == checkpoint:
            mapped.append(kwargs.get("mmap"))
        return load(file, **kwargs)

    monkeypatch.setattr(torch, "load", record_read)
    result = steady.run(checkpoint=checkpoint, device="cpu", output_dir=str(tmp_path / "run"),
                        num_envs=4, steps=40, target_prefix=60.0, max_collections=4,
                        minibatches=1, warmup=0, repeats=1, tf32=False, width=32, layers=1,
                        seed=3)
    assert mapped and all(mapped)
    history = result["advance"]
    assert history and all(h["learner_rows"] >= 0 for h in history)
    # Matches continue across collections: later collections read longer prefixes.
    assert history[-1]["max_prefix"] >= history[0]["max_prefix"]
    assert result["reached_target"] == (history[-1]["mean_prefix"] >= 60.0)
    assert result["measured"]["rows"] > 0
    assert set(result["full_ms"]) >= {"batch_and_upload", "forward", "backward"}
    assert set(result["regions"]) == set(steady.REGIONS)
    for region in result["regions"].values():
        assert region["forward_ms"] > 0 and region["forward_backward_ms"] > 0
    detail = result["minibatch_detail"][0]
    assert detail["calls"]["candidate_router"] >= 1 and detail["candidates"] >= detail["rows"]
    assert result["float32_precision"]["effective"] == "ieee"


def test_recorder_restores_modules_and_replays_detached(tmp_path):
    trainer = steady.HistoryTrainer(steady.fresh_config(32, 1, 4, 40, 3), tmp_path / "run")
    recorder = steady.Recorder(trainer)
    assert "forward" in vars(trainer.actor.candidate_router)
    recorder.close()
    for name in ("encode_stream",):
        assert name not in vars(trainer.actor)
    assert "forward" not in vars(trainer.actor.candidate_router)
    assert "forward" not in vars(trainer.critic)
    leaf = torch.ones(2, requires_grad=True)
    detached = steady._detach({"x": (leaf * 2, torch.arange(3))})
    assert detached["x"][0].is_leaf and detached["x"][0].requires_grad
    assert not detached["x"][1].requires_grad
