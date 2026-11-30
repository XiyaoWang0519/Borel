"""Focused regression checks for tooling and evaluator maintenance."""
from dataclasses import asdict, replace
import importlib
import sys

import pytest
import torch

from eval.botzone.export import export
from eval.botzone.numpy_actor import NumpyHistoryActor
from eval.policies import load_policy
from eval.search import SearchConfig
from train.history_config import HistoryPPOConfig
from train.history_model import (HistoryPolicyConfig, checkpoint_payload, fresh_player,
                                 save_history_checkpoint)
from train.history_ppo import HistoryTrainer

SMALL = HistoryPolicyConfig(width=32, layers=1, heads=4)


def make_checkpoint(tmp_path, **overrides):
    actor, critic = fresh_player(replace(SMALL, **overrides), seed=17)
    ckpt = tmp_path / "actor.pt"
    save_history_checkpoint(ckpt, checkpoint_payload(actor, critic, lineage="test", seed=17))
    return ckpt, actor


def test_search_typed_spec(tmp_path):
    ckpt, _ = make_checkpoint(tmp_path, aux_heads="belief")
    assert load_policy(f"search@sampler=belief,time_ms=1e2:{ckpt}").config == SearchConfig(
        sampler="belief", time_ms=100.0)
    assert load_policy("search@unseen_threshold=30,time_ms=250.0:greedy").config == SearchConfig(
        unseen_threshold=30, time_ms=250.0)
    assert load_policy(f"search@time_ms=0.000001:{ckpt}").config == SearchConfig(time_ms=0.000001)
    for n in (30, 40):
        assert load_policy(f"search@unseen_threshold={n}:{ckpt}").config == SearchConfig(
            unseen_threshold=n)


def test_private_attention_afterstate(tmp_path):
    from eval.private_attention_audit import adam_probe, batch_inputs, capture, collect_sample, gradients

    torch.set_num_threads(1)
    _, actor = make_checkpoint(tmp_path, candidate_afterstate=True)
    batches = collect_sample(actor, envs=2, steps=180, seed=31, matches=2,
                             minibatch_matches=2, rows_per_match=8)
    assert batches
    capture(actor, batch_inputs(batches[0]))
    gradients(actor, batches[0])
    adam_probe(actor, batches, 1, 1e-4)


def test_resume_uses_effective_torch_threads(tmp_path):
    before = torch.get_num_threads()
    try:
        config = HistoryPPOConfig(width=32, layers=1, heads=4, num_envs=2, steps_per_update=90,
                                  torch_threads=1, updates=1, epochs=1)
        first = HistoryTrainer(config, tmp_path / "first")
        first.run()
        torch.set_num_threads(1)
        resumed = HistoryTrainer(replace(config, torch_threads=0), tmp_path / "resume",
                                 resume=tmp_path / "first" / "latest.pt",
                                 resume_overrides={"torch_threads": 2})
        assert torch.get_num_threads() == resumed.config.torch_threads == 2
    finally:
        torch.set_num_threads(before)


def test_export_rejects_unsupported_architecture(tmp_path):
    ckpt, actor = make_checkpoint(tmp_path, candidate_afterstate=True)
    with pytest.raises(ValueError) as numpy_error:
        NumpyHistoryActor({}, asdict(actor.config))
    destination = tmp_path / "bad.npz"
    with pytest.raises(ValueError) as export_error:
        export(ckpt, destination)
    assert str(export_error.value) == str(numpy_error.value)
    assert not destination.exists()


@pytest.mark.parametrize("name", ["lr", "clip", "entropy", "grad_clip", "value_coef"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_training_options(name, value):
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        HistoryPPOConfig(**{name: value})


def test_tribute_review_import_is_inert(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["python"])
    assert callable(importlib.import_module("eval.tribute_review").main)


def test_ogd_root_requires_environment(monkeypatch, tmp_path):
    from eval.ogd_adapter.bridge import ogd_root

    monkeypatch.delenv("OGD_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="^Set OGD_ROOT"):
        ogd_root()
    root = tmp_path / "OpenGuanDan"
    (root / "guandan-java" / "engine").mkdir(parents=True)
    monkeypatch.setenv("OGD_ROOT", str(root))
    assert ogd_root() == root


@pytest.mark.parametrize("module, args", [
    ("eval.danlm.arena", ["diff"]),
    ("eval.danlm.arena", ["duplicate", "--checkpoint", "unused"]),
    ("eval.danlm.batched_arena", ["duplicate", "--checkpoint", "unused"]),
    ("eval.crossplay", []),
    ("eval.stage_b_baseline", []),
])
def test_eval_requires_output(module, args, capsys):
    with pytest.raises(SystemExit) as error:
        importlib.import_module(module).main(args)
    assert error.value.code == 2
    assert "--output" in capsys.readouterr().err
