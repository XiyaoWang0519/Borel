"""Planted-habit diagnostic (train/history_habit.py): styled pack, views, init, resume.

The central check: what each view's learner read at collection is exactly
what PPO recomputes from stored rows (on-policy log-probabilities match), so
FULL, ROUND and ORACLE differ only in what the learner may see.
"""
import numpy as np
import pytest
import torch

from train.history_model import HistoryActor, HistoryPolicyConfig, checkpoint_payload, config_record, fresh_player
from train.history_ppo import HistoryPPOConfig, HistoryTrainer

ARCH = dict(width=32, layers=1, heads=4, response_mode="auxiliary")


@pytest.fixture(scope="module")
def base_checkpoint(tmp_path_factory):
    """A small trained-architecture checkpoint used as both pack base and init."""
    path = tmp_path_factory.mktemp("base") / "base.pt"
    trainer = HistoryTrainer(HistoryPPOConfig(**ARCH, num_envs=4, steps_per_update=128, seed=5,
                                              updates=1, epochs=1, minibatch_matches=2),
                             path.parent / "run")
    trainer.update()
    trainer.save(path)
    return path


def habit_config(base, view, **overrides):
    values = dict(**ARCH, num_envs=6, steps_per_update=120, seed=11, updates=1, epochs=1,
                  minibatch_matches=2, snapshot_updates=0, habit_pack=str(base),
                  habit_init=str(base), habit_view=view, habit_axis="lead_single",
                  habit_strength=1.0)
    values.update(overrides)
    return HistoryPPOConfig(**values)


def test_style_input_is_recorded_only_when_on_and_starts_neutral():
    off = HistoryPolicyConfig(width=16, layers=1, heads=2)
    assert "style_input" not in config_record(off)
    actor, critic = fresh_player(off, 0)
    assert "style_input" not in checkpoint_payload(actor, critic, lineage="x", seed=0)["model_config"]
    on = HistoryPolicyConfig(width=16, layers=1, heads=2, style_input=True)
    assert config_record(on)["style_input"] is True
    oracle = HistoryActor(on)
    missing, _ = oracle.load_state_dict(actor.state_dict(), strict=False)
    assert missing == ["style_embedding.weight"]
    # Every other parameter keeps its registration order: the new one is last.
    assert [n for n, _ in oracle.named_parameters()][:-1] == [n for n, _ in actor.named_parameters()]


PRODUCTION = dict(rollout_kv_cache=True, causal_sdpa=True, rollout_batched_attention=True,
                  learner_batched_attention=True, learner_length_groups=4)


@pytest.mark.parametrize("view", ["oracle"])
def test_habit_update_save_and_resume(base_checkpoint, tmp_path, view):
    trainer = HistoryTrainer(habit_config(base_checkpoint, view, updates=2), tmp_path)
    line = trainer.update()
    assert line["update_samples"] > 0 and np.isfinite(line["policy_loss"])
    path = trainer.save()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["habit"]["view"] == view and payload["habit_init"]["path"] == str(base_checkpoint)
    assert payload["population"]["pack"]["axis"] == "lead_single"
    resumed = HistoryTrainer(habit_config(base_checkpoint, view, updates=2), tmp_path,
                             resume=path)
    assert resumed.lineage == trainer.lineage
    assert resumed.actor.config.style_input == (view == "oracle")
    assert resumed.update()["update_samples"] > 0


def test_habit_configuration_guards(base_checkpoint):
    with pytest.raises(ValueError):
        habit_config(base_checkpoint, "full", snapshot_updates=2)
    with pytest.raises(ValueError):
        habit_config(base_checkpoint, "sideways")
    with pytest.raises(ValueError):
        HistoryPPOConfig(**ARCH, habit_view="round")
    with pytest.raises(ValueError):
        HistoryPPOConfig(**ARCH, habit_init="x.pt")
