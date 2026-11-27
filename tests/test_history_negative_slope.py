"""The leaky hidden unit (``negative_slope``) and the scorer/critic LayerNorm
(``hidden_norm``) of the history player.

With both off the model must stay the exact ReLU model every earlier
checkpoint was built with. A positive slope must reach every hidden unit, the
norm must sit before every activation of the scorer and the critic, and every
hand-written fast path must compute the same function as the reference forward.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import tests.test_history_large_trunk as large_trunk
import tests.test_history_snapshot_batch as snapshot_batch
from eval.botzone.numpy_actor import NumpyHistoryActor
from train.history_activation import activate, activation_module, module_slope
from train.history_config import build_parser, config_from_args, parse_resume_overrides
from train.history_model import HistoryPolicyConfig, config_record, fresh_player
from train.history_ppo import HistoryPPOConfig, HistoryTrainer

SLOPE = 0.01
SMALL = dict(large_trunk.SMALL, **large_trunk.HEADS)
FIXES = [dict(negative_slope=SLOPE), dict(negative_slope=SLOPE, hidden_norm=True),
         dict(hidden_norm=True)]
FIX_IDS = ["leaky", "leaky+norm", "norm"]


def test_activation_helpers_agree():
    x = torch.linspace(-3, 3, 13)
    for slope in (0.0, SLOPE, 0.2):
        torch.testing.assert_close(activation_module(slope)(x), activate(x, slope), rtol=0, atol=0)
        assert module_slope(activation_module(slope)) == slope
    torch.testing.assert_close(activate(x, SLOPE), torch.where(x > 0, x, SLOPE * x))
    assert type(activation_module(0.0)) is nn.ReLU and module_slope(F.relu) == 0.0
    assert module_slope(nn.GELU()) is None
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            HistoryPolicyConfig(negative_slope=bad)


@pytest.mark.parametrize("base", [{}, SMALL])
def test_slope_zero_is_the_unchanged_relu_model(base):
    default, leaky = HistoryPolicyConfig(**base), HistoryPolicyConfig(**base, negative_slope=SLOPE)
    assert "negative_slope" not in config_record(default)
    assert config_record(leaky)["negative_slope"] == SLOPE
    assert HistoryPolicyConfig(**config_record(leaky)) == leaky
    (actor0, critic0), (actor1, critic1) = fresh_player(default, 5), fresh_player(leaky, 5)
    # No parameter is added or re-drawn: the same seed gives the same weights.
    for a, b in ((actor0, actor1), (critic0, critic1)):
        assert list(a.state_dict()) == list(b.state_dict())
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert not any(type(m) is nn.LeakyReLU for m in (*actor0.modules(), *critic0.modules()))
    assert all(layer.activation is F.relu for layer in actor0.stream.layers)
    # Every hidden unit of the leaky model is leaky, with the configured slope.
    assert not any(type(m) is nn.ReLU for m in (*actor1.modules(), *critic1.modules()))
    assert {m.negative_slope for m in (*actor1.modules(), *critic1.modules())
            if type(m) is nn.LeakyReLU} == {SLOPE}
    assert all(module_slope(layer.activation) == SLOPE for layer in actor1.stream.layers)
    if actor1.private_decoder is not None:
        assert all(layer.negative_slope == SLOPE for layer in actor1.private_decoder.layers)
    actor1.load_state_dict(actor0.state_dict())      # a ReLU checkpoint loads into the leaky model


@pytest.mark.parametrize("base", [{}, SMALL])
def test_hidden_norm_sits_before_every_scorer_and_critic_activation(base):
    plain = HistoryPolicyConfig(**base)
    normed = HistoryPolicyConfig(**base, hidden_norm=True, negative_slope=SLOPE)
    assert "hidden_norm" not in config_record(plain) and config_record(normed)["hidden_norm"] is True
    assert HistoryPolicyConfig(**config_record(normed)) == normed
    (actor0, critic0), (actor1, critic1) = fresh_player(plain, 5), fresh_player(normed, 5)
    for stack, layers in ((actor1.fusion[0], 2), (critic1.tower, normed.critic_layers)):
        kinds = [type(m) for m in stack]
        assert kinds == [nn.Linear, nn.LayerNorm, nn.LeakyReLU] * layers
    assert not any(type(m) is nn.LayerNorm for m in (*actor0.fusion[0], *critic0.tower))
    # LayerNorm draws no random numbers: every other weight keeps its initial value.
    state0, state1 = actor0.state_dict(), actor1.state_dict()
    assert all(torch.equal(state0[k], state1[k]) for k in state0 if not k.startswith("fusion."))
    assert torch.equal(state0["fusion.0.0.weight"], state1["fusion.0.0.weight"])
    assert torch.equal(state0["fusion.0.2.weight"], state1["fusion.0.3.weight"])
    assert torch.equal(state0["fusion.1.weight"], state1["fusion.1.weight"])
    assert torch.equal(critic0.state_dict()["tower.2.weight"], critic1.state_dict()["tower.3.weight"])
    # However large the scorer's input, the activation input keeps one scale.
    x = torch.randn(64, actor1.fusion[0][0].in_features)
    with torch.no_grad():
        small, large = (actor1.fusion[0][:2](scale * x) for scale in (1.0, 1000.0))
    assert abs(float(small.pow(2).mean()) - 1.0) < 0.05 and abs(float(large.pow(2).mean()) - 1.0) < 0.05


def test_cli_and_botzone_boundary():
    args = build_parser().parse_args(["--output", "x", "--negative-slope", str(SLOPE),
                                      "--hidden-norm"])
    config = config_from_args(args)
    assert config.negative_slope == SLOPE and config.policy_config().negative_slope == SLOPE
    assert config.hidden_norm and config.policy_config().hidden_norm
    default = config_from_args(build_parser().parse_args(["--output", "x"]))
    assert default.negative_slope == 0.0 and not default.hidden_norm
    assert parse_resume_overrides([f"negative_slope={SLOPE}"]) == {"negative_slope": SLOPE}
    with pytest.raises(ValueError):          # new parameters: never switched on by a resume
        parse_resume_overrides(["hidden_norm=true"])
    for unsupported in ({"negative_slope": SLOPE}, {"hidden_norm": True}):
        with pytest.raises(ValueError, match="ReLU hidden units only"):
            NumpyHistoryActor({}, {"width": 32, "heads": 4, "layers": 1, "max_rounds": 16,
                                   **unsupported})


def test_scalar_and_cached_batched_play_match_with_fix(tmp_path, monkeypatch):
    # The existing large-model check (full-prefix scalar policy against the batched
    # KV-cache evaluator, deal by deal), with every hidden unit leaky and the norms on.
    monkeypatch.setitem(large_trunk.LARGE, "negative_slope", SLOPE)
    monkeypatch.setitem(large_trunk.LARGE, "hidden_norm", True)
    large_trunk.test_large_duplicate_scalar_and_batched_match_each_leg(tmp_path)


@pytest.mark.parametrize("fix", FIXES, ids=FIX_IDS)
@pytest.mark.parametrize("obs_mode,private_layers", [("private_only", 4), ("card_counter", 3)])
def test_merged_snapshot_head_matches_reference_with_fix(obs_mode, private_layers, fix, monkeypatch):
    original = snapshot_batch._decoder_config
    monkeypatch.setattr(snapshot_batch, "_decoder_config",
                        lambda **kwargs: replace(original(**kwargs), **fix))
    snapshot_batch.test_large_trunk_merged_and_compact_match_uncached_identities(
        obs_mode, private_layers, monkeypatch)


@pytest.mark.parametrize("fix", FIXES[:2], ids=FIX_IDS[:2])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_rollout_fast_paths_match_the_learner_with_fix(tmp_path, device, fix):
    # KV cache, paged cache, merged snapshot policies and encoder, wide projection and
    # prefill on (plus the Triton paged attention on CUDA); the collector's stored
    # log-probabilities must match the learner's. The CUDA case is part of the launch gate.
    snapshot_batch._check_rollout_speed_flags(tmp_path, device, private_hidden=64, private_layers=3,
                                              trunk_hidden=96, **fix)


def test_resume_can_switch_a_relu_run_to_the_leaky_unit(tmp_path):
    config = HistoryPPOConfig(**SMALL, num_envs=3, steps_per_update=90, seed=17, torch_threads=1,
                              minibatch_matches=3, snapshot_updates=1, snapshot_probability=1.0,
                              epochs=1, updates=1)
    origin = HistoryTrainer(config, tmp_path / "origin")
    origin.update()
    checkpoint = origin.save()
    assert "negative_slope" not in torch.load(checkpoint, weights_only=False)["model_config"]
    same = HistoryTrainer(HistoryPPOConfig(updates=2), tmp_path / "same", resume=checkpoint)
    assert same.actor.config.negative_slope == 0.0
    leaky = HistoryTrainer(HistoryPPOConfig(updates=2), tmp_path / "leaky", resume=checkpoint,
                           resume_overrides=parse_resume_overrides([f"negative_slope={SLOPE}"]))
    assert leaky.config.negative_slope == leaky.actor.config.negative_slope == SLOPE
    assert leaky.critic.config.negative_slope == SLOPE
    for a, b in zip(same.actor.state_dict().values(), leaky.actor.state_dict().values()):
        assert torch.equal(a, b)                       # same weights, different function
    line = leaky.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0
    saved = torch.load(leaky.save(), weights_only=False)
    assert saved["model_config"]["negative_slope"] == SLOPE
    again = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "again", resume=leaky.save())
    assert again.actor.config.negative_slope == SLOPE
