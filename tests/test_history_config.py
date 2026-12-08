"""Run preparation uses history configuration without loading the training runtime."""
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from train.history_config import (HistoryPPOConfig, RESUME_OVERRIDES, build_parser,
                                  config_from_args, parse_loop_steps, parse_resume_overrides)

ROOT = Path(__file__).resolve().parents[1]


def test_configuration_import_and_parsing_need_only_standard_library():
    script = textwrap.dedent("""
        import importlib.abc
        import sys
        from dataclasses import asdict

        sys.path.insert(0, sys.argv[1])

        class NoTrainingRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'torch', 'gd', 'numpy'}:
                    raise RuntimeError(f'configuration imported {fullname}')
                if fullname in {'train.history_model', 'train.history_ppo'}:
                    raise RuntimeError(f'configuration imported {fullname}')

        sys.meta_path.insert(0, NoTrainingRuntime())
        from train.history_config import (
            HistoryPPOConfig, REWARD_SEMANTICS, build_parser, config_from_args,
            parse_arm_schedule, parse_resume_overrides,
        )
        config = config_from_args(build_parser().parse_args([
            '--output', 'kit', '--width', '32', '--wild-usage', 'minimal',
            '--rollout-kv-cache', '--rollout-paged-cache',
            '--rollout-trim-cuda-cache', 'auto',
        ]))
        assert asdict(config)['width'] == 32
        assert config.wild_usage == 'minimal'
        assert config.rollout_paged_cache and config.rollout_trim_cuda_cache is None
        assert parse_arm_schedule('2:off,1:on') == [(2, False), (1, True)]
        assert parse_resume_overrides([
            'num-envs=4', 'rollout_trim_cuda_cache=false', 'wild-usage=all',
        ]) == {
            'num_envs': 4, 'rollout_trim_cuda_cache': False, 'wild_usage': 'all',
        }
        assert REWARD_SEMANTICS['reward']
        try:
            HistoryPPOConfig(rollout_paged_cache=True)
        except ValueError:
            pass
        else:
            raise AssertionError('configuration did not validate cache dependencies')
    """)
    done = subprocess.run([sys.executable, "-I", "-c", script, str(ROOT)],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def test_trainer_keeps_configuration_imports_compatible():
    from train import history_config, history_ppo

    for name in ("HistoryPPOConfig", "REWARD_SEMANTICS", "RESUME_OVERRIDES",
                 "parse_arm_schedule", "parse_resume_overrides", "build_parser",
                 "optional_bool", "config_from_args"):
        assert getattr(history_ppo, name) is getattr(history_config, name)


def test_policy_configuration_is_materialized_on_request():
    from train.history_model import HistoryPolicyConfig

    config = HistoryPPOConfig(width=32, layers=1, heads=2, window=8,
                              max_rounds=12, response_mode="explicit")
    assert config.policy_config() == HistoryPolicyConfig(
        width=32, layers=1, heads=2, window=8, max_rounds=12, response_mode="explicit")


def test_parser_defaults_and_payload_filter_preserve_run_configuration():
    config = config_from_args(build_parser().parse_args(["--output", "kit"]))
    assert config == HistoryPPOConfig()
    assert HistoryPPOConfig.from_payload({**asdict(config), "stage": "history_ppo"},
                                        updates=5) == HistoryPPOConfig(updates=5)


@pytest.mark.parametrize("item", ["width=32", "lr=0.1", "rollout_trim_cuda_cache=maybe"])
def test_resume_parser_preserves_change_boundary(item):
    with pytest.raises(ValueError):
        parse_resume_overrides([item])


def test_wild_usage_config_validation_and_action_config():
    import gd

    assert HistoryPPOConfig().wild_usage == "all"
    assert HistoryPPOConfig().action_config().wild_usage == gd.WildUsage.All
    assert HistoryPPOConfig(wild_usage="minimal").action_config().wild_usage == gd.WildUsage.Minimal
    with pytest.raises(ValueError, match="wild_usage"):
        HistoryPPOConfig(wild_usage="none")


@pytest.mark.parametrize("name", ["lr", "clip", "entropy", "grad_clip", "value_coef"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_training_options(name, value):
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        HistoryPPOConfig(**{name: value})


def test_nonfinite_numpy_scalar_in_saved_config_is_rejected():
    import numpy as np
    with pytest.raises(ValueError, match="grad_clip must be finite"):
        HistoryPPOConfig.from_payload({"grad_clip": np.float32("nan")})
    assert HistoryPPOConfig.from_payload({"grad_clip": np.float32(5.0)}).grad_clip == 5.0


def test_candidate_router_cli_and_defaults():
    defaults = config_from_args(build_parser().parse_args(["--output", "kit"]))
    assert defaults.candidate_router_rounds == 0
    assert defaults.candidate_router_width == 256
    assert defaults.candidate_router_heads == 8
    assert defaults.candidate_router_slots == 8
    assert defaults.candidate_share_rounds is False
    assert defaults.candidate_loop_steps == ""
    assert defaults.candidate_router_triton is False

    config = config_from_args(build_parser().parse_args([
        "--output", "kit", "--candidate-router-rounds", "4",
        "--candidate-router-width", "384", "--candidate-router-heads", "12",
        "--candidate-router-slots", "6", "--candidate-share-rounds",
        "--candidate-loop-steps", "2:15,3:25,4:60", "--candidate-router-triton",
    ]))
    assert config == HistoryPPOConfig(
        candidate_router_rounds=4, candidate_router_width=384,
        candidate_router_heads=12, candidate_router_slots=6,
        candidate_share_rounds=True, candidate_loop_steps="2:15,3:25,4:60",
        candidate_router_triton=True)


def test_candidate_router_policy_config_forwarding(monkeypatch):
    from train import history_model

    # Inspect the architecture constructor arguments without building the model.
    monkeypatch.setattr(history_model, "HistoryPolicyConfig", lambda **kwargs: kwargs)
    config = HistoryPPOConfig(candidate_router_rounds=4, candidate_router_width=384,
                              candidate_router_heads=12, candidate_router_slots=6,
                              candidate_share_rounds=True, candidate_loop_steps="2:1,4:3")
    kwargs = config.policy_config()
    router_fields = {
        "candidate_router_rounds": 4, "candidate_router_width": 384,
        "candidate_router_heads": 12, "candidate_router_slots": 6,
        "candidate_share_rounds": True,
    }
    assert {key: kwargs[key] for key in router_fields} == router_fields
    assert "candidate_loop_steps" not in kwargs
    assert "candidate_router_triton" not in kwargs
    assert not router_fields.keys() & HistoryPPOConfig().policy_config().keys()


def test_parse_loop_steps():
    assert parse_loop_steps("") == ()
    assert parse_loop_steps(" \t ") == ()
    assert parse_loop_steps("4:17") == ((4, 1.0),)
    steps = parse_loop_steps("4:60, 2:15, 3:25")
    assert isinstance(steps, tuple)
    assert tuple(k for k, _ in steps) == (4, 2, 3)
    weights = tuple(w for _, w in steps)
    assert weights == pytest.approx((0.6, 0.15, 0.25))
    assert sum(weights) == pytest.approx(1.0)
    assert parse_loop_steps("1:1e308,2:1e308") == ((1, 0.5), (2, 0.5))


@pytest.mark.parametrize("spec", [
    "2", "2=1", ":1", "2:", "x:1", "2:x", "1.5:1", "2:1:2",
    ",2:1", "2:1,", "2:1,,3:1", "0:1", "-1:1", "2:0", "2:-1",
    "2:nan", "2:inf", "2:-inf", "2:1,2:4",
])
def test_parse_loop_steps_invalid(spec):
    with pytest.raises(ValueError, match="candidate_loop_steps"):
        parse_loop_steps(spec)


@pytest.mark.parametrize("overrides, message", [
    ({"candidate_router_rounds": -1}, "candidate_router_rounds"),
    ({"candidate_router_width": 0}, "candidate_router_width"),
    ({"candidate_router_heads": 0}, "candidate_router_heads"),
    ({"candidate_router_slots": 0}, "candidate_router_slots"),
    ({"candidate_router_width": 257}, "divisible"),
    ({"candidate_share_rounds": True}, "candidate_share_rounds"),
    ({"candidate_loop_steps": "2:1"}, "candidate_loop_steps"),
    ({"candidate_router_rounds": 4, "candidate_loop_steps": "2:1"},
     "candidate_share_rounds"),
    ({"candidate_router_rounds": 4, "candidate_share_rounds": True,
      "candidate_loop_steps": "2:nan"}, "candidate_loop_steps"),
    ({"candidate_router_triton": True}, "candidate_router_triton"),
])
def test_candidate_router_config_validation(overrides, message):
    with pytest.raises(ValueError, match=message):
        HistoryPPOConfig(**overrides)


@pytest.mark.parametrize("overrides, message", [
    ({"candidate_context": True}, "candidate_router replaces candidate_context"),
    ({"response_mode": "explicit"}, "candidate_router does not support explicit"),
    ({"factor_scorer_input": True}, "factor_scorer_input applies only"),
])
def test_candidate_router_incompatible_options(overrides, message):
    with pytest.raises(ValueError, match=message):
        HistoryPPOConfig(candidate_router_rounds=4, **overrides)


def test_candidate_router_supports_merged_snapshots():
    config = HistoryPPOConfig(candidate_router_rounds=4, batch_snapshot_policies=True)
    assert config.batch_snapshot_policies


def test_candidate_loop_steps_resume_override():
    overrides = parse_resume_overrides(["candidate-loop-steps=2:1,4:3",
                                        "candidate-router-triton=true"])
    assert overrides == {"candidate_loop_steps": "2:1,4:3", "candidate_router_triton": True}
    saved = asdict(HistoryPPOConfig(candidate_router_rounds=4, candidate_share_rounds=True))
    resumed = HistoryPPOConfig.from_payload(saved, **overrides)
    assert resumed.candidate_loop_steps == "2:1,4:3" and resumed.candidate_router_triton is True
    saved["candidate_share_rounds"] = False
    with pytest.raises(ValueError, match="candidate_share_rounds"):
        HistoryPPOConfig.from_payload(saved, **overrides)


@pytest.mark.parametrize("flag, value", [
    ("candidate_router_rounds", "4"), ("candidate_router_width", "384"),
    ("candidate_router_heads", "12"), ("candidate_router_slots", "6"),
    ("candidate_share_rounds", "true"),
])
def test_candidate_router_architecture_not_resume_overridable(flag, value):
    assert flag not in RESUME_OVERRIDES
    with pytest.raises(ValueError):
        parse_resume_overrides([f"{flag}={value}"])


def test_checkpoint_config_with_retired_rollout_options_loads():
    # Checkpoints saved before the non-paged Triton cache and the CUDA-graph
    # paths were removed (Dec 7, 2026) carry their fields; off, they are dropped.
    from train.history_config import RETIRED_SETTINGS, RETIRED_SWITCHES

    stored = asdict(HistoryPPOConfig(rollout_kv_cache=True, rollout_paged_cache=True))
    old = dict(stored, rollout_private_graphs=False, rollout_decision_graphs=False,
               rollout_triton_cache=False, rollout_graph_budget_mb=512,
               rollout_graph_policy_budget_mb=128, rollout_triton_min_batch=4)
    assert set(old) - set(stored) == set(RETIRED_SWITCHES) | set(RETIRED_SETTINGS)
    assert HistoryPPOConfig.from_payload(old, updates=9) == HistoryPPOConfig.from_payload(
        stored, updates=9)
    for key in RETIRED_SWITCHES:
        with pytest.raises(ValueError, match=key):
            HistoryPPOConfig.from_payload(dict(old, **{key: True}))
