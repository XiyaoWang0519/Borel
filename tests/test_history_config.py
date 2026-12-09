"""Run preparation uses history configuration without loading the training runtime."""
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from train.history_config import (HistoryPPOConfig, RESUME_OVERRIDES, build_parser,
                                  config_from_args, parse_resume_overrides)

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
            parse_resume_overrides,
        )
        config = config_from_args(build_parser().parse_args([
            '--output', 'kit', '--width', '32', '--wild-usage', 'minimal',
            '--rollout-kv-cache', '--rollout-paged-cache',
            '--rollout-trim-cuda-cache', 'auto',
        ]))
        assert asdict(config)['width'] == 32
        assert config.wild_usage == 'minimal'
        assert config.rollout_paged_cache and config.rollout_trim_cuda_cache is None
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
                 "parse_resume_overrides", "build_parser",
                 "optional_bool", "config_from_args"):
        assert getattr(history_ppo, name) is getattr(history_config, name)


def test_policy_configuration_is_materialized_on_request():
    from train.history_model import HistoryPolicyConfig

    config = HistoryPPOConfig(width=32, layers=1, heads=2, max_rounds=12, response_mode="none")
    assert config.policy_config() == HistoryPolicyConfig(
        width=32, layers=1, heads=2, max_rounds=12, response_mode="none")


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
    assert defaults.candidate_router_triton is False

    config = config_from_args(build_parser().parse_args([
        "--output", "kit", "--candidate-router-rounds", "4",
        "--candidate-router-width", "384", "--candidate-router-heads", "12",
        "--candidate-router-slots", "6", "--candidate-router-triton",
    ]))
    assert config == HistoryPPOConfig(
        candidate_router_rounds=4, candidate_router_width=384,
        candidate_router_heads=12, candidate_router_slots=6,
        candidate_router_triton=True)


def test_candidate_router_policy_config_forwarding(monkeypatch):
    from train import history_model

    # Inspect the architecture constructor arguments without building the model.
    monkeypatch.setattr(history_model, "HistoryPolicyConfig", lambda **kwargs: kwargs)
    config = HistoryPPOConfig(candidate_router_rounds=4, candidate_router_width=384,
                              candidate_router_heads=12, candidate_router_slots=6)
    kwargs = config.policy_config()
    router_fields = {
        "candidate_router_rounds": 4, "candidate_router_width": 384,
        "candidate_router_heads": 12, "candidate_router_slots": 6,
    }
    assert {key: kwargs[key] for key in router_fields} == router_fields
    assert "candidate_router_triton" not in kwargs
    assert not router_fields.keys() & HistoryPPOConfig().policy_config().keys()


@pytest.mark.parametrize("overrides, message", [
    ({"candidate_router_rounds": -1}, "candidate_router_rounds"),
    ({"candidate_router_width": 0}, "candidate_router_width"),
    ({"candidate_router_heads": 0}, "candidate_router_heads"),
    ({"candidate_router_slots": 0}, "candidate_router_slots"),
    ({"candidate_router_width": 257}, "divisible"),
    ({"candidate_router_triton": True}, "candidate_router_triton"),
])
def test_candidate_router_config_validation(overrides, message):
    with pytest.raises(ValueError, match=message):
        HistoryPPOConfig(**overrides)


@pytest.mark.parametrize("overrides, message", [
    ({"candidate_context": True}, "candidate_router replaces candidate_context"),
    ({"factor_scorer_input": True}, "factor_scorer_input applies only"),
])
def test_candidate_router_incompatible_options(overrides, message):
    with pytest.raises(ValueError, match=message):
        HistoryPPOConfig(candidate_router_rounds=4, **overrides)


def test_candidate_router_supports_merged_snapshots():
    config = HistoryPPOConfig(candidate_router_rounds=4, batch_snapshot_policies=True)
    assert config.batch_snapshot_policies


@pytest.mark.parametrize("flag, value", [
    ("candidate_router_rounds", "4"), ("candidate_router_width", "384"),
    ("candidate_router_heads", "12"), ("candidate_router_slots", "6"),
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


def test_removed_options_load_at_their_old_default_and_refuse_anything_else():
    # Options removed on Dec 9, 2026: stored configs carry them at the old
    # default, which loads; any other value names the option and is refused.
    from train.history_config import RETIRED_OPTIONS
    from train.history_model import RETIRED_POLICY_KEYS, HistoryPolicyConfig, config_record

    stored = asdict(HistoryPPOConfig(updates=3))
    old = dict(stored, **{key: allowed[0] for key, allowed in RETIRED_OPTIONS.items()})
    assert HistoryPPOConfig.from_payload(old) == HistoryPPOConfig(updates=3)
    assert HistoryPPOConfig.from_payload(dict(old, rollout_device="cuda")).updates == 3
    for key, value in [("window", 8), ("habit_pack", "lead_single"), ("private_qk_norm", "qk"),
                       ("private_fusion", "split"), ("candidate_share_rounds", True),
                       ("candidate_loop_steps", "2:1"), ("rollout_temperature", 1.5),
                       ("rollout_epsilon", 0.05), ("lr_final", 1e-5), ("lr_decay_updates", 10),
                       ("init_checkpoint", "x.pt"), ("batch_snapshot_policies_schedule", "1:on"),
                       ("rollout_device", "cpu"), ("obs_mask_warmup_updates", 5),
                       ("normalize_advantages", False)]:
        with pytest.raises(ValueError, match=key):
            HistoryPPOConfig.from_payload(dict(old, **{key: value}))

    record = dict(config_record(HistoryPolicyConfig(width=16, layers=1, heads=2)),
                  **RETIRED_POLICY_KEYS)
    assert HistoryPolicyConfig.from_record(record) == HistoryPolicyConfig(width=16, layers=1,
                                                                          heads=2)
    for key, value in [("style_input", True), ("private_qk_norm", "qk"),
                       ("private_fusion", "split"), ("candidate_share_rounds", True)]:
        with pytest.raises(ValueError, match=key):
            HistoryPolicyConfig.from_record(dict(record, **{key: value}))
    with pytest.raises(ValueError, match="window"):
        HistoryPolicyConfig.from_record(dict(record, window=8))
    with pytest.raises(ValueError, match="response_mode"):
        HistoryPolicyConfig.from_record(dict(record, response_mode="explicit"))


def test_obs_mask_warmup_flag_is_accepted_at_zero_only():
    parser = build_parser()
    args = parser.parse_args(["--output", "kit", "--obs-mask-warmup-updates", "0"])
    assert config_from_args(args) == HistoryPPOConfig()
    with pytest.raises(SystemExit):
        parser.parse_args(["--output", "kit", "--obs-mask-warmup-updates", "5"])


STORED_CHECKPOINTS = (
    ".work/release-issue15/u195450.slim.pt",
    ".work/velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt",
    ".work/h2h-tiers-2026-12-08/hf/*/slim/*.slim.pt",
    ".work/crossplay-runpod-2026-11-27/ckpt/large-u35588-slim.pt",
)


def test_stored_checkpoint_configs_rebuild():
    """Every stored config and model_config of the kept checkpoints rebuilds on
    this tree (local evidence under .work/; absent files are skipped)."""
    from train.ckpt import load_cpu
    from train.history_model import HistoryPolicyConfig

    paths = sorted({path for pattern in STORED_CHECKPOINTS for path in ROOT.glob(pattern)})
    if not paths:
        pytest.skip("no stored checkpoints under .work/")
    for path in paths:
        payload = load_cpu(path)
        HistoryPolicyConfig.from_record(payload["model_config"])
        if "config" in payload:
            HistoryPPOConfig.from_payload(payload["config"])
