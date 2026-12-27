"""Run preparation uses history configuration without loading the training runtime."""
from dataclasses import asdict
import inspect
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


def test_cli_help_renders_literal_percentages():
    from train.history_ddp import build_parser as distributed_parser

    for parser in (build_parser(), distributed_parser()):
        help_text = " ".join(parser.format_help().split())
        assert "20% of device memory" in help_text
        assert "--resume-set" in help_text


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


@pytest.mark.parametrize("item", ["width=32", "lr=0.1"])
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
    from train import history_policy_config

    # Inspect the architecture constructor arguments without building the model.
    monkeypatch.setattr(history_policy_config, "HistoryPolicyConfig", lambda **kwargs: kwargs)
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


# ---- single definition per option (Dec 9, 2026) -------------------------------------
# The parser, the resume keys and policy_config are generated from the field
# declarations; these tests pin what they generated before the rewrite.

THEOREM_FLAGS = """
    --seed 2026120702 --width 256 --layers 6 --heads 8 --max-rounds 16
    --response-mode auxiliary --response-coef 0.1
    --aux-heads next,belief,outcome,lead --aux-coef 0.1 --aux-warmup-updates 0
    --private-decoder-layers 3 --private-query-slots 4
    --round-summary-tokens 4 --round-summary-layers 2
    --private-obs-mode full --obs-mask-warmup-updates 0
    --private-hidden 1024 --private-layers 3 --trunk-hidden 2048
    --private-rank-layers 6 --private-rank-width 256 --private-rank-heads 8 --candidate-rank-readout
    --action-width 384 --fusion-width 1024 --critic-width 2048 --critic-layers 4
    --negative-slope 0.01 --hidden-norm --candidate-afterstate --critic-seat-identity
    --candidate-router-rounds 6 --candidate-router-width 512
    --candidate-router-heads 8 --candidate-router-slots 8
    --candidate-router-triton --learner-chosen-response
    --num-envs 128 --steps-per-update 64 --minibatch-matches 8 --microbatch-matches 4
    --num-threads 2 --torch-threads 1
    --lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2 --value-coef 1.0 --epochs 2
    --gamma 1.0 --gae-lambda 0.95 --grad-clip 10.0 --checkpoint-updates 124
    --snapshot-updates 2 --population-recent 4 --snapshot-probability 0.5 --snapshot-greedy
    --population-archive-every 32 --population-archive-size 16 --population-archive-share 0.5
    --population-archive-filter nearest_pair --population-archive-min-tv 0.05
    --population-archive-max-age-updates 40000
    --population-behavior-probe-rows 128 --population-behavior-probe-seed 20261120
    --causal-sdpa --rollout-kv-cache --rollout-paged-cache --rollout-page-span
    --rollout-batched-attention --rollout-wide-projection
    --batch-snapshot-policies --batch-snapshot-encoder
    --learner-batched-attention --learner-length-groups 2
    --rollout-triton-paged-attention --rollout-decoder-kv-cache --rollout-compact-snapshot-kv
    --rollout-snapshot-decoder-kv-cache --tf32
""".split()

THEOREM_CONFIG = dict(
    seed=2026120702, width=256, layers=6, heads=8, response_mode="auxiliary",
    aux_heads="next,belief,outcome,lead", private_decoder_layers=3, private_query_slots=4,
    round_summary_tokens=4, private_hidden=1024, private_layers=3, trunk_hidden=2048,
    private_rank_layers=6, private_rank_width=256, candidate_rank_readout=True,
    action_width=384, fusion_width=1024, critic_width=2048, critic_layers=4,
    negative_slope=0.01, hidden_norm=True, candidate_afterstate=True,
    critic_seat_identity=True, candidate_router_rounds=6, candidate_router_width=512,
    candidate_router_triton=True, learner_chosen_response=True, num_envs=128,
    minibatch_matches=8, microbatch_matches=4, num_threads=2, torch_threads=1, lr=0.00015,
    critic_lr=0.0003, entropy=0.03, checkpoint_updates=124, snapshot_greedy=True,
    population_archive_every=32, population_archive_filter="nearest_pair",
    population_archive_max_age_updates=40000, population_behavior_probe_seed=20261120,
    causal_sdpa=True, rollout_kv_cache=True, rollout_paged_cache=True, rollout_page_span=True,
    rollout_batched_attention=True, rollout_wide_projection=True,
    batch_snapshot_policies=True, batch_snapshot_encoder=True,
    learner_batched_attention=True, learner_length_groups=2,
    rollout_triton_paged_attention=True, rollout_decoder_kv_cache=True,
    rollout_compact_snapshot_kv=True, rollout_snapshot_decoder_kv_cache=True, tf32=True)

THEOREM_RECORD = dict(
    width=256, layers=6, heads=8, max_rounds=16, window=0, action_width=384,
    fusion_width=1024, critic_width=2048, critic_layers=4, obs_dim=1849, act_dim=154,
    response_mode="auxiliary", aux_heads="next,belief,outcome,lead",
    private_decoder_layers=3, private_query_slots=4, private_hidden=1024, private_layers=3,
    trunk_hidden=2048, negative_slope=0.01, hidden_norm=True, candidate_afterstate=True,
    critic_seat_identity=True, candidate_router_rounds=6, candidate_router_width=512,
    candidate_router_heads=8, candidate_router_slots=8, round_summary_tokens=4,
    round_summary_layers=2, private_rank_layers=6, private_rank_width=256,
    private_rank_heads=8, candidate_rank_readout=True)

RESUME_KEYS = {
    "aux_coef", "aux_heads", "aux_warmup_updates", "batch_snapshot_encoder",
    "batch_snapshot_policies", "candidate_router_triton", "checkpoint_updates",
    "ddp_global_minibatch", "factor_scorer_input", "fused_adam", "learner_chosen_response",
    "learner_cuda_graphs", "learner_length_groups", "microbatch_candidates", "balance_candidates",
    "microbatch_matches", "minibatch_matches", "negative_slope",
    "num_envs", "num_threads", "population_archive_every", "population_archive_filter",
    "population_archive_max_age_updates", "population_archive_min_tv",
    "population_archive_share", "population_archive_size", "population_behavior_probe_rows",
    "population_behavior_probe_seed", "population_recent", "profile_collection",
    "profile_collection_warmup", "profile_learn", "rollout_compact_snapshot_kv",
    "rollout_decoder_kv_cache", "rollout_grouped_router", "rollout_joint_learner",
    "rollout_page_span", "rollout_paged_cache",
    "rollout_prefill_learner_cache", "rollout_snapshot_decoder_kv_cache",
    "rollout_trim_cuda_cache", "rollout_triton_paged_attention", "snapshot_greedy",
    "gae_lambda", "snapshot_probability", "snapshot_updates", "tf32", "torch_threads", "wild_usage"}
# Borel 2 options (December 2026, quiet: stored only when changed from the default).
BOREL2_RESUME_KEYS = {"compile_learner", "fused_layer_norm",
                      "actor_epochs", "critic_epochs", "rollout_async_env", "rollout_lanes",
                      "can_beat_candidates", "branch_points", "branch_candidates",
                      "branch_confident_share", "branch_coef", "branch_warmup_updates",
                      "entropy_floor", "entropy_clear_low", "entropy_clear_high",
                      "entropy_tighten_start", "entropy_tighten_end", "entropy_relax_period",
                      "entropy_relax_share", "solo_learner_share", "critic_calibration",
                      "learner_parallel_norm", "grid_review_four_warps", "rollout_grouped_graph",
                      "rollout_rank_graph", "rollout_append_graph", "rollout_grouped_tiles",
                      "rollout_short_graph", "rollout_fused_readout",
                      "rollout_fused_residual", "rollout_live_norm",
                      "grid_review_shared", "rollout_adaptive_trim", "rollout_host_bytes",
                      "rollout_decoder_graph", "rollout_compact_context", "rollout_router_columns",
                      "rollout_summary_graph",
                      "rollout_summary_pages", "rollout_early_ranks", "rollout_reserve_slots",
                      "learner_review_partials", "checkpoint_copy", "checkpoint_overlap",
                      "candidate_tiled_feedback", "candidate_split_report",
                      "learner_candidate_partials", "learner_head_grad", "learner_head_stats",
                      "learner_small_attention", "learner_candidate_gate", "learner_hidden_grad",
                      "learner_hidden_forward",
                      "learner_grid_init_partials", "ddp_fused_local_sum", "learner_prefetch",
                      "learner_adam_graph", "learner_clip_graph", "ddp_shared_adam", "ddp_shared_router",
                      "ddp_coordinated_trim", "ddp_overlap_router", "ddp_shared_snapshots", "microbatch_adaptive",
                      "learner_reuse_labels", "amp_bf16", "fast_masked_attention", "fp8_ffn"}


@pytest.mark.parametrize("tf32", [False, True])
def test_grouped_router_requires_merged_triton(tf32):
    flags = dict(THEOREM_CONFIG, rollout_grouped_router=True, tf32=tf32)
    assert HistoryPPOConfig(**flags).rollout_grouped_router
    assert not HistoryPPOConfig(**THEOREM_CONFIG).rollout_grouped_router
    for key in ("candidate_router_triton", "batch_snapshot_policies"):
        with pytest.raises(ValueError, match="rollout_grouped_router"):
            HistoryPPOConfig(**{**flags, "batch_snapshot_encoder": False,
                                "rollout_compact_snapshot_kv": False, key: False})


def test_compact_context_requires_the_public_page_layout():
    options = dict(THEOREM_CONFIG, tf32=False, max_rounds=16, rollout_compact_context=True)
    assert HistoryPPOConfig(**options).rollout_compact_context
    for patch in (dict(rollout_triton_paged_attention=False), dict(round_summary_tokens=8),
                  dict(max_rounds=8)):
        with pytest.raises(ValueError, match="rollout_compact_context"):
            HistoryPPOConfig(**{**options, **patch})


def test_live_recipe_parses_to_the_same_run_and_architecture():
    from train import history_ddp
    from train.history_model import config_record

    for parser in (build_parser(), history_ddp.build_parser()):
        config = config_from_args(parser.parse_args(["--output", "x"] + THEOREM_FLAGS))
        assert config == HistoryPPOConfig(**THEOREM_CONFIG)
        assert config_record(config.policy_config()) == THEOREM_RECORD
    args = history_ddp.build_parser().parse_args(
        ["--output", "x", "--ddp-global-minibatch", "--ddp-backend", "ipc"] + THEOREM_FLAGS)
    assert config_from_args(args) == HistoryPPOConfig(**THEOREM_CONFIG, ddp_global_minibatch=True)


def test_parser_resume_keys_and_policy_fields_follow_the_declarations():
    from dataclasses import fields
    from train import history_ddp
    from train.history_model import HistoryPolicyConfig

    assert RESUME_OVERRIDES == RESUME_KEYS | BOREL2_RESUME_KEYS
    base = {a.dest: a for a in build_parser()._actions}
    ddp = {a.dest: a for a in history_ddp.build_parser()._actions}
    for f in fields(HistoryPPOConfig):
        action = base.get(f.name) or ddp[f.name]
        assert (f.name in base) == (f.name != "ddp_global_minibatch")
        assert action.option_strings == ["--" + f.name.replace("_", "-")]
        assert action.default == f.default, f.name
        assert action.nargs == (0 if f.type == "bool" else None), f.name
    policy = HistoryPolicyConfig.__dataclass_fields__
    passed = {f.name for f in fields(HistoryPPOConfig) if f.metadata["policy"]}
    assert passed <= set(policy)
    assert set(policy) - passed == {"window", "obs_dim", "act_dim"}
    # Gated fields reach the policy only while their switch is on.
    off = HistoryPPOConfig(candidate_router_width=384, private_rank_width=96,
                           private_rank_heads=4).policy_config()
    assert (off.candidate_router_width, off.private_rank_width) == (256, 192)


@pytest.mark.parametrize("item, value", [
    ("num_envs=4", 4), ("snapshot_probability=0.25", 0.25), ("wild_usage=minimal", "minimal"),
    ("tf32=1", True), ("snapshot_greedy=False", False), ("rollout_trim_cuda_cache=AUTO", None),
    ("rollout_trim_cuda_cache=0", False), ("aux_heads=next,lead", "next,lead"),
])
def test_resume_values_are_typed_by_their_field(item, value):
    key = item.partition("=")[0]
    parsed = parse_resume_overrides([item])[key]
    assert parsed == value and type(parsed) is type(value)


@pytest.mark.parametrize("item", ["tf32=yes", "rollout_trim_cuda_cache=maybe",
                                  "num_envs=many", "snapshot_probability=half"])
def test_resume_values_of_the_wrong_type_are_refused(item):
    with pytest.raises(ValueError):
        parse_resume_overrides([item])


def test_config_record_omits_switched_off_groups():
    from train.history_model import HistoryPolicyConfig, config_record

    always = {"width", "layers", "heads", "max_rounds", "window", "action_width",
              "fusion_width", "critic_width", "critic_layers", "obs_dim", "act_dim",
              "response_mode"}
    assert set(config_record(HistoryPolicyConfig())) == always
    # A sub-option of a switched-off group is dropped with its switch.
    for extra in (dict(candidate_router_width=384), dict(round_summary_layers=3),
                  dict(private_rank_width=96, private_rank_heads=4)):
        assert set(config_record(HistoryPolicyConfig(**extra))) == always
    # The private MLP trio is kept whole as soon as one member differs.
    assert set(config_record(HistoryPolicyConfig(private_layers=3))) == always | {
        "private_hidden", "private_layers", "trunk_hidden"}
    assert config_record(HistoryPolicyConfig(aux_heads="lead,next"))["aux_heads"] == "next,lead"


def test_configuration_name_copies_match_their_owners():
    from train import history_aux, history_config, history_decoder, history_population

    assert history_config._AUX_HEADS is history_aux.AUX_HEADS
    assert history_config._PRIVATE_OBS_MODES is history_decoder.PRIVATE_OBS_MODES
    assert history_config._ARCHIVE_FILTERS is history_population.ARCHIVE_FILTERS
    defaults = HistoryPPOConfig()
    assert defaults.population_behavior_probe_rows == history_population.DEFAULT_BEHAVIOR_PROBE_ROWS
    assert defaults.population_behavior_probe_seed == history_population.DEFAULT_BEHAVIOR_PROBE_SEED


def test_collector_settings_cover_only_static_arguments():
    from train.history_rollout import HistoryCollector

    params = inspect.signature(HistoryCollector).parameters
    supplied_at_runtime = {
        "env", "actor", "store", "buffer", "generator", "device", "seat_policy",
        "resolve_policy", "assignment_log", "identity_update", "profile",
    }
    diagnostics = {"record_choices", "reuse_cache_lengths"}
    settings = HistoryPPOConfig().collector_options()
    assert settings.keys() == set(params) - supplied_at_runtime - diagnostics
    assert settings == {k: params[k].default for k in settings}
    changed = HistoryPPOConfig(rollout_kv_cache=True, batch_snapshot_policies=True,
                               rollout_host_bytes=True, tribute_policy="learned")
    assert changed.collector_options() == {
        **settings, "kv_cache": True, "batch_snapshot_policies": True,
        "host_bytes": True, "tribute_policy": "learned",
    }


def test_epoch_resume_cli_and_lineage(tmp_path):
    from tests.helpers import small_trainer
    from train.history_config import resume_overrides_from_args
    from train.history_ppo import HistoryTrainer

    old = HistoryTrainer(small_trainer(epochs=2), tmp_path / "old")
    assert {"actor_epochs", "critic_epochs"}.isdisjoint(old.payload()["config"])

    def resume(path, name, *options):
        args = build_parser().parse_args(["--output", str(tmp_path / name), "--resume", str(path),
                                          "--updates", "2", *options])
        return HistoryTrainer(config_from_args(args), args.output, resume=args.resume,
                              resume_overrides=resume_overrides_from_args(args))

    path = old.save()
    changed = resume(path, "changed", "--actor-epochs", "1", "--critic-epochs", "2")
    assert changed.config_changes == [dict(at_update=0, changes={
        "actor_epochs": [0, 1], "critic_epochs": [0, 2]})]
    again = resume(changed.save(), "again")
    assert (again.config.actor_epochs, again.config.critic_epochs) == (1, 2)
    assert again.config_changes == changed.config_changes
    original = resume(path, "original")
    assert (original.config.actor_epochs, original.config.critic_epochs) == (0, 0)
    assert not original.config_changes
    reset = resume(changed.save(), "reset", "--actor-epochs", "0")
    assert reset.config_changes[-1]["changes"] == {"actor_epochs": [1, 0]}


def test_resume_recipe_changes_reach_rollout_and_persist(tmp_path):
    from tests.helpers import small_trainer
    from train.history_config import resume_overrides_from_args
    from train.history_ppo import HistoryTrainer

    def resume(path, name, *options):
        args = build_parser().parse_args(["--output", str(tmp_path / name), "--resume", str(path),
                                          "--updates", "2", *options])
        return HistoryTrainer(config_from_args(args), args.output, resume=args.resume,
                              resume_overrides=resume_overrides_from_args(args))

    old = HistoryTrainer(small_trainer(), tmp_path / "old")
    old.population.snapshot(0)
    path = old.save()
    original = resume(path, "original")
    changed = resume(path, "changed", "--snapshot-probability", "0.25", "--gae-lambda", "0.90")
    assert original.population.probability == .5 and original.config.gae_lambda == .95
    assert changed.config.snapshot_probability == changed.population.probability == .25
    assert changed.config.gae_lambda == .9
    assert changed.config_changes == [dict(at_update=0, changes={
        "snapshot_probability": [.5, .25], "gae_lambda": [.95, .9]})]

    def learner_seats(trainer):
        return sum((trainer.collector.assignment(0, i) == 0).sum() for i in range(256))

    assert learner_seats(changed) > learner_seats(original)
    again = resume(changed.save(), "again")
    assert again.population.probability == .25 and again.config.gae_lambda == .9
    assert again.config_changes == changed.config_changes


@pytest.mark.parametrize("key", ["gae_lambda", "snapshot_probability"])
def test_resume_recipe_bounds(key):
    for value in (-.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            HistoryPPOConfig.from_payload({}, **{key: value})
