"""Explicit FP32/TF32 precision switch (``--tf32``): default off, recorded in the
config, checkpoint, manifest and metrics, switchable on resume, fail-closed against
``NVIDIA_TF32_OVERRIDE``, and identical on every data-parallel rank."""
import json

import pytest
import torch

from train.history_config import (HistoryPPOConfig, RESUME_OVERRIDES, build_parser,
                                  config_from_args, parse_resume_overrides)
from train.history_ppo import HistoryTrainer
from train.history_transfers import (TF32_OVERRIDE_ENV, configure_float32_precision,
                                     float32_precision_record, runtime_settings)


@pytest.fixture(autouse=True)
def restore_precision(monkeypatch):
    """The switch is process-global; leave the next test in this worker untouched."""
    monkeypatch.delenv(TF32_OVERRIDE_ENV, raising=False)
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
              torch.get_float32_matmul_precision())
    yield
    torch.backends.cuda.matmul.allow_tf32 = before[0]
    torch.backends.cudnn.allow_tf32 = before[1]
    torch.set_float32_matmul_precision(before[2])


def small_config(**overrides) -> HistoryPPOConfig:
    values = dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90, seed=3,
                  updates=1, epochs=1, minibatch_matches=2)
    values.update(overrides)
    return HistoryPPOConfig(**values)


def test_default_off_cli_flag_and_resume_key():
    assert HistoryPPOConfig().tf32 is False
    parser = build_parser()
    assert config_from_args(parser.parse_args(["--output", "x"])).tf32 is False
    assert config_from_args(parser.parse_args(["--output", "x", "--tf32"])).tf32 is True
    assert "tf32" in RESUME_OVERRIDES
    assert parse_resume_overrides(["tf32=true"]) == {"tf32": True}
    assert parse_resume_overrides(["tf32=0"]) == {"tf32": False}
    # Old checkpoints carry no tf32 key: they resume as IEEE FP32.
    assert HistoryPPOConfig.from_payload({"width": 32}).tf32 is False


@pytest.mark.parametrize("tf32", [False, True])
def test_configure_sets_all_three_switches(tf32):
    # Start from the opposite state so every switch must be written.
    torch.backends.cuda.matmul.allow_tf32 = not tf32
    torch.backends.cudnn.allow_tf32 = not tf32
    torch.set_float32_matmul_precision("highest" if tf32 else "high")
    record = configure_float32_precision(tf32)
    assert torch.backends.cuda.matmul.allow_tf32 is tf32
    assert torch.backends.cudnn.allow_tf32 is tf32
    assert torch.get_float32_matmul_precision() == ("high" if tf32 else "highest")
    assert record == dict(requested=tf32, effective="tf32" if tf32 else "ieee",
                          tf32_matmul=tf32, tf32_cudnn=tf32,
                          float32_matmul_precision="high" if tf32 else "highest",
                          nvidia_tf32_override=None)
    # TF32 is a CUDA Tensor Core mode: CPU math is IEEE either way.
    assert float32_precision_record(tf32, "cpu")["effective"] == "ieee"
    assert runtime_settings("cpu")["float32_precision"] == "ieee"
    assert runtime_settings("cuda")["float32_precision"] == ("tf32" if tf32 else "ieee")


@pytest.mark.parametrize("override, tf32", [("0", True), ("1", False), ("2", False)])
def test_environment_conflict_fails_closed(monkeypatch, override, tf32):
    monkeypatch.setenv(TF32_OVERRIDE_ENV, override)
    torch.backends.cuda.matmul.allow_tf32 = False
    with pytest.raises(RuntimeError, match=TF32_OVERRIDE_ENV):
        configure_float32_precision(tf32)
    # Nothing was switched before refusing.
    assert torch.backends.cuda.matmul.allow_tf32 is False


@pytest.mark.parametrize("override, tf32, effective", [
    ("0", False, "ieee"), ("1", True, "tf32"), (" ", False, "ieee"), ("", True, "tf32")])
def test_environment_agreeing_with_flag_is_recorded(monkeypatch, override, tf32, effective):
    monkeypatch.setenv(TF32_OVERRIDE_ENV, override)
    record = configure_float32_precision(tf32)
    assert record["nvidia_tf32_override"] == (override.strip() or None)
    assert float32_precision_record(tf32, "cuda")["effective"] == effective


def test_override_zero_reports_ieee_even_if_flags_were_flipped(monkeypatch):
    """An in-process flip after configuration cannot hide the environment's veto."""
    monkeypatch.setenv(TF32_OVERRIDE_ENV, "0")
    configure_float32_precision(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert float32_precision_record(None, "cuda")["effective"] == "ieee"


def test_trainer_records_precision_and_resume_switch(tmp_path, capsys):
    trainer = HistoryTrainer(small_config(tf32=True, torch_threads=1), tmp_path / "run")
    assert torch.backends.cuda.matmul.allow_tf32 is True
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()
               if line.startswith('{"float32_precision"')]
    assert printed and printed[0]["float32_precision"]["requested"] is True
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["config"]["tf32"] is True
    record = manifest["float32_precision"]
    assert record["requested"] is True and record["tf32_matmul"] is True
    assert record["float32_matmul_precision"] == "high"
    # CPU learner and rollout: requested, but nothing runs on Tensor Cores.
    assert record["effective"] == "ieee" and record["rollout_effective"] == "ieee"
    assert manifest["inference"]["tf32_matmul"] is True
    line = trainer.update()
    assert line["float32_precision"] == "ieee"
    path = trainer.save()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["config"]["tf32"] is True
    assert payload["float32_precision"]["requested"] is True

    # Resume keeps the stored flag ...
    kept = HistoryTrainer(small_config(updates=2), tmp_path / "run", resume=path)
    assert kept.config.tf32 is True and torch.backends.cuda.matmul.allow_tf32 is True
    # ... and an explicit override switches it, recorded in the lineage.
    switched = HistoryTrainer(small_config(updates=2), tmp_path / "run", resume=path,
                              resume_overrides={"tf32": False})
    assert switched.config.tf32 is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"
    assert switched.config_changes[-1]["changes"]["tf32"] == [True, False]
    assert switched.payload()["float32_precision"]["requested"] is False


def test_trainer_refuses_conflicting_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(TF32_OVERRIDE_ENV, "0")
    with pytest.raises(RuntimeError, match="--tf32 is on"):
        HistoryTrainer(small_config(tf32=True), tmp_path / "bad")
    # The default (IEEE FP32) agrees with the cluster's NVIDIA_TF32_OVERRIDE=0.
    trainer = HistoryTrainer(small_config(), tmp_path / "ok")
    assert trainer.float32_precision["effective"] == "ieee"
    assert trainer.float32_precision["nvidia_tf32_override"] == "0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA TF32 acceptance")
def test_cuda_trainer_effective_tf32(tmp_path):
    trainer = HistoryTrainer(small_config(tf32=True), tmp_path / "cuda", device="cuda")
    assert trainer.float32_precision["effective"] == "tf32"
    assert trainer.update()["float32_precision"] == "tf32"
    off = HistoryTrainer(small_config(), tmp_path / "cuda-off", device="cuda")
    assert off.float32_precision["effective"] == "ieee"
    if torch.cuda.get_device_capability() >= (8, 0):
        # Ampere and later: TF32 rounds the inputs to 10 mantissa bits.
        generator = torch.Generator(device="cuda").manual_seed(0)
        a = torch.randn(512, 512, device="cuda", generator=generator)
        b = torch.randn(512, 512, device="cuda", generator=generator)
        exact = (a.double() @ b.double()).float()
        configure_float32_precision(False)
        ieee = (a @ b - exact).abs().max().item()
        configure_float32_precision(True)
        tf32 = (a @ b - exact).abs().max().item()
        assert tf32 > 10 * ieee


def test_check_policy_stats_counts_flips_ties_and_tv():
    import numpy as np
    from bench.tf32_check import _policy_stats

    log = np.log
    # Decision 0: clear flip; 1: near tie flip; 2: identical; 3: single candidate.
    fp32 = log(np.array([0.7, 0.3, 0.5, 0.5 - 1e-6, 0.2, 0.8, 1.0]))
    tf32 = log(np.array([0.3, 0.7, 0.5 - 1e-6, 0.5, 0.2, 0.8, 1.0]))
    stats = _policy_stats(fp32, tf32, np.array([0, 2, 4, 6, 7]), tie_gap=1e-3)
    assert stats["single_candidate"] == 1
    overall = stats["all"]
    assert overall["decisions"] == 3 and overall["flips"] == 2
    assert overall["flips_clear_gap"] == 1
    assert overall["tv_max"] == pytest.approx(0.4)
    assert stats["by_candidates"]["2-4"]["decisions"] == 3
    assert stats["by_candidates"]["5-16"] == {"decisions": 0}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_check_script_runs_on_router_decoder_checkpoint(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA TF32 check")
    from bench import tf32_check

    config = small_config(steps_per_update=120, private_decoder_layers=2,
                          private_query_slots=2, candidate_router_rounds=2,
                          candidate_router_width=32, candidate_router_heads=4,
                          candidate_router_slots=4, response_mode="auxiliary",
                          aux_heads="next,lead", rollout_kv_cache=True,
                          rollout_paged_cache=True, rollout_decoder_kv_cache=True,
                          batch_snapshot_policies=True, snapshot_updates=1, torch_threads=1)
    trainer = HistoryTrainer(config, tmp_path / "run", device=device)
    trainer.update()
    path = trainer.save()
    result = tf32_check.run(str(path), device, str(tmp_path / "scratch"), num_envs=4,
                            steps=120, grad_minibatches=2, tie_gap=1e-3,
                            allow_source_change=False, allow_engine_change=False)
    assert result["decisions"] > 0 and len(result["gradients"]) == 2
    assert result["float32_precision"]["tf32"]["tf32_matmul"] is True
    assert result["float32_precision"]["fp32"]["float32_matmul_precision"] == "highest"
    # The checker leaves the process in IEEE FP32.
    assert torch.backends.cuda.matmul.allow_tf32 is False
    for record in result["gradients"]:
        assert record["fp32_repeat"]["relative_l2"] == 0.0 or device == "cuda"
        assert "total" in record["tf32"] and record["tf32"]["total"]["norm"] > 0
    if device == "cpu":
        # TF32 is CUDA-only: on CPU both arms are the same IEEE computation.
        assert result["policy"]["all"]["flips"] == 0
        assert result["policy"]["all"]["max_abs_logp_diff"] == 0.0
        assert all(r["tf32"]["total"]["relative_l2"] == 0.0 for r in result["gradients"])
