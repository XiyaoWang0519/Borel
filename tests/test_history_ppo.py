"""STAGE_C T2 acceptance: cold-start boundary, encoder gradients, chunk carry-over,
checkpoint interruption and resume, and the CLI end to end."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from train import history_ppo
from train.ckpt import save_checkpoint
from train.history_model import load_history_checkpoint
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_rollout import HIDDEN_DIM, MatchEventStore, SequenceRolloutBuffer, compute_gae
from tests.helpers import small_trainer as small_config

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(ROOT / "train" / name for name in (
    "history_ppo.py", "history_learner.py", "history_losses.py", "history_optimizer.py",
    "history_resume.py", "history_runtime.py", "history_rollout.py", "common/buffer.py",
)) + tuple(sorted((ROOT / "train/rollout").glob("*.py")))
BANNED = ("StageBPolicy", "prune_candidates", "top_k", "reference", "load_policy",
          "train.policy", "train.model.GuandanModel")


def test_cold_start_source_boundary(tmp_path, monkeypatch):
    for path in SOURCES:
        text = path.read_text()
        for word in BANNED:
            assert word not in text, f"{path.name} mentions {word}"
    calls = []
    real = history_ppo.fresh_player

    def spy(config, seed):
        calls.append((config, seed))
        return real(config, seed)

    monkeypatch.setattr(history_ppo, "fresh_player", spy)
    trainer = HistoryTrainer(small_config(), tmp_path / "fresh")
    assert calls == [(trainer.config.policy_config(), 3)]
    manifest = json.loads((tmp_path / "fresh" / "manifest.json").read_text())
    assert manifest["init"] == "random" and manifest["teacher"] is None
    assert manifest["stage"] == "history_ppo" and manifest["token_schema"]["forced_bit"] is False
    assert len(manifest["engine_digest"]) == 64
    for name, value in history_ppo.runtime_settings(trainer.device).items():
        assert manifest["inference"][name] == value and type(manifest["inference"][name]) is type(value)
    assert manifest["inference"]["reuse_cache_lengths"] is trainer.collector.reuse_cache_lengths
    # An old-stage checkpoint is not a resume point.
    old = tmp_path / "old.pt"
    save_checkpoint(old, {"stage": "stage_b", "model_config": {}, "model": {}, "optimizer": {},
                          "config": {}, "progress": {}, "rng": {}})
    with pytest.raises(ValueError):
        HistoryTrainer(small_config(), tmp_path / "resumed", resume=old)


def test_update_reaches_history_encoder(tmp_path):
    trainer = HistoryTrainer(small_config(), tmp_path)
    before = {n: p.detach().clone() for n, p in trainer.actor.stream.named_parameters()}
    line = trainer.update()
    assert line["update_samples"] > 0
    assert line["encoder_grad_norm"] > 0
    assert line["mean_prefix"] > 0 and line["max_prefix"] >= line["mean_prefix"]
    changed = [n for n, p in trainer.actor.stream.named_parameters()
               if not torch.equal(before[n], p)]
    assert changed and len(changed) == len(before)
    for p in list(trainer.actor.parameters()) + list(trainer.critic.parameters()):
        assert torch.isfinite(p).all()


def test_update_boundary_mid_match_keeps_full_prefix(tmp_path):
    trainer = HistoryTrainer(small_config(steps_per_update=90, updates=2), tmp_path)
    line = trainer.update()
    assert line["update_samples"] > 0
    assert line["carried_rows"] > 0, "a round should still be in progress at the boundary"
    tokens_at_boundary = {key: stream.prefix for key, stream in trainer.store.streams.items()}
    assert all(0 < n for n in tokens_at_boundary.values())
    assert not any(match for _, match in tokens_at_boundary), "matches must still be in progress"
    collected = trainer.collect()
    data = trainer.buffer.compact()
    fresh = np.flatnonzero(data["version"] == 1)
    old = np.flatnonzero(data["version"] == 0)
    assert fresh.size == collected.learner_rows and old.size == line["carried_rows"]
    for row in fresh.tolist():
        key = (int(data["env"][row]), int(data["match"][row]))
        assert int(data["prefix"][row]) >= tokens_at_boundary[key]
    assert (data["prefix"][fresh] > 0).all()
    # Rows collected after the boundary recompute against the whole stream,
    # including tokens appended before the boundary.
    with torch.no_grad():
        log_prob, _ = trainer.recompute_log_probs(fresh)
    assert np.abs(log_prob.numpy() - data["logp"][fresh]).max() < 1e-5
    # Carried rows belong to rounds that end after the boundary: their reward
    # lands on the round's last row, which is a post-boundary row.
    values = trainer.refresh_values()
    trainer.buffer.finalize(values, trainer.config.gamma, trainer.config.gae_lambda)
    done = np.flatnonzero(trainer.buffer.done)
    assert done.size and (trainer.buffer.reward[~trainer.buffer.done] == 0).all()
    expected = {(int(r.env_id), int(r.match_id), int(r.round_index), team): float(r.seat_return[team])
                for r in trainer.collector.results for team in (0, 1)}
    for row in done.tolist():
        key = (int(data["env"][row]), int(data["match"][row]), int(data["round"][row]),
               int(data["seat"][row]) % 2)
        assert trainer.buffer.reward[row] == expected[key]
    completed = set(trainer.buffer.samples.tolist())
    assert completed & set(old.tolist()), "carried rows joined a completed trajectory"
    for t in trainer.buffer.trajectories:
        if t.complete and any(r in set(old.tolist()) for r in t.rows):
            assert t.rows[-1] in set(fresh.tolist())


@pytest.mark.parametrize("enable", [False, True])
def test_two_periodic_checkpoints_remain_independent(tmp_path, monkeypatch, enable):
    cfg = small_config(updates=2, snapshot_updates=1, checkpoint_copy=enable)
    trainer = HistoryTrainer(cfg, tmp_path / "first")
    trainer.update()
    calls = []
    save = torch.save

    def record(*args, **kwargs):
        calls.append(1)
        return save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", record)
    trainer.save_periodic()
    assert len(calls) == (1 if enable else 2)
    latest = trainer.output / "latest.pt"
    numbered = trainer.output / "update-000001.pt"
    assert not numbered.samefile(latest)
    saved = numbered.read_bytes()
    if enable:
        assert saved == latest.read_bytes()
    trainer.update()
    trainer.save()
    assert numbered.read_bytes() == saved
    restored = HistoryTrainer(cfg, tmp_path / "again", resume=numbered)
    assert restored.progress["updates"] == 1
    assert restored.config.checkpoint_copy == enable
    assert restored.actor_optimizer.state and restored.critic_optimizer.state
    assert restored.population.models
    restored.update()
    assert restored.progress["updates"] == 2


def test_interrupted_numbered_copy_does_not_publish_partial_bytes(tmp_path, monkeypatch):
    from train import ckpt

    original, numbered = tmp_path / "latest.pt", tmp_path / "update.pt"
    original.write_bytes(b"complete")
    numbered.write_bytes(b"previous")

    def fail(source, output, **kwargs):
        output.write(source.read(2))
        raise OSError("interrupted copy")

    monkeypatch.setattr(ckpt.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="interrupted copy"):
        ckpt.copy_checkpoint(original, numbered)
    assert original.read_bytes() == b"complete"
    assert numbered.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {original, numbered}


def test_checkpoint_interruption_and_resume(tmp_path, monkeypatch):
    output = tmp_path / "run"
    trainer = HistoryTrainer(small_config(
        updates=2, wild_usage="minimal", snapshot_updates=1, population_archive_every=1,
        population_archive_filter="nearest_pair", population_behavior_probe_rows=8,
        population_behavior_probe_seed=42), output)
    trainer.run()
    assert trainer.progress["updates"] == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["wild_usage"] == manifest["config"]["wild_usage"] == "minimal"
    assert trainer.population.behavior_probe_meta["wild_usage"] == "minimal"
    good = torch.load(output / "latest.pt", weights_only=False)
    calls = {"n": 0}
    real = torch.save

    def failing(*args, **kwargs):
        calls["n"] += 1
        raise OSError("simulated interruption during save")

    monkeypatch.setattr(torch, "save", failing)
    trainer.update()
    with pytest.raises(OSError):
        trainer.save()
    monkeypatch.setattr(torch, "save", real)
    assert calls["n"] == 1
    assert not [p for p in output.iterdir() if p.name.startswith(".latest.pt.")], \
        "no temporary file survives the failed write"
    again = torch.load(output / "latest.pt", weights_only=False)
    assert again["progress"] == good["progress"]
    assert again["progress"]["updates"] == 2
    resumed = HistoryTrainer(small_config(updates=3), output / "resumed",
                             resume=output / "latest.pt")
    assert resumed.lineage == good["lineage"]
    assert resumed.config == HistoryPPOConfig.from_payload(good["config"], updates=3)
    assert resumed.config.updates == 3 and resumed.config.seed == trainer.config.seed
    for (n, p), q in zip(resumed.actor.state_dict().items(), good["model"].values()):
        assert torch.equal(p, q), n
    assert resumed.actor_optimizer.state_dict()["state"], "optimizer moments restored"
    assert resumed.generator.get_state().equal(good["rng"]["sampler"])
    resumed.run()
    assert resumed.progress["updates"] == 3
    steps = resumed.config.num_envs * resumed.config.steps_per_update
    assert resumed.progress["decisions"] == 3 * steps == good["progress"]["decisions"] + steps
    assert resumed.progress["rounds"] >= good["progress"]["rounds"]
    for p in list(resumed.actor.parameters()) + list(resumed.critic.parameters()):
        assert torch.isfinite(p).all()
    lines = [json.loads(l) for l in (output / "resumed" / "metrics.jsonl").read_text().splitlines()]
    assert [l["update"] for l in lines] == [3]
    final = torch.load(output / "resumed" / "latest.pt", weights_only=False)
    assert final["progress"]["updates"] == 3 and final["lineage"] == good["lineage"]

    # A resume may switch wild_usage (which drops the minimal-mode behaviour
    # probe and rebuilds it under "all").
    overrides = history_ppo.parse_resume_overrides(["wild-usage=all"])
    changed = HistoryTrainer(small_config(updates=4), output / "changed",
                             resume=output / "latest.pt", resume_overrides=overrides)
    assert changed.config.wild_usage == "all"
    assert changed.config_changes[-1]["changes"]["wild_usage"] == ["minimal", "all"]
    assert changed.population.behavior_probe is None
    for _ in range(2):
        changed.update()
    assert changed.actor_optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert changed.critic_optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert changed.population.behavior_probe_meta["wild_usage"] == "all"
    changed.save()
    assert json.loads((output / "changed" / "manifest.json").read_text())["wild_usage"] == "all"


def test_resume_under_other_source_only_on_request(tmp_path):
    trainer = HistoryTrainer(small_config(updates=1), tmp_path / "run")
    trainer.run()
    good = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)

    def variant(name, **identity):
        payload = dict(good, run_identity=dict(good["run_identity"], **identity))
        save_checkpoint(tmp_path / name, payload)
        return tmp_path / name

    older = variant("older.pt", source=dict(good["run_identity"]["source"],
                                            source_sha256="old-source", revision="old"))
    with pytest.raises(ValueError, match="identity mismatch"):
        HistoryTrainer(small_config(updates=2), tmp_path / "strict", resume=older)
    # An engine mismatch is a changed dynamics source (the recorded digest alone
    # may differ across digest versions; the per-file hashes decide).
    other_engine = dict(good["run_identity"]["source"],
                        files=dict(good["run_identity"]["source"]["files"],
                                   **{"cpp/src/rules.cpp": "0" * 64}))
    for name, identity in (("engine.pt", dict(engine_digest="other-engine", source=other_engine)),
                           ("tokens.pt", dict(token_schema=99))):
        with pytest.raises(ValueError, match="identity mismatch"):
            HistoryTrainer(small_config(updates=2), tmp_path / name[:-3], resume=variant(name, **identity),
                           allow_source_change=True)
    # A changed engine resumes only on its own explicit request, never across
    # a token schema change, and the lineage records it.
    engine_variant = variant("engine2.pt", engine_digest="other-engine", source=other_engine)
    vouched = HistoryTrainer(small_config(updates=2), tmp_path / "vouched", resume=engine_variant,
                             allow_engine_change=True)
    [engine_change] = vouched.source_changes
    assert engine_change["engine_changed"] and engine_change["previous_engine_digest"] == "other-engine"
    with pytest.raises(ValueError, match="identity mismatch"):
        HistoryTrainer(small_config(updates=2), tmp_path / "tokens2",
                       resume=variant("tokens2.pt", token_schema=99), allow_engine_change=True)
    moved = HistoryTrainer(small_config(updates=2), tmp_path / "moved", resume=older,
                           allow_source_change=True)
    for p, q in zip(moved.actor.state_dict().values(), good["model"].values()):
        assert torch.equal(p, q)
    [change] = moved.source_changes
    assert change["at_update"] == 1 and change["previous_source_sha256"] == "old-source"
    assert change["engine_changed"] is False
    assert change["source_sha256"] == moved.run_identity["source"]["source_sha256"]
    manifest = json.loads((tmp_path / "moved" / "manifest.json").read_text())
    assert manifest["source_changes"] == [change]
    moved.run()
    saved = torch.load(tmp_path / "moved" / "latest.pt", weights_only=False)
    assert saved["run_identity"] == moved.run_identity and saved["source_changes"] == [change]
    # The lineage now carries the current identity: a plain resume works again.
    again = HistoryTrainer(small_config(updates=3), tmp_path / "again", resume=tmp_path / "moved" / "latest.pt")
    assert again.source_changes == [change]


def test_cli_tiny_run(tmp_path):
    output = tmp_path / "cli"
    env = dict(os.environ, PYTHONPATH="python:oracle:.")
    args = [sys.executable, "-m", "train.history_ppo", "--output", str(output), "--updates", "2",
            "--num-envs", "4", "--steps-per-update", "24", "--width", "32", "--layers", "1",
            "--seed", "1"]
    done = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["width"] == 32 and manifest["model_config"]["layers"] == 1
    assert manifest["token_schema"]["version"] == 1 and manifest["reward"]["reward"]
    lines = [json.loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    assert [l["update"] for l in lines] == [1, 2]
    for line in lines:
        assert line["decisions_per_sec"] > 0 and line["mean_prefix"] >= 0
        for key in ("policy_loss", "value_loss", "entropy", "mean_reward"):
            assert key in line
    actor, critic, payload = load_history_checkpoint(output / "latest.pt")
    assert payload["progress"]["updates"] == 2
    assert payload["progress"]["decisions"] == 2 * 4 * 24
    assert actor.config.width == 32 and payload["config"]["stage"] == "history_ppo"
    assert all(torch.isfinite(p).all() for p in actor.parameters())


def test_cli_warns_only_for_explicit_resume_mismatches(tmp_path, capsys, monkeypatch):
    base = HistoryTrainer(small_config(num_envs=4), tmp_path / "base")
    checkpoint = base.save(tmp_path / "resume.pt")
    # Exercise the real CLI through restore. The runner normally replaces these handlers.
    monkeypatch.setattr(history_ppo.signal, "signal", lambda *args: None)
    monkeypatch.setattr(history_ppo, "run_profiled", lambda trainer: None)
    output = tmp_path / "resumed"
    code = history_ppo.main(["--output", str(output), "--resume", str(checkpoint),
                             "--num-envs=16", "--seed", "3", "--width", "64", "--tf32",
                             "--resume-set", "checkpoint_updates=9", "--updates", "2"])
    assert code == 0
    err = capsys.readouterr().err
    # Even an explicitly requested CLI default (16) can conflict with the checkpoint.
    assert "--num-envs=16" in err and "effective=4" in err and "--resume-set num_envs=16" in err
    assert "--width=64" in err and "effective=32" in err and "--resume-set width" not in err
    assert "--tf32" in err and "--resume-set tf32=true" in err
    assert all(flag not in err for flag in ("--seed", "--updates", "--checkpoint-updates", "--layers"))
    config = json.loads((output / "manifest.json").read_text())["config"]
    assert config["num_envs"] == 4 and config["checkpoint_updates"] == 9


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


def test_metrics_and_manifest_record_schema(tmp_path):
    trainer = HistoryTrainer(small_config(torch_threads=1, steps_per_update=192), tmp_path)
    line = trainer.update()
    assert list(line) == """
        update decisions rounds matches step_decisions step_learner_rows step_rounds
        step_matches round_gain decisions_per_sec collect_seconds learn_seconds
        learn_decisions_per_sec learn_exposures_per_sec learner_collect_decisions_per_sec
        mean_prefix max_prefix mean_effective_prefix max_effective_prefix store_matches
        store_tokens pruned_matches carried_rows
        elapsed_seconds population policy_version_min cuda_peak_allocated_bytes
        cuda_peak_reserved_bytes cache_bytes cache collection_cache
        cache_transfers collection_phase_seconds collection_profile_synchronized
        collection_group_phase_seconds collection_policy_call_rows collection_policy_batches
        collection_steps rollout_batch_snapshot_policies rollout_trim_cuda_cache cuda_trim
        cuda_trim_seconds snapshot_heads cuda_allocated_bytes cuda_reserved_bytes
        cuda_inactive_split_peak_bytes cuda_allocation_retries float32_precision
        update_samples minibatches microbatches
        policy_loss value_loss entropy approx_kl clip_fraction ratio_deviation actor_grad_norm
        encoder_grad_norm critic_grad_norm response_loss response_accuracy
        response_event_fraction aux_loss
        aux_coefficient next_loss next_type_accuracy next_seat_accuracy next_cards_exact
        belief_loss belief_baseline outcome_loss outcome_baseline lead_loss lead_accuracy
        lead_baseline mean_reward mean_abs_reward mean_return explained_variance
        learn_mean_prefix learn_max_prefix learn_phase_seconds
        step_snapshot_decisions step_snapshot_seat_matches global_snapshot_counts_since_update
        global_step_snapshot_decisions global_snapshot_decisions
        global_step_snapshot_seat_matches global_snapshot_seat_matches
    """.split()
    assert line["microbatches"] == line["minibatches"] > 0
    written = json.loads(trainer.metrics_path.read_text())
    assert list(written) == list(line)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert set(manifest) == set("""
        stage lineage init teacher config model_config engine_digest
        source source_changes config_changes engine_binary_sha256 token_schema reward
        tribute_policy response_prediction auxiliary_heads candidates wild_usage action_set seats population
        float32_precision inference resume parameters torch device
        weight_transfer created
    """.split())
    assert manifest["tribute_policy"] == manifest["config"]["tribute_policy"] == "heuristic"
    assert "exchange" not in line


# ---- training signal: round boundaries in the batch and in GAE --------------------------

def test_training_batch_keeps_previous_rounds_but_excludes_future_suffix():
    store = MatchEventStore()
    stream = store.stream(0, 0)
    token = np.zeros(186, np.uint8)
    token[0] = token[158] = 1
    for k in [0, 0, 0, 0, 1, 1]:
        stream.append_token(token, k, 3)
    b = SequenceRolloutBuffer()

    def add(k, prefix):
        b.add_step(keep=np.array([True]), env_id=np.array([0]), match_id=np.array([0]),
                   round_index=np.array([k]), seat=np.array([0]), phase=np.array([3]),
                   obs=np.zeros((1, 1849), np.uint8), hidden=np.zeros((1, HIDDEN_DIM), np.uint8),
                   cand=np.zeros((1, 154), np.uint8), offsets=np.array([0, 1]),
                   chosen=np.array([0]), logp=np.array([0.]), prefix=np.array([prefix]), version=1)

    add(0, 2)
    b.finish_round(0, 0, 0, [1, -1, 1, -1])
    add(1, 5)
    batch = b.training_batch(np.array([1]), store, "cpu", fields=(), length_groups=2, width=32)
    assert batch.inputs.prefix.tolist() == [5]
    assert batch.inputs.streams.rounds.tolist() == [[0, 0, 0, 0, 1]]
    assert batch.inputs.streams.lengths.tolist() == [5]


def test_round_boundary_blocks_later_reward_credit():
    values = np.zeros((1, 4))
    rewards = np.array([[0., 1., 0., 100.]])
    done = np.array([[False, True, False, True]])
    mask = np.ones((1, 4), bool)
    advantages, _ = compute_gae(values, rewards, done, 1., .95, mask=mask)
    assert np.isclose(advantages[0, 0], .95) and advantages[0, 1] == 1
    assert advantages[0, 3] == 100
