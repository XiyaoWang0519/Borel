"""Cross-track contracts for the default and experimental training paths."""
from dataclasses import replace
import sys
import threading
import time

import gd
import numpy as np
import pytest
import torch

from scripts.velocity import borel2_run
from tests.support.grid import config
from tests.test_q_control_variate import mix, recipe
from train.borel3.ppo import Borel3Config, TrainConfig, Trainer
from train.common.async_env import AsyncVecEnv
from train.history_config import config_dict
from train.history_ppo import HistoryTrainer

COMMON = dict(amp_bf16=False, fast_masked_attention=False, fp8_ffn=False,
              rollout_async_env=False, rollout_lanes=1, optimizer="adam",
              actor_epochs=0, critic_epochs=0, critic_replay_updates=0, paired_branch_points=0)
BOTH = dict(rollout_async_env=True, rollout_lanes=2, optimizer="muon",
            actor_epochs=1, critic_epochs=2, critic_replay_updates=1)
MODEL = Borel3Config(width=32, head_dim=16, move_width=16)


@pytest.mark.parametrize("borel3", [False, True])
def test_default_update(tmp_path, borel3):
    off = COMMON if borel3 else dict(COMMON, ddp_shared_snapshots=False, microbatch_adaptive=False,
                                     q_cv=False, q_cv_auto_alpha=False, snapshot_static_aux=False)
    cfg = TrainConfig(epochs=1, branch_points=0) if borel3 else config()
    assert cfg == replace(cfg, **off)
    assert off.keys().isdisjoint(config_dict(cfg))
    states = []
    for i, options in enumerate((cfg, replace(cfg, **off))):
        trainer = Trainer(MODEL, options) if borel3 else HistoryTrainer(options, tmp_path / str(i))
        trainer.update()
        states.append([p.detach().clone() for m in (trainer.actor, trainer.critic) for p in m.parameters()])
    for a, b in zip(*states, strict=True):
        assert torch.equal(a, b)


def test_borel2_joint_resume(tmp_path):
    cfg = recipe(**BOTH, updates=3, microbatch_adaptive=True, microbatch_candidates=500,
                 q_cv_frozen_lag=1, amp_bf16=True, fast_masked_attention=True)
    trainer = HistoryTrainer(cfg, tmp_path / "initial")
    try:
        mix(trainer)
        trainer.collect()
        data = trainer.buffer.compact()
        assert set(data["env"]) == {0, 1}
        assert data["cand_probs"].dtype == np.float32
        np.testing.assert_allclose(np.add.reduceat(data["cand_probs"], data["cand_start"]), 1, atol=2e-6)
        np.testing.assert_allclose(data["cand_probs"][data["cand_start"] + data["chosen"]],
                                   np.exp(data["logp"]), atol=2e-6)
        first = trainer.update()
        assert first["q_cv_loss"] > 0 and first["snapshot_belief_loss"] > 0
        assert first["critic_only_steps"] > 0
        q = next(trainer.critic.cv_head.parameters())
        assert trainer.critic_optimizer.state[q]["step"].item() == first["minibatches"]
        path = trainer.save()
    finally:
        trainer.collector.close()
    resumed = HistoryTrainer(cfg, tmp_path / "resume", resume=path)
    try:
        mix(resumed)
        second = resumed.update()
        assert second["q_cv_alpha"] == first["q_cv_optimal_alpha"]
        assert second["q_cv_future_rms"] > 0
        assert resumed.update()["critic_only_steps"] > 1
    finally:
        resumed.collector.close()


def test_borel3_joint():
    trainer = Trainer(MODEL, TrainConfig(tables=2, branch_points=0, **BOTH))
    for _ in range(2):
        assert np.isfinite(trainer.update()["value"])
    assert len(trainer.critic_history) == 1


@pytest.mark.parametrize("fp8", [False, True])
def test_shared_fast_recipe(fp8):
    base = borel2_run.recipe(3, 2, 4)
    cfg = replace(base, **borel2_run.fast_tf32_switches(base, 1, 4),
                  amp_bf16=True, fast_masked_attention=True, fp8_ffn=fp8,
                  rollout_async_env=True, rollout_lanes=2, q_cv=True, snapshot_static_aux=True)
    assert cfg.ddp_shared_snapshots and cfg.tf32 and cfg.microbatch_adaptive


def test_vecenv_releases_gil():
    env = gd.VecEnv(1024, num_threads=1, seed=91, actions=gd.ActionConfig.full(), encode=False)
    env.reset()
    ready, stop = threading.Event(), threading.Event()
    ticks = 0

    def observer():
        nonlocal ticks
        ready.set()
        while not stop.is_set():
            ticks += 1
            time.sleep(0)

    worker = threading.Thread(target=observer)
    worker.start()
    ready.wait()
    interval = sys.getswitchinterval()
    pending_progress = step_progress = False
    try:
        # Exclude normal interpreter timeslicing. A short step may finish
        # before the OS schedules the observer, so sample multiple native calls.
        sys.setswitchinterval(10.)
        for _ in range(16):
            before = ticks
            batch = env.pending()
            pending_progress |= ticks > before
            moves = batch.greedy_choice.copy()
            before = ticks
            env.step(moves)
            step_progress |= ticks > before
            if pending_progress and step_progress:
                break
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        worker.join()
    assert pending_progress and step_progress


def test_async_step_parity():
    env = gd.VecEnv(4, seed=37, actions=gd.ActionConfig.full())
    env.reset()
    with AsyncVecEnv(4, seed=37) as lanes:
        lanes.reset()
        for _ in range(12):
            batch = env.pending()
            for i in (0, 2):
                lane = lanes.pending()
                np.testing.assert_array_equal(lane.obs, batch.obs[i:i + 2])
                np.testing.assert_array_equal(lane.cand, batch.cand[batch.offsets[i]:batch.offsets[i + 2]])
                lanes.dispatch()
                lanes.step(batch.greedy_choice[i:i + 2].copy(), defer=True)
            env.step(batch.greedy_choice.copy())


def test_fast_precision_launcher(tmp_path, capsys):
    import json

    borel2_run.main(["--output", str(tmp_path / "preview"), "--seed", "3", "--updates", "2",
                     "--gpus", "1", "--ranks", "4", "--preset", "l40s-tf32-fast",
                     "--amp-bf16", "--fast-masked-attention", "--fp8-ffn", "--check-only"])
    record = json.loads(capsys.readouterr().out)
    assert record["tf32"]
    assert all(record["runtime"][key] for key in ("amp_bf16", "fast_masked_attention",
                                                  "fp8_ffn", "ddp_shared_snapshots"))


def test_combined_benchmark(tmp_path):
    import json
    from bench.speed_ab_suite import main

    output = tmp_path / "experiment"
    main(["--model", "borel2", "--output", str(output), "--arms", "a1c3", "--warmup", "0",
          "--updates", "1", "--optimizer", "muon", "--critic-replay-updates", "1",
          "--rollout-async-env", "--rollout-lanes", "2", "--amp-bf16", "--q-cv",
          "--microbatch-adaptive", "--microbatch-candidates", "500"])
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["action_set"] == "full_face_multisets_v2"
    baseline, trial = receipt["arms"]
    assert baseline["config"]["q_cv"] and trial["config"]["critic_epochs"] == 3
    assert all(a["config"]["optimizer"] == "muon" for a in (baseline, trial))


def test_snapshot_sweep_measures_learner_samples(tmp_path):
    import json
    from bench.speed_ab_suite import main

    output = tmp_path / "sweep"
    main(["--model", "borel2", "--output", str(output), "--snapshot-sweep",
          "--warmup", "0", "--updates", "1"])
    arms = json.loads((output / "receipt.json").read_text())["arms"]
    assert [row["config"]["snapshot_probability"] for row in arms] == [.5, .25, .2]
    for row in arms:
        assert row["seconds_per_update"] == row["wall_seconds"]
        assert row["collect_seconds"] > 0 and row["learn_seconds"] > 0
        assert row["learner_rows_per_update"] > 0 and row["vram_peak_bytes"] == 0
        assert row["learner_samples_per_second"] == row["samples"] / row["wall_seconds"]
        assert row["assigned_seats"] >= 16 and 0 <= row["snapshot_seat_share"] <= .75
