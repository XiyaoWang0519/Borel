"""16-slot structured rank-field critic (Borel 2 component 6a) and online critic calibration."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import gd
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_config import HistoryPPOConfig, config_dict
from train.history_critic import (
    CRITIC_JOKER_FEATURES, CRITIC_NAT_FEATURES, RECOMMENDED_RANK_CRITIC,
    critic_rank_features, hidden_card_planes,
)
from train.history_ddp import HistoryDDPTrainer, rank_output
from train.history_model import (
    HistoryCritic, HistoryPolicyConfig, config_record, count_parameters,
    fresh_player, load_history_checkpoint, with_negative_slope,
)
from train.history_ppo import HistoryTrainer
from train.history_rank_encoder import GLOBAL_FEATURES


def _small_rank_critic_cfg(**extra) -> HistoryPPOConfig:
    base = dict(
        width=32, layers=1, heads=4, num_envs=4, steps_per_update=80, seed=11,
        updates=2, epochs=1, minibatch_matches=2, snapshot_updates=1,
        critic_rank_layers=2, critic_rank_width=32, critic_rank_heads=4,
        critic_seat_identity=True, negative_slope=0.01,
    )
    base.update(extra)
    return HistoryPPOConfig(**base)


def test_recommended_rank_critic_parameter_count() -> None:
    cfg_with = HistoryPolicyConfig(**RECOMMENDED_RANK_CRITIC, critic_seat_identity=True)
    cfg_without = HistoryPolicyConfig(**RECOMMENDED_RANK_CRITIC, critic_seat_identity=False)
    n_with = count_parameters(HistoryCritic(cfg_with))
    n_without = count_parameters(HistoryCritic(cfg_without))
    # Target: ~4.5M parameters (exact: 4,389,313 with seat identity, 4,387,777 without).
    assert 4_000_000 <= n_with <= 5_000_000
    assert n_with - n_without == 6 * RECOMMENDED_RANK_CRITIC["critic_rank_width"]


def test_rank_critic_config_validation_and_quiet_defaults() -> None:
    off = HistoryPPOConfig()
    assert "critic_rank_layers" not in config_dict(off)
    assert "critic_rank_width" not in config_dict(off)
    assert "critic_rank_heads" not in config_dict(off)
    assert "critic_calibration" not in config_dict(off)
    assert "critic_rank_layers" not in config_record(off.policy_config())

    with pytest.raises(ValueError, match="critic_rank_layers"):
        HistoryPPOConfig(critic_rank_layers=-1)
    with pytest.raises(ValueError, match="critic_rank_width"):
        HistoryPPOConfig(critic_rank_layers=1, critic_rank_width=0)
    with pytest.raises(ValueError, match="divisible"):
        HistoryPPOConfig(critic_rank_layers=1, critic_rank_width=30, critic_rank_heads=8)


def test_rank_critic_features_lossless_and_actor_blind_to_hidden(tmp_path) -> None:
    torch.manual_seed(0)
    trainer = HistoryTrainer(_small_rank_critic_cfg(), tmp_path / "run")
    trainer.collect()
    rows = trainer.buffer.completed_rows()[:8]
    assert len(rows) > 0
    inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, "cpu")
    data = trainer.buffer.compact()
    hidden = torch.as_tensor(data["hidden"][rows])
    planes = hidden_card_planes(hidden)
    assert planes.shape == (len(rows), 6, 54)
    # Lossless reconstruction of counts in {0, 1, 2}.
    rebuilt = planes[:, :3] + planes[:, 3:]
    assert torch.equal(rebuilt.long(), hidden.reshape(len(rows), 3, 54).long())

    nat, bj, rj, glob, level = critic_rank_features(inputs.obs.float(), hidden, seat_identity=True)
    assert nat.shape == (len(rows), 13, CRITIC_NAT_FEATURES)
    assert bj.shape == (len(rows), CRITIC_JOKER_FEATURES)
    assert rj.shape == (len(rows), CRITIC_JOKER_FEATURES)
    assert glob.shape == (len(rows), GLOBAL_FEATURES + 6)
    assert level.shape == (len(rows),)

    # Changing hidden hands or seat identity changes the structured critic, never the actor.
    seats_a = torch.zeros(len(rows), 6)
    seats_b = torch.ones(len(rows), 6)
    perm_hidden = hidden.reshape(len(rows), 3, 54)[:, [1, 2, 0], :].reshape(len(rows), -1)
    with torch.no_grad():
        v0 = trainer.critic(inputs.obs, hidden, seats_a)
        v_perm = trainer.critic(inputs.obs, perm_hidden, seats_a)
        v_seat = trainer.critic(inputs.obs, hidden, seats_b)
        p0 = trainer.actor.candidate_log_probs(inputs)
    assert not torch.allclose(v0, v_perm)
    assert not torch.allclose(v0, v_seat)
    # Actor weights and Botzone/snapshot exports carry nothing from the structured critic.
    from eval.botzone.export import policy_weights
    from train.history_population import snapshot_weights
    plain_actor, _ = fresh_player(HistoryPolicyConfig(
        width=32, layers=1, heads=4, critic_seat_identity=True, negative_slope=0.01), seed=11)
    assert set(snapshot_weights(trainer.actor)) == set(snapshot_weights(plain_actor))
    assert set(policy_weights(trainer.actor.state_dict())) == set(policy_weights(plain_actor.state_dict()))
    assert torch.equal(p0, trainer.actor.candidate_log_probs(inputs))


def test_rank_critic_train_resume_slim_q_offline_and_audit(tmp_path) -> None:
    from scripts import make_slim
    from eval import exploration_audit, q_offline
    from train.q_critic import QCritic

    cfg = _small_rank_critic_cfg(updates=1, checkpoint_updates=1)
    run_dir = tmp_path / "train"
    trainer = HistoryTrainer(cfg, run_dir)
    trainer.update()
    ckpt = run_dir / "latest.pt"
    trainer.save(ckpt)

    # Check with_negative_slope preserves structured critic weights.
    actor, critic, _ = load_history_checkpoint(ckpt, "cpu")
    assert critic.is_structured
    _, critic_s = with_negative_slope(actor, critic, 0.05)
    assert critic_s.is_structured and critic_s.rank_encoder.negative_slope == 0.05

    # Resume for one more update.
    resumed = HistoryTrainer(cfg, tmp_path / "resumed", resume=ckpt,
                             resume_overrides={"updates": 2} if False else None)
    resumed.config.updates = 2
    resumed.update()
    assert resumed.progress["updates"] == 2

    # make_slim preserves structured critic and checkpoint_id.
    slim = tmp_path / "slim.pt"
    record = make_slim.make_slim(ckpt, slim)
    assert "population" in record["dropped"]
    _, slim_critic, _ = load_history_checkpoint(slim, "cpu")
    assert slim_critic.is_structured

    # QCritic wraps structured critic seamlessly.
    qc = QCritic(slim_critic, int(gd.ACT_DIM))
    assert qc.is_structured

    # eval/q_offline.py check works on structured critic checkpoint.
    check_out = tmp_path / "qcheck.json"
    code = q_offline.main([
        "check", "--checkpoint", str(slim), "--deals", "2", "--points-per-deal", "1",
        "--reruns", "2", "--threads", "1", "--no-critic-sign", "--output", str(check_out),
    ])
    assert code == 0

    # eval/exploration_audit.py critic works on structured critic checkpoint.
    audit_out = tmp_path / "audit.json"
    assert exploration_audit.main([
        "critic", "--checkpoint", str(slim), "--matches", "2", "--max-rounds", "1",
        "--threads", "1", "--output", str(audit_out),
    ]) == 0
    assert json.loads(audit_out.read_text())["decisions"] > 0


def test_q_offline_compare_critics_and_lambdas(tmp_path) -> None:
    from eval import q_offline

    # Hand-checked Spearman (with ties) and regression slope.
    assert q_offline.spearman_corr(np.array([1.0, 2.0, 3.0, 4.0]),
                                   np.array([10.0, 20.0, 30.0, 40.0])) == pytest.approx(1.0)
    assert q_offline.spearman_corr(np.array([1.0, 2.0, 2.0, 4.0]),
                                   np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(-0.948683298, abs=1e-6)
    # Shrunk estimate (0.5 * truth) has regression slope 2.0.
    truth = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert q_offline.regression_slope(0.5 * truth, truth) == pytest.approx(2.0)

    # Tiny checkpoint + tiny collected splits -> compare old MLP vs fresh MLP vs structured Critic.
    actor, critic = fresh_player(HistoryPolicyConfig(width=32, layers=1, heads=4), seed=3)
    from train.history_model import checkpoint_payload, save_history_checkpoint
    ckpt = tmp_path / "tiny.pt"
    save_history_checkpoint(ckpt, checkpoint_payload(actor, critic, lineage="cmp", seed=3))

    train_pkl = tmp_path / "train.pkl"
    val_pkl = tmp_path / "val.pkl"
    test_pkl = tmp_path / "test.pkl"
    assert q_offline.main([
        "collect", "--checkpoint", str(ckpt), "--split", "train", "--rounds", "3",
        "--point-rate", "0.0", "--threads", "1", "--output", str(train_pkl),
    ]) == 0
    assert q_offline.main([
        "collect", "--checkpoint", str(ckpt), "--split", "val", "--rounds", "2",
        "--point-rate", "0.0", "--threads", "1", "--output", str(val_pkl),
    ]) == 0
    assert q_offline.main([
        "collect", "--checkpoint", str(ckpt), "--split", "test", "--rounds", "4",
        "--point-rate", "0.25", "--truth-rollouts", "4", "--threads", "1", "--output", str(test_pkl),
    ]) == 0

    out = tmp_path / "compare.json"
    command = ["compare", "--train", str(train_pkl), "--test", str(test_pkl),
               "--threads", "1", "--output", str(out)]
    with pytest.raises(ValueError, match="--val"):
        q_offline.main(command)
    duplicate = tmp_path / "copy.pkl"
    duplicate.write_bytes(test_pkl.read_bytes())
    with pytest.raises(ValueError, match="disjoint"):
        q_offline.main([*command, "--val", str(duplicate)])
    assert q_offline.main([
        *command, "--val", str(val_pkl),
        "--lambdas", "0.5,0.95,1.0",
        "--critic-rank-layers", "1", "--critic-rank-width", "32", "--critic-rank-heads", "4",
        "--epochs", "2", "--batch", "32", "--bootstrap", "20",
    ]) == 0
    report = json.loads(out.read_text())
    assert set(report["fit"]) == {"checkpoint_v", "mlp_v", "rank_v"}
    assert report["fit"]["rank_v"]["parameters"] > 0
    pt = report["point"]
    assert pt["within_state_var_v"] >= 0.0 and pt["within_state_var_q"] >= 0.0
    for name in ("checkpoint_v", "mlp_v", "rank_v"):
        c = pt["critics"][name]
        for key in ("v_mse_raw", "v_mse", "v_rms", "v_slope", "v_pearson", "v_spearman"):
            assert key in c
        assert set(c["by_lambda"]) == {"0.5", "0.95", "1"}
        for lam_tag in ("0.5", "0.95", "1"):
            for chain in ("gae_own", "gae_four"):
                for metric in ("mse", "slope", "pearson", "spearman"):
                    assert metric in c["by_lambda"][lam_tag][chain]


@pytest.mark.parametrize("vrpo", [False, True])
def test_calibration_uses_realized_team_return_and_policy_value(tmp_path, monkeypatch, vrpo) -> None:
    cfg = _small_rank_critic_cfg(critic_calibration=True, vrpo=vrpo, snapshot_greedy=True,
                                 gae_lambda=0.0, steps_per_update=120)
    trainer = HistoryTrainer(cfg, tmp_path)
    trainer.collect()
    buf = trainer.buffer
    values = np.full(len(buf), 0.75, np.float32)
    if vrpo:
        monkeypatch.setattr(trainer, "refresh_vrpo_values", lambda: (-values, values))
    else:
        monkeypatch.setattr(trainer, "refresh_values", lambda: values)
    stats, n = trainer.learn_summary()
    assert n > 0
    data = buf.compact()
    rows = buf.samples
    outcomes = np.array([buf.trajectories[i].reward for i in data["traj"][rows]])
    assert not np.allclose(outcomes, buf.returns[rows])
    sizes = data["obs"][rows, int(gd.OBS_OWN_HAND):int(gd.OBS_UNSEEN)].sum(1)
    for label, low, high in trainer.CALIBRATION_BUCKETS:
        errors = (0.75 - outcomes)[(sizes >= low) & (sizes <= high)]
        bucket = stats["critic_calibration"][label]
        assert bucket["count"] == len(errors)
        if len(errors):
            assert bucket["signed_error"] == pytest.approx(errors.mean())
            assert bucket["mse"] == pytest.approx(np.square(errors).mean())


def test_critic_calibration_buckets_and_resume(tmp_path) -> None:
    cfg_off = HistoryPPOConfig(width=32, layers=1, heads=4, num_envs=4, steps_per_update=80,
                               seed=1, updates=1, epochs=1, minibatch_matches=2, snapshot_updates=0)
    t_off = HistoryTrainer(cfg_off, tmp_path / "off")
    line_off = t_off.update()
    assert "critic_calibration" not in line_off

    cfg_on = HistoryPPOConfig(width=32, layers=1, heads=4, num_envs=4, steps_per_update=80,
                              seed=1, updates=1, epochs=1, minibatch_matches=2, snapshot_updates=0,
                              critic_calibration=True)
    t_on = HistoryTrainer(cfg_on, tmp_path / "on")
    line_on = t_on.update()
    cal = line_on["critic_calibration"]
    assert set(cal) == {"20-27", "10-19", "4-9", "1-3"}
    assert sum(b["count"] for b in cal.values()) > 0
    for b in cal.values():
        if b["count"]:
            assert b["mse"] >= 0.0 and np.isfinite(b["signed_error"])

    # Toggle on via --resume-set.
    ckpt = tmp_path / "off" / "latest.pt"
    t_off.save(ckpt)
    resumed = HistoryTrainer(cfg_off, tmp_path / "resumed", resume=ckpt,
                             resume_overrides={"critic_calibration": True})
    resumed.config.updates = 2
    assert "critic_calibration" in resumed.update()


def _ddp_rank_worker(rank: int, world: int, port: int, out_dir: str) -> None:
    import os

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.set_num_threads(1)
        cfg = _small_rank_critic_cfg(updates=2, critic_calibration=True, num_envs=2,
                                     steps_per_update=60, minibatch_matches=1)
        trainer = HistoryDDPTrainer(cfg, rank_output(out_dir, rank), device="cpu",
                                    rank=rank, world_size=world)
        # Use the launcher's final save and synchronization before rank teardown.
        trainer.run()
    finally:
        dist.destroy_process_group()


def test_rank_critic_and_calibration_ddp(tmp_path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_ddp_rank_worker, args=(r, 2, port, str(tmp_path)))
             for r in range(2)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
    history = [(rank_output(tmp_path, rank) / "metrics.jsonl").read_text().splitlines()
               for rank in range(2)]
    assert len(history[0]) == 2
    for rows in zip(*history, strict=True):
        first, second = map(json.loads, rows)
        calibration = first["critic_calibration"]
        assert calibration == second["critic_calibration"]
        total = first["update_samples"] + second["update_samples"]
        assert total == first["global_update_samples"] == second["global_update_samples"]
        assert sum(bucket["count"] for bucket in calibration.values()) == total
    assert total > 0
