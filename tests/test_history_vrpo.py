"""Online VRPO / Q-boosting in training (Borel 2 component 6b)."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import gd
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_config import HistoryPPOConfig, config_dict
from train.history_ddp import HistoryDDPTrainer
from train.history_model import (
    HistoryCritic, HistoryPolicyConfig, config_record, load_history_checkpoint,
)
from train.history_ppo import HistoryTrainer
from train.history_rollout import SequenceRolloutBuffer, compute_gae


def _vrpo_cfg(**extra) -> HistoryPPOConfig:
    base = dict(
        width=32, layers=1, heads=4, num_envs=4, steps_per_update=80, seed=13,
        updates=2, epochs=1, minibatch_matches=2, snapshot_updates=1,
        snapshot_greedy=True, vrpo=True, vrpo_q_width=32,
    )
    base.update(extra)
    return HistoryPPOConfig(**base)


def test_vrpo_config_validation_and_quiet_defaults() -> None:
    off = HistoryPPOConfig()
    assert "vrpo" not in config_dict(off)
    assert "vrpo_q_width" not in config_dict(off)
    assert "vrpo" not in config_record(off.policy_config())

    with pytest.raises(ValueError, match="snapshot-greedy"):
        HistoryPPOConfig(vrpo=True, snapshot_greedy=False)
    with pytest.raises(ValueError, match="heuristic"):
        HistoryPPOConfig(vrpo=True, snapshot_greedy=True, tribute_policy="learned")
    with pytest.raises(ValueError, match="vrpo_q_width"):
        HistoryPPOConfig(vrpo=True, snapshot_greedy=True, vrpo_q_width=0)
    with pytest.raises(ValueError, match="rollout_joint_learner"):
        HistoryPPOConfig(
            vrpo=True, snapshot_greedy=True, rollout_kv_cache=True, rollout_paged_cache=True,
            batch_snapshot_policies=True, batch_snapshot_encoder=True, rollout_joint_learner=True,
        )


@pytest.mark.parametrize("critic_rank_layers", [0, 1])
def test_vrpo_q_head_init_equals_v(critic_rank_layers: int) -> None:
    cfg = HistoryPolicyConfig(
        width=32, layers=1, heads=4, vrpo=True, vrpo_q_width=32,
        critic_rank_layers=critic_rank_layers, critic_rank_width=32, critic_rank_heads=4,
        critic_seat_identity=True,
    )
    critic = HistoryCritic(cfg).eval()
    obs = torch.zeros(3, int(gd.OBS_DIM))
    obs[:, int(gd.OBS_LEVELS)] = 1.0
    hidden = torch.zeros(3, 3 * 54)
    seats = torch.zeros(3, 6)
    counts = torch.tensor([2, 3, 1], dtype=torch.long)
    cand = torch.randn(int(counts.sum()), int(gd.ACT_DIM))
    chosen = cand[torch.tensor([0, 3, 5])]
    with torch.no_grad():
        v = critic(obs, hidden, seats)
        q_chosen = critic.forward_chosen(obs, hidden, chosen, seats)
        q_all = critic.forward_all(obs, hidden, cand, counts, seats)
    assert torch.equal(q_chosen, v)
    assert torch.equal(q_all, torch.repeat_interleave(v, counts))


def test_offline_values_include_the_trained_candidate_term(tmp_path) -> None:
    from eval import exploration_audit, q_offline
    from eval.rerun import SeatRerunner, seat_specs
    from train.q_critic import QCritic

    # A base of 2 and a bonus of 4 for singles make the expectation checkable.
    trainer = HistoryTrainer(_vrpo_cfg(vrpo_q_width=1), tmp_path)
    single = int(gd.ACT_TYPE) + 1  # Type::Single in the action encoding
    with torch.no_grad():
        critic = trainer.critic
        for p in critic.parameters():
            p.zero_()
        critic.head.bias.fill_(2)
        critic.q_project.bias.fill_(1)
        critic.q_candidate[0].weight[0, single] = 1
        critic.q_candidate[2].weight.fill_(4)
    checkpoint = tmp_path / "vrpo.pt"
    trainer.save(checkpoint)
    critic = q_offline.load_critic(str(checkpoint))
    cand = np.zeros((5, int(gd.ACT_DIM)), np.uint8)
    cand[[0, 3], single] = 1
    r = dict(seat=[0, 1], obs=np.zeros((2, int(gd.OBS_DIM)), np.uint8),
             hidden=np.zeros((2, 162), np.uint8), counts=np.array([2, 3]),
             cand=np.packbits(cand, axis=1), chosen=np.array([1, 1]),
             probs=np.array([0.25, 0.75, 0., 1., 0.]))
    np.testing.assert_allclose(q_offline.predict_v_round(critic, r, torch, chunk=1), [3., 6.])
    for model in (critic, QCritic(critic, int(gd.ACT_DIM))):
        q, v, base = q_offline.forward_round(model, critic, r, torch, chunk=1)
        np.testing.assert_allclose(q, [2., 6.])
        np.testing.assert_allclose(v, [3., 6.])
        np.testing.assert_allclose(base, [3., 6.])

    runner = SeatRerunner.from_checkpoints({"M": str(checkpoint)})
    for mode in ("sample", "greedy"):
        seats = seat_specs(["M"] * 4, [mode] * 4)
        b = runner.new_match(5, seats)
        table = runner.tables([b])[0]
        singles = np.array([a.type == "Single" for a in runner.engine.legal_actions(b.state)])
        mass = table.probs[singles].sum() if mode == "sample" else float(singles[table.top])
        if mode == "sample":
            assert 0 < mass < 1
        rows = exploration_audit.critic_rows(runner, critic, seats, 1, 5, 1)
        assert rows[0]["value"] == pytest.approx(2 + 4 * mass, abs=1e-5)

    # A non-moving seat has no candidate distribution for the sign check.
    out = tmp_path / "check.json"
    command = ["check", "--checkpoint", str(checkpoint), "--deals", "1",
               "--points-per-deal", "1", "--reruns", "2", "--threads", "1", "--output", str(out)]
    assert q_offline.main(command) == 1
    assert "--no-critic-sign" in json.loads(out.read_text())["checks"]["failures"][0]
    assert q_offline.main([*command, "--no-critic-sign"]) == 0


def _synthetic_round_buffer(seats: list[int], team0_reward: float) -> SequenceRolloutBuffer:
    """Build a buffer with one completed round whose chronological steps are ``seats``."""
    buf = SequenceRolloutBuffer()
    for step, seat in enumerate(seats):
        buf.add_step(
            keep=np.array([True]),
            env_id=np.array([0]),
            match_id=np.array([0]),
            round_index=np.array([0]),
            seat=np.array([seat]),
            phase=np.array([int(gd.Phase.Play)]),
            obs=np.zeros((1, int(gd.OBS_DIM)), np.uint8),
            hidden=np.zeros((1, 3 * 54), np.uint8),
            cand=np.zeros((2, int(gd.ACT_DIM)), np.uint8),
            offsets=np.array([0, 2]),
            chosen=np.array([0]),
            logp=np.array([-0.5], np.float32),
            prefix=np.array([step]),
            version=0,
            cand_probs=np.array([0.6, 0.4], np.float32),
        )
    buf.finish_round(0, 0, 0, [team0_reward, -team0_reward, team0_reward, -team0_reward])
    return buf


@pytest.mark.parametrize("column", ["cand_probs", "rule_choice"])
def test_compact_rejects_incomplete_optional_columns(column):
    buf = _synthetic_round_buffer([0, 1], team0_reward=1.0)
    if column == "cand_probs":
        del buf.chunks[0][column]
    else:
        buf.chunks[0][column] = np.array([1], np.int32)
    with pytest.raises(ValueError, match=f"cannot mix rows with and without {column}"):
        buf.compact()


def test_vrpo_finalize_matches_gae_when_q_constant() -> None:
    seats = [0, 1, 2, 3, 0, 1]
    buf = _synthetic_round_buffer(seats, team0_reward=2.0)
    rng = np.random.default_rng(7)
    v = rng.normal(size=len(seats)).astype(np.float32)
    for gamma, lam in ((1.0, 0.0), (1.0, 0.95), (1.0, 1.0), (0.99, 0.9)):
        n = buf.finalize_vrpo(v, v, gamma=gamma, lam=lam)
        assert n == len(seats)
        teams = np.asarray(seats) % 2
        for team, rew in ((0, 2.0), (1, -2.0)):
            mine = teams == team
            sign = np.where(mine, 1.0, -1.0)
            r = np.zeros((1, len(seats)))
            r[0, -1] = rew
            d = np.zeros((1, len(seats)), bool)
            d[0, -1] = True
            gae_adv, gae_ret = compute_gae((sign * v)[None], r, d, gamma, lam)
            np.testing.assert_allclose(buf.advantage[mine], gae_adv[0, mine], atol=1e-5)
            np.testing.assert_allclose(buf.returns[mine], gae_ret[0, mine], atol=1e-5)


def test_vrpo_finalize_hand_computed_signs_teammate_opponent_terminal() -> None:
    # Step 0: seat 0 (team 0); Step 1: seat 1 (team 1); Step 2: seat 2 (team 0, terminal).
    # Team 0 wins +2.0, team 1 gets -2.0.
    buf = _synthetic_round_buffer([0, 1, 2], team0_reward=2.0)
    # Each value is from its acting team's view:
    q = np.array([0.5, -0.3, 1.2], np.float32)
    v = np.array([0.4, -0.2, 1.0], np.float32)

    # lam = 0.0 (one-step Expected SARSA with opponent sign flip):
    buf.finalize_vrpo(q, v, gamma=1.0, lam=0.0)
    # Step 0 (team 0): next is seat 1 -> team 0 sees v1 = -(-0.2) = +0.2.
    #   delta0 = 0 + 0.2 - 0.5 = -0.3; adv0 = (0.5 - 0.4) - 0.3 = -0.2; tgt0 = 0.5 - 0.3 = 0.2.
    # Step 1 (team 1): next is seat 2 -> team 1 sees v2 = -1.0.
    #   delta1 = 0 + (-1.0) - (-0.3) = -0.7; adv1 = (-0.3 - (-0.2)) - 0.7 = -0.8; tgt1 = -1.0.
    # Step 2 (team 0, terminal): reward +2.0.
    #   delta2 = 2.0 - 1.2 = 0.8; adv2 = (1.2 - 1.0) + 0.8 = 1.0; tgt2 = 2.0.
    np.testing.assert_allclose(buf.advantage, [-0.2, -0.8, 1.0], atol=1e-6)
    np.testing.assert_allclose(buf.returns, [0.2, -1.0, 2.0], atol=1e-6)

    # lam = 1.0 (full control-variate trace):
    buf.finalize_vrpo(q, v, gamma=1.0, lam=1.0)
    # From team 0 view: q_t0 = [0.5, 0.3, 1.2], v_t0 = [0.4, 0.2, 1.0], r = [0, 0, 2].
    #   d2 = 2 - 1.2 = 0.8
    #   d1 = 1.0 - 0.3 = 0.7 -> trace1 = 1.5
    #   d0 = 0.2 - 0.5 = -0.3 -> trace0 = 1.2
    #   adv0 = (0.5 - 0.4) + 1.2 = 1.3; tgt0 = 0.5 + 1.2 = 1.7
    #   adv2 = (1.2 - 1.0) + 0.8 = 1.0; tgt2 = 1.2 + 0.8 = 2.0
    # From team 1 view: q_t1 = [-0.5, -0.3, -1.2], v_t1 = [-0.4, -0.2, -1.0], r = [0, 0, -2].
    #   d2 = -2 - (-1.2) = -0.8
    #   d1 = -1.0 - (-0.3) = -0.7 -> trace1 = -1.5
    #   adv1 = (-0.3 - (-0.2)) + (-1.5) = -1.6; tgt1 = -0.3 + (-1.5) = -1.8
    np.testing.assert_allclose(buf.advantage, [1.3, -1.6, 1.0], atol=1e-6)
    np.testing.assert_allclose(buf.returns, [1.7, -1.8, 2.0], atol=1e-6)

    # Single-team round (only team 0 learner rows):
    solo = _synthetic_round_buffer([0, 2], team0_reward=-1.0)
    solo.finalize_vrpo(np.array([0.2, -0.4], np.float32), np.array([0.1, -0.5], np.float32),
                       gamma=1.0, lam=0.0)
    np.testing.assert_allclose(solo.returns, [-0.5, -1.0], atol=1e-6)
    np.testing.assert_allclose(solo.advantage, [-0.6, -0.5], atol=1e-6)


def test_vrpo_finalize_refuses_non_zero_sum_round() -> None:
    buf = _synthetic_round_buffer([0, 1], team0_reward=1.0)
    buf.trajectories[1].reward = 1.0
    with pytest.raises(ValueError, match="zero-sum"):
        buf.finalize_vrpo(np.zeros(2), np.zeros(2))


def test_vrpo_collect_stores_probs_carries_unfinished_and_coexists_with_branches(tmp_path) -> None:
    # Run VRPO together with branch learning so shared table_out is exercised too.
    cfg = _vrpo_cfg(aux_heads="branch", branch_points=2, branch_warmup_updates=1,
                    steps_per_update=60, updates=2)
    trainer = HistoryTrainer(cfg, tmp_path / "vrpo_branch")
    trainer.collect()
    data = trainer.buffer.compact()
    assert "cand_probs" in data
    assert len(data["cand_probs"]) == len(data["cand"])
    # Each stored row's probabilities sum to 1 and match exp(logp) at chosen.
    starts = data["cand_start"]
    counts = data["cand_count"]
    for i in range(len(counts)):
        p = data["cand_probs"][starts[i]:starts[i] + counts[i]]
        assert p.sum() == pytest.approx(1.0, abs=1e-4)
        assert p[data["chosen"][i]] == pytest.approx(float(np.exp(data["logp"][i])), abs=1e-5)

    # Carry unfinished rounds into next update and verify cand_probs remain aligned.
    line1 = trainer.update()
    assert line1["vrpo_q_v_abs_diff"] is not None
    assert len(trainer.buffer) >= 0
    if len(trainer.buffer):
        carried = trainer.buffer.compact()
        assert "cand_probs" in carried and len(carried["cand_probs"]) == len(carried["cand"])
    line2 = trainer.update()
    assert line2["vrpo_q_v_abs_diff"] is not None


@pytest.mark.parametrize("critic_rank_layers", [0, 1])
def test_vrpo_trains_q_head_resumes_and_makes_slim(tmp_path, critic_rank_layers: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_slim

    cfg = _vrpo_cfg(critic_rank_layers=critic_rank_layers, critic_rank_width=32,
                    critic_rank_heads=4, steps_per_update=140, updates=1, checkpoint_updates=1)
    run_dir = tmp_path / f"run_{critic_rank_layers}"
    trainer = HistoryTrainer(cfg, run_dir)
    assert float(trainer.critic.q_candidate[2].weight.detach().abs().max()) == 0.0
    line = trainer.update()
    # At init Q == V, so pre-update diff is 0; after update Q-head weights become nonzero.
    assert line["update_samples"] > 0
    assert line["vrpo_q_v_abs_diff"] == pytest.approx(0.0, abs=1e-6)
    assert float(trainer.critic.q_candidate[2].weight.detach().abs().max()) > 0.0

    ckpt = run_dir / "latest.pt"
    trainer.save(ckpt)
    slim = tmp_path / f"slim_{critic_rank_layers}.pt"
    make_slim.make_slim(ckpt, slim)
    _, loaded_critic, _ = load_history_checkpoint(slim, "cpu")
    assert loaded_critic.config.vrpo and loaded_critic.is_structured == (critic_rank_layers > 0)

    resumed = HistoryTrainer(cfg, tmp_path / f"resumed_{critic_rank_layers}", resume=ckpt)
    resumed.config.updates = 2
    line2 = resumed.update()
    assert line2["vrpo_q_v_abs_diff"] > 0.0


def _ddp_vrpo_worker(rank: int, world: int, port: int, out_dir: str) -> None:
    import os

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.set_num_threads(1)
        cfg = _vrpo_cfg(critic_rank_layers=1, critic_rank_width=32, critic_rank_heads=4,
                        num_envs=2, steps_per_update=60, minibatch_matches=1, updates=2)
        out = Path(out_dir) if rank == 0 else Path(out_dir) / f"rank-{rank}"
        trainer = HistoryDDPTrainer(cfg, out, device="cpu", rank=rank, world_size=world)
        # Exercise the launcher's final save and barrier before either rank exits.
        trainer.run()
        _, saved, payload = load_history_checkpoint(Path(out_dir) / "latest.pt")
        assert payload["progress"]["updates"] == cfg.updates
        assert saved.q_candidate[2].weight.detach().count_nonzero() > 0
        # Both ranks must agree with the writer down to each learned Q weight.
        actual = trainer.critic.state_dict()
        for name, expected in saved.state_dict().items():
            assert torch.equal(actual[name], expected), name
    finally:
        dist.destroy_process_group()


def test_vrpo_ddp_synchronization(tmp_path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_ddp_vrpo_worker, args=(r, 2, port, str(tmp_path)))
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
