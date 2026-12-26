"""Exact finite games, isolated supervision and the real merged training loop."""
from itertools import product
from pathlib import Path
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.support.grid import config
from train.history_config import HistoryPPOConfig, config_dict
from train.history_ddp import HistoryDDPTrainer
from train.history_model import config_record
from train.history_ppo import HistoryTrainer
from train.q_control_variate import centered, current_loss, future_trace


def test_wrong_q_exact_expectations():
    # Player 1 sees player 0's action. Player 2 sees both previous actions.
    for first in (0, 1):
        expected = 0.
        for second, third in product(range(2), repeat=2):
            p = .25 + .5 * first
            q = .2 + .3 * second
            d = [123., (second - p) * (first - 9), (third - q) * (second + 7)]
            trace = future_trace(np.array([0, 1, 2]), np.array(d), .95)
            assert trace[0] == pytest.approx(-d[1] + .95 * d[2])
            expected += (p if second else 1-p) * (q if third else 1-q) * trace[0]
        assert abs(expected) < 1e-14
    logits = torch.tensor([.1, -.8, 1.], dtype=torch.double, requires_grad=True)
    logp = logits.log_softmax(0)
    probs = logp.detach().exp()
    d = centered(torch.tensor([17., -8., 2.], dtype=torch.double), probs,
                 torch.zeros(3, dtype=torch.long), 1)
    objective = sum(probs[i] * current_loss(logp, torch.tensor([i]), probs, d) for i in range(3))
    assert torch.autograd.grad(objective, logits)[0].abs().max() < 1e-14


@pytest.mark.parametrize("greedy", [False, True])
def test_perfect_q_removes_all_continuation_variance(greedy):
    # Conditional on the root action, payoff = 2 + x + (1+x)*y.
    # Middle seat is the opponent; its exact Q has the opposite sign.
    corrected = []
    for x, y in product(([1] if greedy else [-1, 1]), [-1, 1]):
        payoff = 2 + x + (1+x)*y
        seats = [0, 2] if greedy else [0, 1, 2]
        d = [0, (1+x)*y] if greedy else [0, -x, (1+x)*y]
        corrected.append(payoff - future_trace(np.array(seats), np.array(d), 1.)[0])
    assert set(corrected) == {2 + int(greedy)}


def test_defaults_and_guards():
    assert not any(k.startswith(("q_cv", "snapshot_static")) for k in config_dict(HistoryPPOConfig()))
    assert "q_cv" not in config_record(config().policy_config())
    with pytest.raises(ValueError, match="structured"):
        HistoryPPOConfig(q_cv=True)
    with pytest.raises(ValueError, match="snapshot-greedy"):
        config(q_cv=True, snapshot_greedy=False)
    with pytest.raises(ValueError, match="lag"):
        config(q_cv=True, q_cv_frozen_lag=0)


def recipe(**changes):
    options = dict(q_cv=True, critic_rank_layers=4, snapshot_greedy=True, q_cv_auto_alpha=True,
                   q_cv_alpha_current=.1, snapshot_static_aux=True, aux_heads="belief,rank_count,lead",
                   rollout_kv_cache=True, rollout_paged_cache=True, batch_snapshot_policies=True,
                   batch_snapshot_encoder=True, rollout_joint_learner=True, steps_per_update=96)
    return config(**{**options, **changes})


def mix(trainer):
    frozen = trainer.population.snapshot(0)
    trainer.collector.seat_policy = lambda env, match: [0, frozen, 0, frozen]


def test_joint_static_and_resume(tmp_path):
    cfg = recipe()
    trainer = HistoryTrainer(cfg, tmp_path / "run")
    mix(trainer)
    trainer.collect()
    data = trainer.buffer.compact()
    assert set(data["seat"]) == {0, 2}
    np.testing.assert_allclose(np.add.reduceat(data["cand_probs"], data["cand_start"]), 1, atol=2e-6)
    np.testing.assert_allclose(data["cand_probs"][data["cand_start"] + data["chosen"]],
                               np.exp(data["logp"]), atol=2e-6)
    static = trainer.collector.static_buffer.compact()
    assert set(static["seat"]) == {1, 3}
    assert "cand_probs" not in static and not static["cand"].size
    line = trainer.update()
    assert line["q_cv_future_rms"] == 0 and line["teaching_loss"] > 0
    assert line["snapshot_belief_loss"] > 0 and line["snapshot_rank_count_loss"] > 0
    ckpt = trainer.save()
    resumed = HistoryTrainer(cfg, tmp_path / "resume", resume=ckpt)
    assert resumed.progress["q_cv_next_alpha"] == line["q_cv_optimal_alpha"]
    second = resumed.update()
    assert second["q_cv_future_rms"] > 0 and second["q_cv_alpha"] == line["q_cv_optimal_alpha"]


def test_static_zero_weight_and_detached_q(tmp_path):
    models = []
    for enabled in [False, True]:
        trainer = HistoryTrainer(recipe(snapshot_static_aux=enabled, snapshot_static_aux_weight=0.,
                                        q_cv=enabled, q_cv_auto_alpha=enabled, q_cv_alpha_current=0.),
                                 tmp_path / str(enabled))
        mix(trainer)
        line = trainer.update()
        assert line["update_samples"] > 0
        models.append(trainer)
    for module in ("actor", "critic"):
        other = getattr(models[1], module).state_dict()
        for name, value in getattr(models[0], module).state_dict().items():
            torch.testing.assert_close(value, other[name], rtol=0, atol=0)


def ddp_worker(rank, port, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        trainer = HistoryDDPTrainer(recipe(), Path(root) / str(rank), device="cpu",
                                    rank=rank, world_size=2)
        mix(trainer)
        trainer.update()
        weight = trainer.critic.cv_head[-1].weight.detach()
        assert weight.count_nonzero()
        ref = weight.clone()
        dist.broadcast(ref, 0)
        assert torch.equal(weight, ref)
    finally:
        dist.destroy_process_group()


def test_ddp(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(ddp_worker, args=(port, str(tmp_path)), nprocs=2)


def test_snapshot_labels_never_enter_actor(tmp_path):
    trainer = HistoryTrainer(recipe(), tmp_path)
    mix(trainer)
    trainer.collect()
    static = trainer.collector.static_buffer
    rows = static.completed_rows()
    assert len(rows)

    def states():
        batch = static.training_batch(rows, trainer.store, "cpu", fields=("hidden",),
                                      round_summary=(4, 16))
        with torch.no_grad():
            return trainer.actor.decision_states(None, batch.inputs), batch.fields["hidden"].clone()

    before, labels = states()
    static.compact()["hidden"].fill(0)
    after, changed = states()
    assert not torch.equal(labels, changed)
    assert torch.equal(before, after)


def test_prior_alpha_and_no_round_leakage():
    from types import SimpleNamespace
    from train.q_control_variate import correct

    data = dict(cv_chosen=np.array([1., 2., -1., -2.]), seat=np.array([0, 0, 1, 1]))
    class Buffer:
        samples = np.arange(4)
        advantage = np.array([1., 0., -1., 0.])
        returns = advantage.copy()
        trajectories = [SimpleNamespace(env=0, match=0, round=i, rows=[2*i, 2*i+1], complete=True)
                        for i in range(2)]

        def compact(self):
            return data

        def __len__(self):
            return len(self.samples)

    learner = SimpleNamespace(config=recipe(gae_lambda=1.), progress={"updates": 1, "q_cv_next_alpha": .25},
                              buffer=Buffer(), collective=lambda: False)
    stats = correct(learner)
    assert stats["q_cv_alpha"] == .25 and stats["q_cv_optimal_alpha"] == .5
    np.testing.assert_array_equal(learner.buffer.advantage, [.5, 0., -.5, 0.])
    np.testing.assert_array_equal(learner.buffer.returns, [1., 0., -1., 0.])


def test_q_only_no_actor_aux_heads(tmp_path):
    import gd
    cfg = HistoryPPOConfig(q_cv=True, snapshot_greedy=True, critic_rank_layers=1,
                           critic_rank_width=16, critic_rank_heads=2, num_envs=2,
                           steps_per_update=120, epochs=1, width=16, layers=1)
    trainer = HistoryTrainer(cfg, tmp_path)
    critic = trainer.critic
    obs = torch.zeros(2, gd.OBS_DIM)
    hidden = torch.zeros(2, 162)
    cand = torch.zeros(3, gd.ACT_DIM)
    v = critic(obs, hidden)
    q = critic.forward_all(obs, hidden, cand, torch.tensor([1, 2]))
    assert torch.equal(q, v[[0, 1, 1]])
    q.sum().backward()
    assert all(p.grad is None for p in critic.rank_encoder.parameters())
    assert all(p.grad is None for p in critic.head.parameters())
    assert trainer.update()["q_cv_loss"] > 0


def test_audit_gradient_and_optimum():
    from eval.q_cv_audit import gradient_gram, optimal

    actor = torch.nn.Linear(2, 1, bias=False)
    logp = actor(torch.eye(2)).flatten().log_softmax(0)
    gram = gradient_gram(actor, logp, [0, 1])
    scores = torch.eye(2) - logp.detach().exp()[None]
    np.testing.assert_allclose(gram, (scores @ scores.T).numpy(), atol=1e-7)
    factors = np.array([[.2, 1., 0.], [.4, 0., 1.]])
    np.testing.assert_allclose(optimal(factors.T @ factors), [.2, .4])


@pytest.mark.parametrize("deep", [False, True])
def test_batched_q_audit(tmp_path, monkeypatch, deep):
    import json
    from eval import q_cv_audit as audit

    original_fit = audit.fit
    def check_fit(runner, args):
        critic, reference, stats = original_fit(runner, args)
        for p, base in zip(reference.rank_encoder.parameters(), runner.critic.rank_encoder.parameters()):
            assert torch.equal(p, base)
        if deep:
            assert any(not torch.equal(p, base) for p, base in zip(
                critic.rank_encoder.layers[-1].parameters(), reference.rank_encoder.layers[-1].parameters()))
        return critic, reference, stats

    monkeypatch.setattr(audit, "fit", check_fit)
    path = tmp_path / "audit.json"
    flags = ["--audit-deep-q", "--fit-unfreeze-last-block"] if deep else []
    audit.main(["--tiny", "--fit-rounds", "4", "--fit-epochs", "5", "--fit-batch-size", "64",
                "--fit-val-rounds", "2", "--rollout-batch", "3", "--calibration", "2",
                "--test", "4", "--pairs", "1", "--reruns", "2", "--output", str(path), *flags])
    result = json.loads(path.read_text())
    for key in ("pred_gap_mean", "true_gap_mean", "gap_scale_ratio", "gap_pearson_r",
                "gap_sign_acc", "action_gap_spearman", "unclamped_alpha_future",
                "unclamped_alpha_current", "future_only_optimal_alpha", "future_only_clamped_alpha",
                "future_only_d", "future_only_d_interval95", "fit_train_mse_start",
                "fit_train_mse_end", "fit_val_mse_best", "fit_delta_std"):
        assert np.isfinite(result[key]).all(), key
    history = result["fit_val_history"]
    assert len(history) == 5
    best = min(history, key=lambda row: row["mse"])
    assert result["fit_selected_epoch"] == best["epoch"]
    assert result["fit_val_mse_best"] == best["mse"]
    gaps = np.asarray(result["ranking"])[:, 0] - np.asarray(result["ranking"])[:, 1]
    np.testing.assert_allclose([result["pred_gap_mean"], result["true_gap_mean"]],
                               np.abs(gaps).mean(axis=0))
    gram = np.mean(result["test_grams"], axis=0)
    a = np.clip(result["future_only_optimal_alpha"], 0, 1)
    assert result["future_only_clamped_alpha"] == a
    assert result["future_only_d"] == pytest.approx((2*a*gram[0, 1] - a*a*gram[1, 1]) / gram[0, 0])
    assert len(result["future_only_d_interval95"]) == 2
