"""Focused CPU contracts for Borel 3 online 1-ply critic distillation."""
from dataclasses import replace
import math

import gd
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from train import ckpt
from train.borel3.critic_teacher import (CriticTarget, _advance_forced,
                                         critic_distill_loss, evaluate_critic_targets)
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, make_engine
from train.borel3.ppo import Trainer, TrainConfig, chunks, learner_groups
from train.borel3.rollout import collect
from train.public_history import PublicStream
from train.rollout_targets import hidden_counts, team_return

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16)


def make_state(engine, hands, *, leader=0, prev_order=None, level=0):
    deal = gd.DealSpec()
    deal.hands = [[gd.card_id(card) for card in hand] for hand in hands]
    deal.level = level
    deal.team_levels = [level, level]
    deal.owner = -1
    if prev_order is not None:
        deal.prev_order = prev_order
    else:
        deal.leader = leader
    state = gd.MatchState()
    engine.set_deal(state, deal)
    return state


def record_of(state):
    return Table(state, PublicStream(0)).record()


def pass_index(legal):
    return next(i for i, action in enumerate(legal) if action.is_pass)


def terminal_root(engine):
    """Seat 2 finishes with a pair, then a forced pass leaves seat 0 to move."""
    state = make_state(engine, [["S5", "H5"], ["C7"], ["S3", "H3"], ["D6"]], leader=2)
    pair = next(action for action in engine.legal_actions(state) if len(action.cards) == 2)
    engine.apply(state, pair)
    assert state.order[0] == 2
    legal = engine.legal_actions(state)
    assert len(legal) == 1 and legal[0].is_pass
    engine.apply(state, legal[0])
    assert state.phase == gd.Phase.Play and state.to_move == 0
    return state


def sign_root(engine):
    """Seat 1 finishes first; seat 0 can pass (opponent next) or play (partner next)."""
    state = make_state(engine, [["S5", "H5"], ["S3"], ["S6", "H6"], ["C7", "D7"]], leader=1)
    legal = engine.legal_actions(state)
    assert len(legal) == 1
    engine.apply(state, legal[0])
    assert state.order[0] == 1
    for _ in range(2):
        legal = engine.legal_actions(state)
        engine.apply(state, legal[pass_index(legal)])
    assert state.phase == gd.Phase.Play and state.to_move == 0
    return state


class ConstantCritic(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.register_buffer("anchor", torch.zeros(1))
        self.calls = []

    def forward(self, obs, hidden):
        self.calls.append((obs.detach().clone(), hidden.detach().clone()))
        return torch.full((len(obs),), self.value, dtype=torch.float32,
                          device=obs.device) + 0.0 * self.anchor


class MappingCritic(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = values
        self.register_buffer("anchor", torch.zeros(1))

    def forward(self, obs, hidden):
        keys = [obs[i].detach().cpu().numpy().tobytes() for i in range(len(obs))]
        outputs = [self.values[key] for key in keys]
        return torch.tensor(outputs, dtype=torch.float32,
                            device=obs.device) + 0.0 * self.anchor


class RecordingTrainer(Trainer):
    def collect(self):
        self.last_rollout = super().collect()
        return self.last_rollout


def test_advance_forced_skips_forced_actions_and_non_play_phases():
    engine = make_engine()
    # A forced pass chain ending in a forced single play closes the round.
    state = make_state(engine, [["S5"], ["C7"], ["S3", "H3"], ["D6"]], leader=2)
    pair = next(action for action in engine.legal_actions(state) if len(action.cards) == 2)
    engine.apply(state, pair)
    legal = engine.legal_actions(state)
    assert len(legal) == 1 and legal[0].is_pass
    engine.apply(state, legal[0])
    assert state.phase == gd.Phase.Play and state.to_move == 0
    assert len(engine.legal_actions(state)) == 1
    assert _advance_forced(engine, state) == []
    assert state.phase == gd.Phase.RoundEnd
    assert state.order[:2] == [2, 0]

    # Non-Play exchange phases advance greedily to a real Play decision.
    tribute = make_state(engine, [["S3", "H3"], ["S4", "H4"], ["S5", "H5"], ["S6", "H6"]],
                         prev_order=[0, 1, 2, 3])
    assert tribute.phase == gd.Phase.Tribute
    returned = _advance_forced(engine, tribute)
    assert tribute.phase == gd.Phase.Play and len(returned) >= 2
    legal = engine.legal_actions(tribute)
    assert [(a.type, a.cards) for a in returned] == [(a.type, a.cards) for a in legal]

    # A ready Play decision is returned unchanged.
    root = terminal_root(engine)
    before = root.hash()
    legal = _advance_forced(engine, root)
    assert len(legal) == 2 and root.hash() == before


def test_evaluate_critic_targets_terminal_return_and_self_sign():
    engine = make_engine()
    root = terminal_root(engine)
    record = record_of(root)
    root_seat = int(root.to_move)
    legal = engine.legal_actions(root)
    assert len(legal) == 2
    terminal_index = next(i for i, action in enumerate(legal) if len(action.cards) == 2)
    assert legal[terminal_index].cards and not legal[terminal_index].is_pass
    root_logits = np.array([0.0, 2.0], dtype=np.float32)
    critic = ConstantCritic(0.25)
    targets = evaluate_critic_targets(engine, critic, [(7, record, root_logits)],
                                      top_k=4, beta=5.0)
    target = targets[7]
    assert target.actions == (terminal_index, 0)
    values = dict(zip(target.actions, target.values, strict=True))

    expected_child = gd.MatchState.deserialize(record["state"])
    engine.apply(expected_child, legal[terminal_index])
    assert expected_child.phase == gd.Phase.RoundEnd
    expected_return = team_return(engine.end_round(expected_child).seat_return, root_seat)
    assert values[terminal_index] == pytest.approx(expected_return)

    # The other child comes back to the same seat after a forced pass.
    child = gd.MatchState.deserialize(record["state"])
    engine.apply(child, legal[0])
    next_legal = _advance_forced(engine, child)
    assert child.phase == gd.Phase.Play and len(next_legal) >= 2
    assert int(child.to_move) == root_seat
    assert values[0] == pytest.approx(0.25)

    # The critic saw only the non-terminal child, never the terminal state.
    assert len(critic.calls) == 1
    obs, hidden = critic.calls[0]
    assert obs.shape == (1, gd.OBS_DIM) and hidden.shape == (1, 3, 54)
    np.testing.assert_array_equal(obs[0].numpy(), child.observation(root_seat))
    np.testing.assert_array_equal(hidden[0].numpy(), hidden_counts(child, root_seat))

    logits = root_logits.astype(np.float64)
    lse = logits.max() + np.log(np.exp(logits - logits.max()).sum())
    log_pi = logits[list(target.actions)] - lse
    scores = log_pi + 5.0 * np.array([values[a] for a in target.actions])
    expected_probs = np.exp(scores - scores.max())
    expected_probs /= expected_probs.sum()
    np.testing.assert_allclose(target.target_probs, expected_probs, rtol=0, atol=1e-12)


def test_evaluate_critic_targets_signs_opponent_and_partner_children():
    engine = make_engine()
    root = sign_root(engine)
    root_seat = int(root.to_move)
    record = record_of(root)
    legal = engine.legal_actions(root)
    assert len(legal) == 3
    root_logits = np.linspace(-0.5, 0.5, len(legal)).astype(np.float32)
    critic = ConstantCritic(1.5)
    targets = evaluate_critic_targets(engine, critic, [(3, record, root_logits)],
                                      top_k=len(legal), beta=5.0)
    target = targets[3]
    assert set(target.actions) == set(range(len(legal)))
    values = dict(zip(target.actions, target.values, strict=True))
    for index, action in enumerate(legal):
        child = gd.MatchState.deserialize(record["state"])
        engine.apply(child, action)
        next_legal = _advance_forced(engine, child)
        assert child.phase == gd.Phase.Play and len(next_legal) >= 2
        sign = 1.0 if int(child.to_move) % 2 == root_seat % 2 else -1.0
        assert values[index] == pytest.approx(1.5 * sign)
    assert values[pass_index(legal)] == pytest.approx(-1.5)
    singles = [values[i] for i, action in enumerate(legal) if not action.is_pass]
    assert singles and all(value == pytest.approx(1.5) for value in singles)
    assert len(critic.calls) == 1 and len(critic.calls[0][0]) == len(legal)


def test_critic_target_probabilities_kl_regularization_and_top_k():
    engine = make_engine()
    state = make_state(engine, [["S5", "H5"], ["S6", "H6"], ["S7", "H7"], ["S8", "H8"]],
                       leader=0)
    legal = engine.legal_actions(state)
    assert len(legal) == 3
    record = record_of(state)
    root_logits = np.array([0.3, 1.0, -0.2], dtype=np.float32)
    top_k = 2
    top = np.argsort(-root_logits, kind="stable")[:top_k]
    root_seat = int(state.to_move)
    mapping, expected_values = {}, {}
    for rank, candidate in enumerate(top):
        child = gd.MatchState.deserialize(record["state"])
        engine.apply(child, legal[int(candidate)])
        _advance_forced(engine, child)
        assert child.phase == gd.Phase.Play
        next_seat = int(child.to_move)
        sign = 1.0 if next_seat % 2 == root_seat % 2 else -1.0
        critic_value = 2.0 if rank == 0 else -1.0
        mapping[child.observation(next_seat).tobytes()] = critic_value
        expected_values[int(candidate)] = sign * critic_value
    critic = MappingCritic(mapping)
    roots = [(4, record, root_logits)]
    zero = evaluate_critic_targets(engine, critic, roots, top_k=top_k, beta=0.0)[4]
    tuned = evaluate_critic_targets(engine, critic, roots, top_k=top_k, beta=5.0)[4]
    assert zero.actions == tuned.actions == tuple(int(a) for a in top)
    assert len(zero.actions) == top_k < len(legal)
    logits = root_logits.astype(np.float64)
    lse = logits.max() + np.log(np.exp(logits - logits.max()).sum())
    log_pi = logits[top] - lse
    values = np.array([expected_values[int(a)] for a in top], dtype=np.float64)
    np.testing.assert_allclose(zero.values, values)
    np.testing.assert_allclose(tuned.values, values)
    actor_probs = np.exp(logits[top] - logits[top].max())
    actor_probs /= actor_probs.sum()
    np.testing.assert_allclose(zero.target_probs, actor_probs, rtol=0, atol=1e-12)
    scores = log_pi + 5.0 * values
    tuned_probs = np.exp(scores - scores.max())
    tuned_probs /= tuned_probs.sum()
    np.testing.assert_allclose(tuned.target_probs, tuned_probs, rtol=0, atol=1e-12)
    best = int(np.argmax(values))
    assert tuned.target_probs[best] > zero.target_probs[best]


def test_critic_distill_loss_variable_lengths_and_gradients():
    logits = torch.linspace(-1.0, 1.5, 9, requires_grad=True)
    offsets = torch.tensor([0, 3, 5, 9])
    targets = [
        CriticTarget((2, 0), (0.75, 0.25), (0.0, 0.0)),
        CriticTarget((0, 1, 3), (0.2, 0.3, 0.5), (0.0, 0.0, 0.0)),
    ]
    local = [2, 0]
    loss = critic_distill_loss(logits, offsets, local, targets)
    expected = []
    for row, target in zip(local, targets, strict=True):
        start = int(offsets[row])
        selected = logits[start + torch.tensor(target.actions)]
        probs = torch.tensor(target.target_probs)
        expected.append(-(probs * F.log_softmax(selected, dim=-1)).sum())
    torch.testing.assert_close(loss, torch.stack(expected))
    loss.sum().backward()
    assert torch.isfinite(logits.grad).all()
    selected_indices = {int(offsets[row]) + action
                        for row, target in zip(local, targets, strict=True)
                        for action in target.actions}
    for index in range(len(logits)):
        if index not in selected_indices:
            assert not logits.grad[index].any()
    assert sum(float(logits.grad[index].abs()) for index in selected_indices) > 0
    assert critic_distill_loss(logits, offsets, [], []).shape == (0,)


def test_collect_critic_sampling_requires_rng_and_rejects_negative():
    engine = make_engine()
    table = Table.new(engine, 123)
    actor = Borel3Actor(SMALL)
    common = dict(version=0, depth=1, sampler=torch.Generator().manual_seed(1),
                  rng=np.random.default_rng(1), branch_rng=np.random.default_rng(2),
                  branch_points=0, branch_depth=1, finish_share=0.0)
    with pytest.raises(ValueError, match="critic_rng"):
        collect(engine, actor, [table], **common, critic_distill_points=2)
    with pytest.raises(ValueError, match="nonnegative"):
        collect(engine, actor, [table], **common, critic_distill_points=-1,
                critic_rng=np.random.default_rng(3))


END_TO_END = [
    pytest.param(SMALL, dict(seed=17, depth=0, epochs=1, branch_points=0,
                             critic_distill_coef=0.1, critic_distill_points=4),
                 id="scalar"),
    pytest.param(SMALL, dict(seed=17, depth=0, epochs=1, branch_points=0,
                             fast=True, fast_learner=True, early_exit=True,
                             critic_distill_coef=0.1, critic_distill_points=4),
                 id="fast"),
    pytest.param(replace(SMALL, feedback=True),
                 dict(seed=17, depth=0, epochs=1, branch_points=0,
                      critic_distill_coef=0.1, critic_distill_points=4,
                      critic_distill_deep_only=True),
                 id="deep-only-feedback"),
]


@pytest.mark.parametrize("model,settings", END_TO_END)
def test_trainer_critic_distill_update_save_resume(tmp_path, model, settings):
    trainer = RecordingTrainer(model, TrainConfig(**settings))
    metrics = trainer.update()
    rollout = trainer.last_rollout
    assert metrics["replay_error"] < 1e-5
    assert rollout.critic_targets and not rollout.critic_roots
    assert metrics["critic_distill_pairs"] == len(rollout.critic_targets) > 0
    assert metrics["critic_distill_pairs"] <= settings["critic_distill_points"]
    assert math.isfinite(metrics["critic_distill"]) and metrics["critic_distill"] > 0
    if settings.get("critic_distill_deep_only"):
        assert all(rollout.depths[row] == 4 for row in rollout.critic_targets)
    path = tmp_path / "critic.pt"
    trainer.save(path)
    restored = RecordingTrainer.resume(path)
    assert restored.config == trainer.config
    assert restored.config.critic_distill_coef == pytest.approx(0.1)
    assert restored.config.critic_distill_points == 4
    assert (restored.config.critic_distill_deep_only
            is settings.get("critic_distill_deep_only", False))
    left, right = trainer.update(), restored.update()
    assert left == right
    for name in ("actor", "critic", "aux", "optimizer"):
        torch.testing.assert_close(getattr(trainer, name).state_dict(),
                                   getattr(restored, name).state_dict(), rtol=0, atol=0)
    assert torch.equal(trainer.sampler.get_state(), restored.sampler.get_state())


def test_resume_accepts_checkpoints_without_critic_distill_keys(tmp_path):
    trainer = Trainer(SMALL, TrainConfig(seed=5, depth=1, epochs=1))
    path = tmp_path / "new.pt"
    trainer.save(path)
    payload = ckpt.load_checkpoint(path)
    for key in ("critic_distill_coef", "critic_distill_points", "critic_distill_top_k",
                "critic_distill_beta", "critic_distill_deep_only"):
        payload["config"].pop(key)
    legacy = tmp_path / "legacy.pt"
    ckpt.save_checkpoint(legacy, payload)
    restored = Trainer.resume(legacy)
    assert restored.config == trainer.config
    assert set(restored.aux.state_dict()) == set(trainer.aux.state_dict())


@pytest.mark.parametrize("fast", [False, True])
def test_critic_distill_loss_alone_reaches_actor_feedback(fast):
    model = replace(SMALL, feedback=True)
    trainer = Trainer(model, TrainConfig(
        seed=17, tables=1, depth=0, epochs=1, branch_points=0,
        critic_distill_coef=0.1, critic_distill_points=4,
        fast=fast, fast_learner=fast, early_exit=fast))
    rollout = trainer.collect()
    assert rollout.critic_targets
    trainer._advantages(rollout, 0)
    for parameter in [*trainer.actor.parameters(), *trainer.aux.parameters(),
                      *trainer.critic.parameters()]:
        parameter.grad = None
    cfg = trainer.config
    reason = tuple(trainer.actor.reason) if cfg.fast_learner else ()
    found = False
    for group, history in learner_groups(rollout, trainer.actor.history, cfg.fast, reason):
        group_found = False
        for k, rows in chunks(rollout, cfg, group):
            losses = trainer.losses(rollout, rows, k, history)
            if "critic_distill" in losses:
                found = group_found = True
                losses["critic_distill"].backward()
        if group_found and history is not None:
            history.backward()
    assert found
    feedback = trainer.actor.feedback.weight.grad
    assert feedback is not None and torch.isfinite(feedback).all()
    assert feedback.abs().sum() > 0
    actor_grads = [p.grad for p in trainer.actor.parameters() if p.grad is not None]
    assert actor_grads and all(torch.isfinite(g).all() for g in actor_grads)
    assert sum(float(g.abs().sum()) for g in actor_grads) > 0
    # The critic is the frozen teacher for this loss.
    assert all(p.grad is None for p in trainer.critic.parameters())


def test_critic_distill_default_off_and_independent_collection_rng():
    with pytest.raises(ValueError, match="PPO coefficient"):
        TrainConfig(critic_distill_coef=-0.1)
    with pytest.raises(ValueError, match="PPO coefficient"):
        TrainConfig(critic_distill_beta=-0.1)
    with pytest.raises(ValueError, match="critic_distill"):
        TrainConfig(critic_distill_coef=0.1)
    with pytest.raises(ValueError, match="critic_distill"):
        TrainConfig(critic_distill_points=-1)
    with pytest.raises(ValueError, match="critic_distill"):
        TrainConfig(critic_distill_top_k=1)
    base_config = TrainConfig(seed=17, depth=0, epochs=1)
    assert base_config.critic_distill_coef == 0.0
    assert base_config.critic_distill_points == 0
    assert base_config.critic_distill_top_k == 4
    assert base_config.critic_distill_beta == 5.0
    assert not base_config.critic_distill_deep_only

    plain = RecordingTrainer(SMALL, base_config)
    same = RecordingTrainer(SMALL, replace(
        base_config, critic_distill_coef=0.0, critic_distill_points=0,
        critic_distill_top_k=4, critic_distill_beta=5.0, critic_distill_deep_only=False))
    distill = RecordingTrainer(SMALL, replace(
        base_config, critic_distill_coef=0.1, critic_distill_points=4))
    left, right, tuned = plain.collect(), same.collect(), distill.collect()
    assert not left.critic_targets and not left.critic_roots
    assert not right.critic_targets and not right.critic_roots
    assert tuned.critic_targets and not tuned.critic_roots
    left_data, right_data, tuned_data = (
        rollout.buffer.compact() for rollout in (left, right, tuned))
    assert left_data.keys() == right_data.keys() == tuned_data.keys()
    for key in left_data:
        np.testing.assert_array_equal(left_data[key], right_data[key])
        np.testing.assert_array_equal(left_data[key], tuned_data[key])
    assert left.depths == right.depths == tuned.depths
    assert left.pairs == right.pairs == tuned.pairs
    assert torch.equal(plain.sampler.get_state(), same.sampler.get_state())
    assert torch.equal(plain.sampler.get_state(), distill.sampler.get_state())
    assert plain.rng.bit_generator.state == same.rng.bit_generator.state
    assert plain.rng.bit_generator.state == distill.rng.bit_generator.state
    for a, b in zip(plain.tables, distill.tables, strict=True):
        assert a.state.serialize() == b.state.serialize()
        for left_events, right_events in zip(a.stream.arrays(), b.stream.arrays(), strict=True):
            np.testing.assert_array_equal(left_events, right_events)

    first = RecordingTrainer(SMALL, base_config)
    second = RecordingTrainer(SMALL, base_config)
    m1, m2 = first.update(), second.update()
    assert m1 == m2
    assert "critic_distill" not in m1 and "critic_distill_pairs" not in m1
    for name in ("actor", "critic", "aux", "optimizer"):
        torch.testing.assert_close(getattr(first, name).state_dict(),
                                   getattr(second, name).state_dict(), rtol=0, atol=0)
