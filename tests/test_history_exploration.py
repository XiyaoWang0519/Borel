"""Exploration floor for learner seats: pi_b = (1 - eps) softmax(logits / T) + eps / n.

Defaults (T = 1, eps = 0, cap = 1) must reproduce the pre-change sampler and
learner bit for bit; otherwise the buffer keeps the target log-probability in
``logp`` and the sampled one in ``behaviour_logp``, and the learner weights
each advantage by min(cap, exp(logp - behaviour_logp)).
"""
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from train.history_model import ExplorationSample, HistoryActor, HistoryPolicyConfig, fresh_player
from train.history_ppo import HistoryPPOConfig, HistoryTrainer, build_parser, config_from_args
from train.history_rollout import HistoryCollector, MatchEventStore, SequenceRolloutBuffer
from test_history_rollout import make_env

CONFIG = HistoryPolicyConfig(width=32, layers=1, heads=4)
LOSS_KEYS = ("policy_total", "value_total", "policy_loss", "value_loss", "entropy",
             "approx_kl", "clip_fraction", "ratio_deviation")


def small_config(**overrides) -> HistoryPPOConfig:
    values = dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90, seed=3,
                  updates=1, epochs=1, minibatch_matches=2)
    values.update(overrides)
    return HistoryPPOConfig(**values)


# ---- pre-change code, copied verbatim (modulo self -> actor/trainer) ----------------

@torch.no_grad()
def pre_change_act(actor, inputs, generator=None, greedy=False, *, encoded=None,
                   max_candidates=None):
    log_probs = actor.candidate_log_probs(inputs, encoded=encoded)
    counts = inputs.counts
    offsets = inputs.offsets
    longest = max_candidates if max_candidates is not None else (int(counts.max()) if len(counts) else 0)
    table = torch.full((inputs.decisions, max(longest, 1)), float("-inf"),
                       device=log_probs.device, dtype=log_probs.dtype)
    local = torch.arange(len(log_probs), device=log_probs.device) - offsets[:-1][inputs.rows]
    table[inputs.rows, local] = log_probs
    if greedy:
        choice = table.argmax(1)
    else:
        uniform = torch.rand(table.shape, generator=generator, device=table.device,
                             dtype=table.dtype).clamp_min(1e-12)
        gumbel = -(-uniform.log()).log()
        choice = (table + gumbel).argmax(1)
    chosen = table.gather(1, choice[:, None])[:, 0]
    return choice, chosen


def pre_change_minibatch_loss(trainer, rows):
    cfg = trainer.config
    buffer = trainer.buffer
    log_prob, entropy = trainer.recompute_log_probs(rows)
    old = torch.as_tensor(buffer.compact()["logp"][rows], device=trainer.device)
    advantage = torch.as_tensor(buffer.advantage[rows], device=trainer.device)
    returns = torch.as_tensor(buffer.returns[rows], device=trainer.device)
    log_ratio = log_prob - old
    ratio = log_ratio.exp()
    if cfg.normalize_advantages and len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    clipped = torch.minimum(ratio * advantage,
                            ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage)
    surrogate = -clipped.mean()
    policy_total = surrogate - cfg.entropy * entropy.mean()
    data = buffer.compact()
    obs = torch.as_tensor(data["obs"][rows], device=trainer.device)
    hidden = torch.as_tensor(data["hidden"][rows], device=trainer.device)
    value_loss = F.mse_loss(trainer.critic(obs, hidden), returns)
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
        ratio_deviation = (ratio - 1).abs().max()
    return {"policy_total": policy_total, "value_total": cfg.value_coef * value_loss,
            "policy_loss": surrogate, "value_loss": value_loss, "entropy": entropy.mean(),
            "approx_kl": approx_kl, "clip_fraction": clip_fraction,
            "ratio_deviation": ratio_deviation}


# ---- fixtures -------------------------------------------------------------------

def collect(steps=60, temperature=1.0, epsilon=0.0, seed=7, **kwargs):
    actor, _ = fresh_player(CONFIG, 5)
    store, buffer = MatchEventStore(), SequenceRolloutBuffer()
    collector = HistoryCollector(make_env(), actor, store, buffer,
                                 torch.Generator().manual_seed(seed), record_choices=True,
                                 temperature=temperature, epsilon=epsilon, **kwargs)
    stats = collector.collect(steps)
    return actor, store, buffer, collector, stats


@pytest.fixture(scope="module")
def real_inputs():
    actor, store, buffer, _, _ = collect(40)
    inputs, _ = buffer.decision_inputs(np.arange(min(len(buffer), 64)), store, "cpu")
    assert int(inputs.counts.max()) > 8
    return actor, inputs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_default_act_and_explore_match_pre_change_sampler(real_inputs, seed):
    actor, inputs = real_inputs
    generators = [torch.Generator().manual_seed(seed) for _ in range(3)]
    before_choice, before_logp = pre_change_act(actor, inputs, generators[0])
    choice, logp = actor.act(inputs, generators[1])
    sample = actor.explore(inputs, generators[2])
    assert isinstance(sample, ExplorationSample)
    for c, l in ((choice, logp), (sample.choice, sample.logp)):
        assert torch.equal(c, before_choice) and torch.equal(l, before_logp)
    assert torch.equal(sample.behaviour_logp, sample.logp)
    assert not sample.uniform_pick.any()
    # Same random-stream consumption: one Gumbel table, nothing more.
    assert torch.equal(generators[0].get_state(), generators[1].get_state())
    assert torch.equal(generators[0].get_state(), generators[2].get_state())
    greedy = actor.act(inputs, greedy=True)
    assert all(torch.equal(a, b) for a, b in zip(greedy, pre_change_act(actor, inputs, greedy=True)))


def test_default_collector_matches_pre_change_sampler(monkeypatch):
    _, _, new_buffer, new, _ = collect(80)

    def patched(self, inputs, generator=None, *, temperature=1.0, epsilon=0.0, encoded=None,
                max_candidates=None):
        choice, logp = pre_change_act(self, inputs, generator, encoded=encoded,
                                      max_candidates=max_candidates)
        zeros = torch.zeros(len(choice))
        return ExplorationSample(choice, logp, logp, zeros.bool(), zeros)

    monkeypatch.setattr(HistoryActor, "explore", patched)
    _, _, old_buffer, old, _ = collect(80)
    assert len(new.choice_log) == len(old.choice_log)
    for a, b in zip(new.choice_log, old.choice_log):
        np.testing.assert_array_equal(a, b)
    a, b = new_buffer.compact(), old_buffer.compact()
    assert set(a) == set(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert np.array_equal(a["behaviour_logp"], a["logp"])


@pytest.fixture
def single_thread():
    # Multithreaded CPU backward reductions are not bitwise reproducible even
    # for the same loss twice; one thread makes the gradient comparison exact.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_default_learner_loss_is_bitwise_pre_change(tmp_path, single_thread):
    trainer = HistoryTrainer(small_config(), tmp_path)
    trainer.collect()
    data = trainer.buffer.compact()
    assert np.array_equal(data["behaviour_logp"], data["logp"])
    samples = trainer.buffer.finalize(trainer.refresh_values(), trainer.config.gamma,
                                      trainer.config.gae_lambda)
    assert samples > 0
    for rows in trainer.minibatches():
        new = trainer.minibatch_loss(rows)
        old = pre_change_minibatch_loss(trainer, rows)
        for key in LOSS_KEYS:
            assert torch.equal(new[key], old[key]), key
        assert float(new["behaviour_weight_mean"]) == 1.0
        assert float(new["behaviour_weight_cap_fraction"]) == 0.0
        grads = []
        for terms in (new, old):
            trainer.actor.zero_grad(set_to_none=True)
            terms["policy_total"].backward()
            grads.append([p.grad.clone() for p in trainer.actor.parameters()])
        assert all(torch.equal(x, y) for x, y in zip(*grads))
    line = trainer.learn()
    assert line["behaviour_weight_mean"] == 1.0 and line["behaviour_weight_cap_fraction"] == 0.0


# ---- 2. behaviour log-probabilities -------------------------------------------------

CHI2_999 = {2: 13.82, 3: 16.27}   # 99.9% quantiles of chi-square with k - 1 dof


def test_snapshot_seats_sample_exactly_as_before(monkeypatch):
    actor, _ = fresh_player(CONFIG, 5)
    frozen, _ = fresh_player(CONFIG, 6)
    calls = {"act": 0}
    real_act = frozen.act

    def spy_act(inputs, generator=None, greedy=False, **kwargs):
        assert not greedy and set(kwargs) <= {"encoded", "max_candidates"}
        calls["act"] += 1
        return real_act(inputs, generator, greedy, **kwargs)

    def no_explore(*args, **kwargs):
        raise AssertionError("snapshot seats must not use the exploration floor")

    monkeypatch.setattr(frozen, "act", spy_act)
    monkeypatch.setattr(frozen, "explore", no_explore)
    learner_calls = []
    real_explore = actor.explore

    def spy_explore(*args, **kwargs):
        learner_calls.append((kwargs["temperature"], kwargs["epsilon"]))
        return real_explore(*args, **kwargs)

    monkeypatch.setattr(actor, "explore", spy_explore)
    store, buffer = MatchEventStore(), SequenceRolloutBuffer()
    collector = HistoryCollector(make_env(), actor, store, buffer, torch.Generator().manual_seed(2),
                                 seat_policy=lambda env, match: [0, 1, 1, 1],
                                 resolve_policy={1: frozen}.__getitem__,
                                 temperature=3.0, epsilon=0.5)
    collector.collect(60)
    assert calls["act"] > 0 and learner_calls
    assert set(learner_calls) == {(3.0, 0.5)}
    assert collector.policy_decisions[1] > 0
    assert (buffer.compact()["seat"] == 0).all()


def test_cli_flags_and_validation(tmp_path):
    parser = build_parser()
    defaults = config_from_args(parser.parse_args(["--output", str(tmp_path)]))
    assert (defaults.rollout_temperature, defaults.rollout_epsilon,
            defaults.behaviour_weight_cap) == (1.0, 0.0, 1.0)
    assert defaults == HistoryPPOConfig()
    args = parser.parse_args(["--output", str(tmp_path), "--rollout-temperature", "1.5",
                              "--rollout-epsilon", "0.05", "--behaviour-weight-cap", "2.0"])
    config = config_from_args(args)
    assert (config.rollout_temperature, config.rollout_epsilon,
            config.behaviour_weight_cap) == (1.5, 0.05, 2.0)
    for bad in (dict(rollout_temperature=0.0), dict(rollout_temperature=math.inf),
                dict(rollout_epsilon=-0.1), dict(rollout_epsilon=1.5),
                dict(behaviour_weight_cap=0.0), dict(rollout_temperature=math.nan)):
        with pytest.raises(ValueError):
            HistoryPPOConfig(**bad)


def test_settings_survive_checkpoint_and_resume(tmp_path):
    config = small_config(steps_per_update=40, rollout_temperature=1.25, rollout_epsilon=0.07,
                          behaviour_weight_cap=1.5)
    trainer = HistoryTrainer(config, tmp_path / "run")
    trainer.update()
    path = trainer.save()
    payload = torch.load(path, weights_only=False)
    assert payload["config"]["rollout_temperature"] == 1.25
    assert payload["config"]["rollout_epsilon"] == 0.07
    assert payload["config"]["behaviour_weight_cap"] == 1.5
    resumed = HistoryTrainer(small_config(updates=2), tmp_path / "resumed", resume=path)
    assert resumed.config == HistoryPPOConfig.from_payload(payload["config"], updates=2)
    assert (resumed.config.rollout_temperature, resumed.config.rollout_epsilon,
            resumed.config.behaviour_weight_cap) == (1.25, 0.07, 1.5)
    assert (resumed.collector.temperature, resumed.collector.epsilon) == (1.25, 0.07)
    # Checkpoints written before the exploration floor resume with the defaults.
    old = {k: v for k, v in payload["config"].items()
           if k not in ("rollout_temperature", "rollout_epsilon", "behaviour_weight_cap")}
    legacy = HistoryPPOConfig.from_payload(old)
    assert (legacy.rollout_temperature, legacy.rollout_epsilon,
            legacy.behaviour_weight_cap) == (1.0, 0.0, 1.0)


# ---- 7. buffer layout -----------------------------------------------------------------
