"""Q-boosting offline check (``eval/q_offline.py``, ``train/q_boost.py``).

Estimator: reduction to GAE, zero action-sampling variance with an exact Q,
unbiasedness of the score-function term for an arbitrary Q at lambda 1, and
the masking conventions shared with compute_gae. Plumbing: four-seat chains
read each team's own return and flip the other team's values; a rerun from a
stored state depends only on its draws; ``check`` passes on a tiny actor."""
from __future__ import annotations

import itertools

import gd
import numpy as np
import pytest

from train.history_rollout import compute_gae
from train.q_boost import policy_expectation, q_boost_advantages


def test_policy_expectation() -> None:
    assert policy_expectation([0.25, 0.75], [4.0, 0.0]) == 1.0
    with pytest.raises(ValueError):
        policy_expectation([0.5, 0.5], [1.0])


def test_reduces_to_gae_when_q_ignores_the_action() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(5, 9))
    rewards = rng.normal(size=(5, 9))
    dones = np.zeros((5, 9), bool)
    dones[:, -1] = True
    dones[2, 4] = True
    for gamma, lam in ((1.0, 0.95), (0.99, 0.9), (1.0, 0.0), (1.0, 1.0)):
        gae_adv, gae_ret = compute_gae(values, rewards, dones, gamma, lam)
        adv, target = q_boost_advantages(values, values, rewards, dones, gamma, lam)
        np.testing.assert_allclose(adv, gae_adv, atol=1e-5)
        np.testing.assert_allclose(target, gae_ret, atol=1e-5)


def test_lambda_zero_is_the_expected_one_step_residual() -> None:
    q = np.array([[1.0, 2.0, -1.0]])
    v = np.array([[0.5, 1.0, 0.0]])
    rewards = np.array([[0.0, 0.5, 3.0]])
    dones = np.array([[False, False, True]])
    adv, target = q_boost_advantages(q, v, rewards, dones, 1.0, 0.0)
    np.testing.assert_allclose(adv, [[0.0 + 1.0 - 0.5, 0.5 + 0.0 - 1.0, 3.0 - 0.0]], atol=1e-6)
    np.testing.assert_allclose(target, q + (adv - (q - v)), atol=1e-6)


def two_step_game():
    """Step 0: a0 ~ pi0, no reward. Step 1 (state set by a0): a1 ~ uniform, reward r1."""
    pi0 = np.array([0.3, 0.7])
    pi1 = np.array([0.5, 0.5])
    r1 = np.array([[1.0, -1.0], [-3.0, 5.0]])           # r1[a0, a1]
    q1_true = r1                                         # terminal after step 1
    v1_true = q1_true @ pi1
    q0_true = v1_true                                    # Q(s0, a0), no reward at step 0
    return pi0, pi1, r1, q0_true, q1_true, v1_true


def run(q0, q1, pi0, pi1, r1, a0, a1, lam):
    v0 = float(pi0 @ q0)
    v1 = float(pi1 @ q1[a0])
    q = np.array([[q0[a0], q1[a0][a1]]])
    v = np.array([[v0, v1]])
    rewards = np.array([[0.0, r1[a0, a1]]])
    dones = np.array([[False, True]])
    return q_boost_advantages(q, v, rewards, dones, 1.0, lam)[0][0]


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_exact_q_has_no_future_action_noise(lam: float) -> None:
    pi0, pi1, r1, q0, q1, v1 = two_step_game()
    for a0 in range(2):
        advantages = [run(q0, q1, pi0, pi1, r1, a0, a1, lam) for a1 in range(2)]
        # step 0's advantage does not depend on the sampled step-1 action
        assert advantages[0][0] == pytest.approx(advantages[1][0], abs=1e-6)
        assert advantages[0][0] == pytest.approx(q0[a0] - float(pi0 @ q0), abs=1e-6)
    # a V-critic GAE trace, by contrast, carries the sampled a1
    v0_true = float(pi0 @ q0)
    gae = {}
    for a0, a1 in itertools.product(range(2), range(2)):
        values = np.array([[v0_true, v1[a0]]])
        adv, _ = compute_gae(values, np.array([[0.0, r1[a0, a1]]]), np.array([[False, True]]), 1.0, 1.0)
        gae[a0, a1] = adv[0, 0]
    assert gae[0, 0] != pytest.approx(gae[0, 1])


def test_lambda_one_score_function_term_is_unbiased_for_any_q() -> None:
    pi0, pi1, r1, q0_true, q1_true, v1_true = two_step_game()
    rng = np.random.default_rng(3)
    q0 = q0_true + rng.normal(scale=2.0, size=2)         # arbitrary wrong critic
    q1 = q1_true + rng.normal(scale=2.0, size=(2, 2))
    v0 = float(pi0 @ q0)
    for a0 in range(2):
        expected = sum(pi1[a1] * run(q0, q1, pi0, pi1, r1, a0, a1, 1.0)[0] for a1 in range(2))
        # E[A_hat | s0, a0] = Q^pi(s0, a0) - V_critic(s0): a baseline that is a function of s0 only
        assert expected == pytest.approx(q0_true[a0] - v0, abs=1e-6)


def test_padding_and_terminals_match_an_unpadded_trajectory() -> None:
    rng = np.random.default_rng(1)
    q = rng.normal(size=(1, 5))
    v = rng.normal(size=(1, 5))
    rewards = rng.normal(size=(1, 5))
    dones = np.zeros((1, 5), bool)
    dones[0, -1] = True
    adv, target = q_boost_advantages(q, v, rewards, dones, 1.0, 0.95)
    pad = 3
    padded = [np.concatenate([x, np.full((1, pad), 7.0)], axis=1) for x in (q, v, rewards)]
    padded_dones = np.concatenate([dones, np.zeros((1, pad), bool)], axis=1)
    mask = np.concatenate([np.ones((1, 5), bool), np.zeros((1, pad), bool)], axis=1)
    adv_padded, target_padded = q_boost_advantages(*padded, padded_dones, 1.0, 0.95, mask=mask)
    np.testing.assert_allclose(adv_padded[:, :5], adv, atol=1e-6)
    np.testing.assert_allclose(target_padded[:, :5], target, atol=1e-6)
    assert not adv_padded[:, 5:].any() and not target_padded[:, 5:].any()
    # a terminal mid-trajectory cuts the trace
    dones[0, 2] = True
    cut_adv, _ = q_boost_advantages(q, v, rewards, dones, 1.0, 0.95)
    first, _ = q_boost_advantages(q[:, :3], v[:, :3], rewards[:, :3], dones[:, :3], 1.0, 0.95)
    np.testing.assert_allclose(cut_adv[:, :3], first, atol=1e-6)


def test_shape_checks() -> None:
    with pytest.raises(ValueError):
        q_boost_advantages(np.zeros((1, 3)), np.zeros((1, 2)), np.zeros((1, 3)), np.zeros((1, 3), bool))
    with pytest.raises(ValueError):
        q_boost_advantages(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3), bool),
                           mask=np.ones((1, 2), bool))


# ---- four-seat chains and signs -------------------------------------------------------

def test_hidden_counts_match_vecenv_for_every_seat_with_duplicate_faces() -> None:
    from eval.q_offline import hidden_counts as legacy_hidden_counts
    from train.rollout_targets import hidden_counts

    assert legacy_hidden_counts is hidden_counts
    hands = [gd.cards(s) for s in ("S3 S3 D3", "S4 D4 D4", "S5 D5", "S6 D6")]
    engine = gd.Engine()
    for seat in range(4):
        deal = gd.DealSpec()
        deal.hands = hands
        deal.leader = seat
        state = gd.MatchState()
        engine.set_deal(state, deal)
        env = gd.VecEnv(1, num_threads=1)
        env.reset([deal])
        pending = env.pending()
        assert int(pending.seat[0]) == seat
        actual = hidden_counts(state, seat)
        expected = [np.bincount(hands[(seat + rel) % 4], minlength=54) for rel in (1, 2, 3)]
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, pending.hidden_counts[0])


def test_team_return_refuses_a_result_that_is_not_zero_sum() -> None:
    from eval.q_offline import team_return as legacy_team_return
    from train.rollout_targets import team_return

    assert legacy_team_return is team_return
    assert [team_return([2, -2, 2, -2], seat) for seat in range(4)] == [2., -2., 2., -2.]
    with pytest.raises(ValueError):
        team_return([2, 2, 2, 2], 0)
    with pytest.raises(ValueError):
        team_return([2, -2, -2, 2], 0)


def test_four_seat_chain_flips_the_other_teams_values() -> None:
    from eval.q_offline import four_seat_targets, round_estimates

    # seat 0 (team 0) acts, then seat 1 (team 1); team 0 wins 2.
    round_ = {"seat": np.array([0, 1]), "team_return": [2.0, -2.0]}
    v = np.array([0.5, -0.25])          # each value in its own mover's view
    est = round_estimates(round_, v, v, v, lam=0.0)
    # team 0 row: next value is seat 1's -0.25 seen from team 0 = +0.25
    assert est["gae_four"][0] == pytest.approx(0.25 - 0.5)
    assert est["qboost_four"][0] == pytest.approx(0.25 - 0.5)
    # team 1 row: terminal, team 1's own return
    assert est["gae_four"][1] == pytest.approx(-2.0 + 0.25)
    # own-team chains hold one row each: terminal with the own return
    assert est["gae_own"][0] == pytest.approx(2.0 - 0.5)
    assert est["gae_own"][1] == pytest.approx(-2.0 + 0.25)
    targets = four_seat_targets(round_, v, v, lam=0.0)
    np.testing.assert_allclose(targets, [0.25, -2.0], atol=1e-6)


def test_zero_critics_give_every_row_its_own_teams_return() -> None:
    from eval.q_offline import round_estimates

    seats = np.array([2, 3, 0, 1, 2, 3, 0])
    round_ = {"seat": seats, "team_return": [-1.0, 1.0]}
    zero = np.zeros(len(seats))
    est = round_estimates(round_, zero, zero, zero, lam=1.0)
    expected = np.where(seats % 2 == 0, -1.0, 1.0)
    for name, values in est.items():
        np.testing.assert_allclose(values, expected, err_msg=name)


def test_critic_comparison_only_needs_the_two_gae_chains() -> None:
    from eval.q_offline import ESTIMATORS, round_estimates

    round_ = {"seat": [2, 0, 3, 1, 2], "team_return": [-2, 2]}
    v = np.array([0.5, -0.25, 0.1, -1.0, 0.75])
    full = round_estimates(round_, v + 1, v - 1, v, lam=0.7)
    gae = round_estimates(round_, v, v, v, lam=0.7, gae_only=True)
    assert tuple(full) == ESTIMATORS
    assert set(gae) == {"gae_own", "gae_four"}
    for name, values in gae.items():
        np.testing.assert_array_equal(values, full[name])


def test_spearman_ranks_with_resampled_ties() -> None:
    from eval.q_offline import _average_ranks, spearman_corr

    values = np.array([7, -2, 7, 4, 9, -2, 7])
    np.testing.assert_array_equal(_average_ranks(values), [5, 1.5, 5, 3, 7, 1.5, 5])
    assert spearman_corr(values, -values) == pytest.approx(-1.0)
    assert np.isnan(spearman_corr(values, np.ones_like(values)))


def test_inverse_cdf() -> None:
    from eval.q_offline import inverse_cdf

    probs = np.array([0.2, 0.0, 0.5, 0.3])
    assert inverse_cdf(probs, 0.0) == 0
    assert inverse_cdf(probs, 0.19) == 0
    assert inverse_cdf(probs, 0.21) == 2
    assert inverse_cdf(probs, 0.69) == 2
    assert inverse_cdf(probs, 0.71) == 3
    assert inverse_cdf(probs, 0.999999) == 3


# ---- reruns on a tiny actor -----------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    import torch

    from tests.helpers import tiny_config
    from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint

    torch.set_num_threads(1)
    actor, critic = fresh_player(tiny_config(), seed=5)
    path = tmp_path_factory.mktemp("q_offline") / "tiny.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=5))
    return str(path)


def test_check_passes_on_a_tiny_actor(tiny_checkpoint, tmp_path) -> None:
    import json

    from eval.q_offline import main

    out = tmp_path / "check.json"
    code = main(["check", "--checkpoint", tiny_checkpoint, "--deals", "2", "--points-per-deal", "2",
                 "--reruns", "4", "--greedy-probability", "0.5", "--threads", "1",
                 "--no-critic-sign", "--output", str(out)])
    report = json.loads(out.read_text())["checks"]
    assert code == 0, report["failures"]
    assert report["round_replays_identical"] == "2/2"
    assert report["points"] and all(p["replay_repeats_original"] for p in report["points"])
    # an untrained critic carries no sign; the sign check needs a trained one
    assert all(p["mean_return_mover"] == -p["mean_return_opponent"] for p in report["points"])


def test_reruns_differ_only_through_their_draws(tiny_checkpoint) -> None:
    from eval.q_offline import Rerunner, make_deal

    runner = Rerunner(tiny_checkpoint)
    import random

    deal = make_deal(random.Random(3), 0.5)
    original = runner.new_round(deal, (False,) * 4, np.random.default_rng(1), record=True,
                                point_rng=random.Random(0), point_rate=1.0)
    runner.run([original])
    point = original.points[len(original.points) // 3]
    t = point["index"]
    same = [runner.branch(point["state"], point["stream"], (False,) * 4,
                          rng=np.random.default_rng(9)) for _ in range(2)]
    other = runner.branch(point["state"], point["stream"], (False,) * 4,
                          rng=np.random.default_rng(10))
    for b in (*same, other):
        runner.force(b, original.rows[t]["chosen"])
    runner.run([*same, other])
    assert same[0].choices == same[1].choices and same[0].result == same[1].result
    assert other.choices != same[0].choices


def test_forced_branches_match_both_orders_and_leave_the_round_untouched(tiny_checkpoint) -> None:
    import copy
    import random

    from eval.q_offline import Rerunner, make_deal, stream_equal

    runner = Rerunner(tiny_checkpoint)
    deal = make_deal(random.Random(3), 0.5)
    original = runner.new_round(deal, (False,) * 4, np.random.default_rng(1))
    assert runner._advance(original)
    runner.force(original, 0)  # Lead, then pause the original at a real follow decision.
    assert runner._advance(original)
    actions = runner.engine.legal_actions(original.state)
    forced = (next(i for i, a in enumerate(actions) if a.is_pass),
              next(i for i, a in enumerate(actions) if not a.is_pass))
    state_bytes = original.state.serialize()
    stream_before = copy.deepcopy(original.stream)
    original_draws = original.rng.bit_generator.state

    for invalid in (-1, len(actions)):
        with pytest.raises(IndexError, match="outside the legal list"):
            runner.force(original, invalid)
        assert original.choices == [0]
        assert original.state.serialize() == state_bytes
        assert stream_equal(original.stream, stream_before)

    def fresh(choice: int):
        # Share the original RNG deliberately so even one unintended draw is observable.
        branch = runner.branch(state_bytes, original.stream, (True,) * 4, rng=original.rng)
        runner.force(branch, choice)
        assert branch.choices == [choice]
        return branch

    solo = {choice: fresh(choice) for choice in forced}
    for ref in solo.values():
        runner.run([ref])
        assert len(ref.choices) > 1 and ref.result is not None
    assert solo[forced[0]].choices[1:] != solo[forced[1]].choices[1:]
    for order in (forced, forced[::-1]):
        group = [fresh(choice) for choice in order]
        runner.run(group)
        for choice, branch in zip(order, group, strict=True):
            assert branch.choices == solo[choice].choices
            assert branch.result == solo[choice].result
    assert original.state.serialize() == state_bytes
    assert stream_equal(original.stream, stream_before)
    assert original.rng.bit_generator.state == original_draws
