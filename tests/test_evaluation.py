"""Evaluation contracts: paired units, fixed hands, legal probes and inference."""
from collections import Counter
from dataclasses import asdict
import random

import gd
import numpy as np
import pytest

from eval.arena import evaluate_matches, wilson_interval
from eval.duplicate import (RoundScore, bootstrap_interval, evaluate_duplicates,
                            generate_deals, play_duplicate, play_round)
from eval.policies import GreedyPolicy, ModelPolicy, RandomPolicy, choose_action, load_policy
from eval.probes import build_probes


def test_fixed_deals_are_repeatable_complete_double_decks():
    first, again = generate_deals(6, seed=42), generate_deals(6, seed=42)
    for left, right in zip(first, again):
        assert left.hands == right.hands
        assert (left.level, left.leader) == (right.level, right.leader)
        assert all(len(hand) == 27 for hand in left.hands)
        assert Counter(card for hand in left.hands for card in hand) == Counter({c: 2 for c in range(54)})
        assert left.owner == -1
    assert generate_deals(1, seed=43)[0].hands != first[0].hands
    assert all(d.level == 12 for d in generate_deals(3, seed=1, level=12))


def test_duplicate_swaps_policies_without_rotating_deal(monkeypatch):
    from eval import duplicate

    deal = generate_deals(1, seed=19)[0]
    observed = []

    def record(engine, state, policies, seed):
        observed.append(([state.hand(seat) for seat in range(4)], state.to_move,
                         state.level, tuple(p.name for p in policies), seed))
        return RoundScore((0, 1, 2, 3), 0, 2, (2, -2, 2, -2), 0)

    monkeypatch.setattr(duplicate, "play_round", record)
    result = play_duplicate(deal, GreedyPolicy(), RandomPolicy(), seed=83)
    assert len(observed) == 2
    assert observed[0][:3] == observed[1][:3] == (deal.hands, deal.leader, deal.level)
    assert observed[0][3] == ("greedy", "random")
    assert observed[1][3] == ("random", "greedy")
    assert observed[0][4] == observed[1][4] == 83
    assert result.pair_difference == 0


def test_duplicate_self_play_cancels_exactly_and_order_reversal_negates():
    deals = generate_deals(4, seed=2)
    random_policy, greedy = RandomPolicy(), GreedyPolicy()
    for deal in deals:
        same = play_duplicate(deal, random_policy, random_policy, seed=55)
        assert same.first == same.swapped
        assert same.levels_per_round == 0
        ab = play_duplicate(deal, greedy, random_policy, seed=55)
        ba = play_duplicate(deal, random_policy, greedy, seed=55)
        assert ab.pair_difference == -ba.pair_difference
        assert ab.levels_per_round == ab.pair_difference / 2


def test_paired_bootstrap_and_report_use_deals_as_sampling_units():
    assert bootstrap_interval([2, 2, 2], samples=100) == (2, 2)
    assert bootstrap_interval([-3, -1, 0, 2, 3], seed=8, samples=500) == bootstrap_interval(
        [-3, -1, 0, 2, 3], seed=8, samples=500)
    report = evaluate_duplicates(RandomPolicy(), RandomPolicy(), generate_deals(4, seed=4),
                                 seed=3, bootstrap_samples=100)
    assert report["rounds"] == 8
    assert report["pair_scores"] == [0, 0, 0, 0]
    assert report["bootstrap_95_ci"] == [0, 0]
    assert report["banker_rate"] == 0.5
    assert report["double_win_rate"] == report["opponent_double_win_rate"]
    with pytest.raises(ValueError):
        bootstrap_interval([])


def test_match_wilson_extremes_and_known_midpoint():
    lower, upper = wilson_interval(50, 100)
    assert lower == pytest.approx(0.4038315304)
    assert upper == pytest.approx(0.5961684696)
    assert wilson_interval(0, 10)[0] == pytest.approx(0)
    assert wilson_interval(10, 10)[1] == pytest.approx(1)
    assert wilson_interval(10, 10)[0] < 1
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_full_matches_terminate_and_alternate_agent_seats():
    report = evaluate_matches(GreedyPolicy(), RandomPolicy(), count=4, seed=37)
    assert [r["agent_team"] for r in report["results"]] == [0, 1, 0, 1]
    assert [r["seed"] for r in report["results"]] == [37, 38, 39, 40]
    assert report["rounds"] == sum(r["rounds"] for r in report["results"])
    assert report["wins"] == sum(r["agent_won"] for r in report["results"])
    assert all(r["winner"] in (0, 1) and r["rounds"] > 0 for r in report["results"])
    assert 0 <= report["double_win_rate"] <= report["banker_rate"] <= 1
    with pytest.raises(RuntimeError, match="exceeded"):
        evaluate_matches(GreedyPolicy(), GreedyPolicy(), count=1, max_rounds=1)


def test_net_level_metric_uses_zero_return_for_failed_owned_a_round():
    deal = gd.DealSpec()
    deal.hands = [gd.cards(hand) for hand in ("S3", "S4", "S2 D2", "S5")]
    deal.level = 12
    deal.team_levels = [12, 5]
    deal.owner = 0
    deal.leader = 0
    state = gd.MatchState()
    engine = gd.Engine()
    engine.set_deal(state, deal)
    score = play_round(engine, state, (GreedyPolicy(), GreedyPolicy()))
    assert score.order == (0, 1, 3, 2)
    assert score.winning_team == 0 and score.gain == 1
    assert score.net_gain(0) == score.net_gain(1) == 0
    assert state.fails == [1, 0] and state.winner == -1


def test_invalid_policy_choice_is_not_silently_clamped():
    class BadPolicy:
        name = "bad"

        def select(self, engine, state, actions, rng):
            return len(actions)

    probe = build_probes()[0]
    with pytest.raises(ValueError, match="outside legal set"):
        choose_action(BadPolicy(), probe.engine, probe.state, random.Random(0))
    with pytest.raises(RuntimeError, match="exceeded"):
        play_round(probe.engine, probe.state, (GreedyPolicy(), RandomPolicy()), max_decisions=0)


def test_model_policy_supplies_only_actor_observation_and_ragged_candidates():
    torch = pytest.importorskip("torch")

    class SpyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = None

        def score_candidates(self, obs, cand, offsets, phase):
            self.seen = (obs.clone(), cand.clone(), offsets.clone(), phase.clone())
            return torch.arange(len(cand), dtype=torch.float32, device=cand.device)

    model = SpyModel()
    policy = ModelPolicy(model)
    probe = build_probes()[0]
    actions = probe.engine.legal_actions(probe.state)
    chosen = policy.select(probe.engine, probe.state, actions, random.Random(0))
    assert chosen == len(actions) - 1
    obs, cand, offsets, phase = model.seen
    np.testing.assert_array_equal(obs.numpy()[0], probe.state.observation(probe.state.to_move))
    assert cand.shape == (len(actions), gd.ACT_DIM)
    assert offsets.tolist() == [0, len(actions)]
    assert phase.tolist() == [int(gd.Phase.Play)]
    assert not model.training
    soft_policy = ModelPolicy(model, margin=1.0)
    picks = [soft_policy.select(probe.engine, probe.state, actions, random.Random(seed))
             for seed in range(20)]
    assert set(picks) == {len(actions) - 2, len(actions) - 1}
    assert soft_policy.select(probe.engine, probe.state, actions, random.Random(8)) == picks[8]
    with pytest.raises(ValueError, match="margin"):
        ModelPolicy(model, margin=-1)
    tribute = build_probes()[-1]
    model.seen = None
    choice = policy.select(tribute.engine, tribute.state,
                           tribute.engine.legal_actions(tribute.state), random.Random(0))
    assert model.seen is None
    assert tribute.good(tribute.engine.legal_actions(tribute.state)[choice])


def test_training_checkpoint_loads_into_evaluation_policy(tmp_path):
    torch = pytest.importorskip("torch")
    from train.ckpt import rng_state, save_checkpoint
    from train.model import GuandanModel, ModelConfig

    config = ModelConfig(obs_dim=gd.OBS_DIM, act_dim=gd.ACT_DIM,
                         state_width=8, state_layers=1, action_width=8,
                         action_layers=1, fusion_width=8, fusion_layers=1)
    model = GuandanModel(config)
    path = tmp_path / "agent.pt"
    save_checkpoint(path, {"model_config": asdict(config), "model": model.state_dict(),
                           "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
                           "config": {}, "progress": {}, "rng": rng_state(np.random.default_rng(0))})
    policy = load_policy(str(path))
    assert policy.name.startswith("agent.pt@")
    assert load_policy(str(path)).name == policy.name
    for expected, restored in zip(model.parameters(), policy.model.parameters()):
        torch.testing.assert_close(expected, restored)
    probe = build_probes()[0]
    actions = probe.engine.legal_actions(probe.state)
    expected = ModelPolicy(model).select(probe.engine, probe.state, actions, random.Random(0))
    assert policy.select(probe.engine, probe.state, actions, random.Random(0)) == expected
    with torch.no_grad():
        next(model.parameters()).add_(1)
    save_checkpoint(path, {"model_config": asdict(config), "model": model.state_dict(),
                           "optimizer": {}, "config": {}, "progress": {}, "rng": {}})
    assert load_policy(str(path)).name != policy.name

