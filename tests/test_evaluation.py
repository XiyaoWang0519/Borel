"""Evaluation contracts: paired units, fixed hands, legal probes and inference."""
from collections import Counter
import random

import gd
import pytest

from eval.arena import evaluate_matches, wilson_interval
from eval.duplicate import (RoundScore, bootstrap_interval, deal_set_sha256, evaluate_duplicates,
                            generate_deals, play_duplicate, play_round)
from eval.policies import GreedyPolicy, RandomPolicy, choose_action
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


def test_deal_sequences_preserve_each_evaluators_draw_order():
    from eval.danlm.rounds import generate_deals as arena_deals
    from eval.q_offline import make_deal
    from eval.tribute import generate_tribute_deals

    # Six ordered deals from seed 1 before sharing the shuffle. The arena
    # consumes a tribute draw even at 0.0. The tribute audit draws order first.
    assert deal_set_sha256(generate_deals(6, 1)) == (
        "a8c514945541b0920ffd2e8c8b1e840f53ad9c0379cb3a078641b80234ace6a7")
    assert deal_set_sha256(arena_deals(6, 1, 0.0)) == (
        "8c36b726f481911936e01fc86317cb969d8b41c93c1c0d9a3cc693b9ee5ac44c")
    assert deal_set_sha256(generate_tribute_deals(6, 1)) == (
        "4dd5c8f7845b49011c3418c54f1237480cbf959c04b60d29ef15dcc629bbe4a1")
    rng = random.Random(1)
    assert deal_set_sha256([make_deal(rng, 0.5) for _ in range(6)]) == deal_set_sha256(arena_deals(6, 1))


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


def test_bootstrap_keeps_large_resamples_in_complete_bounded_blocks():
    from eval.duplicate import bootstrap_blocks

    assert list(bootstrap_blocks(203, 10_000)) == [slice(0, 100), slice(100, 200), slice(200, 203)]
    assert list(bootstrap_blocks(2, 1_000_001)) == [slice(0, 1), slice(1, 2)]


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
