"""Offline checks for a single Botzone seat and the independent opponent."""
import random
from types import SimpleNamespace

import gd
import pytest

from eval.duplicate import generate_deals
from eval.history_events import apply_and_observe
from eval.ladder import evaluate, pair_stats
from eval.paired import compare, deal_scores


def test_pairs_score_the_sum_not_the_first_finisher():
    # +1/-3, +2/-2 and +3/-1 each win one leg, with different results.
    stats = pair_stats([-1, 0, 1], 17)
    assert (stats["wins"], stats["draws"], stats["losses"]) == (1, 1, 1)
    assert stats["score"] == 0.5
    assert pair_stats([0] * 20, 17)["bootstrap_95_ci"] == [0.5, 0.5]


def test_ladder_seat_swap_and_pairing():
    def play(candidate, partner, first="greedy", second="greedy"):
        return evaluate(candidate, partner, (first, second), deals=7, seed=13)

    tied = play("greedy", None)
    assert tied["pairs"]["draws"] == 7
    assert tied["duplicates"]["pair_scores"] == [0] * 7
    a = play("random", "greedy")
    b = play("greedy", None, "random", "greedy")
    assert a["deal_set_sha256"] == b["deal_set_sha256"]
    assert a["duplicates"]["pair_scores"] == [-v for v in b["duplicates"]["pair_scores"]]
    assert a["pairs"]["wins"] == b["pairs"]["losses"]
    diff = compare(deal_scores(a), deal_scores(play("greedy", "greedy")))
    assert diff["common_deals"] == 7
    assert diff["pair_score_difference"]["mean"] == pytest.approx(a["pairs"]["score"] - 0.5)
    for other in [b, play("random", "random")]:
        with pytest.raises(ValueError, match="opponent"):
            compare(deal_scores(a), deal_scores(other))
    tied["duplicates"]["results"][0]["first"]["winning_team"] ^= 1
    with pytest.raises(ValueError, match="finishing order"):
        deal_scores(tied)
    b["opponents"][0] = {"name": "weights.pt", "sha256": None}
    with pytest.raises(ValueError, match="weight digest"):
        deal_scores(b)


def test_mask_only_the_duplicate_plain_reading_of_a_natural_flush():
    from eval.guandan_rl import GuandanRL, move_key

    deal = generate_deals(1, seed=11, level=0)[0]
    cards = [4, 8, 12, 16, 20]
    pool = [c for c in range(54) for _ in range(2)]
    for c in cards:
        pool.remove(c)
    pool = cards + pool
    deal.hands = [pool[i:i+27] for i in range(0, 108, 27)]
    deal.leader = 0
    engine = gd.Engine(gd.RuleConfig.botzone())
    state = gd.MatchState()
    engine.set_deal(state, deal)
    actions = engine.legal_actions(state)
    flush = next(a for a in actions if a.type == "StraightFlush" and a.cards == cards)
    invalid = (5, flush.key, cards)
    player = GuandanRL.__new__(GuandanRL)
    player.view = lambda seat, hand: None
    player.masked_straights = 0
    player.agent = SimpleNamespace(choose=lambda _: invalid, evaluate=lambda _: [
        (invalid, .9), (move_key(actions[-1]), .07), (move_key(actions[0]), .03)])
    assert player.select(engine, state, actions, random.Random()) == len(actions) - 1
    assert player.masked_straights == 1
    player.agent.choose = lambda _: (5, flush.key, [4, 8, 12, 16, 21])
    with pytest.raises(ValueError, match="not offered"):
        player.select(engine, state, actions, random.Random())


def test_public_low_wilds_are_replayed_at_the_declared_power(single_thread):
    pytest.importorskip("guandan._core")
    from eval.guandan_rl import GuandanRL
    player = GuandanRL()
    for count in (1, 2):
        for key in range(1, 13):
            player.plays = [(0, (count, key, (1,) * count))]
            game = player.view(1, list(range(4, 31)))
            assert game.history()[-1][1:3] == (count, key)


def test_guandan_rl_replay_matches_native_game(single_thread):
    """Compare every input and action with native play, not just a final score."""
    core = pytest.importorskip("guandan._core")
    from eval.guandan_rl import GuandanRL, move_key
    player = GuandanRL()
    engine = gd.Engine(gd.RuleConfig.botzone())
    engine.auto_pass = False
    for deal in generate_deals(4, seed=112, level=0):
        state = gd.MatchState()
        engine.set_deal(state, deal)
        game = core.Game(0)
        game.set_view([0, 0], -1, 0, deal.hands, deal.leader)
        player.start_match()
        while state.phase == gd.Phase.Play:
            seat = state.to_move
            assert seat == game.current
            assert player.view(seat, state.hand(seat)).encode() == game.encode()
            actions = engine.legal_actions(state)
            index = player.select(engine, state, actions, random.Random(1))
            action = actions[index]
            kind, key, cards = player.agent.choose(game)
            assert move_key(action) == (kind, key, tuple(sorted(cards)))
            game.apply(kind, key, cards)
            apply_and_observe(engine, state, action, [player])
        assert tuple(engine.end_round(state).order[:2]) == tuple(game.last_result()[0][:2])
