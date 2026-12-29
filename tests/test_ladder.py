"""Offline checks for a single Botzone seat and the independent opponent."""
import json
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


@pytest.mark.parametrize("count", [8, 9, 10, 11, 512])
def test_seat_bootstrap_preserves_seeded_draws_across_blocks(count):
    import numpy as np
    from eval.pair_stats import bootstrap_interval

    values = np.random.default_rng(18).normal(size=count)
    seats = np.arange(count) % 4
    sizes = np.bincount(seats)[seats]
    # Reference uses each pair's own seat size, including incomplete cycles.
    draws = np.random.default_rng(42).integers(sizes, size=(519, count), dtype=np.int32)
    means = values[draws * 4 + seats].mean(axis=1)
    lo = (1 - 0.95) / 2
    expected = tuple(np.quantile(means, [lo, 1 - lo]))
    assert bootstrap_interval(values, 42, 519, by_seat=True) == expected


def test_ladder_scores_each_lineup_before_resampling_pairs(tmp_path):
    from eval import paired
    from eval.duplicate import bootstrap_interval

    # Seat 0 is always ahead, seat 2 always behind. Drawing whole groups
    # within seat preserves their actual frequencies, even over 10 pairs.
    by_seat = [1, 0, -1, 0] * 2 + [1, 0]
    assert bootstrap_interval(by_seat, by_seat=True) == pytest.approx((.1, .1))
    assert bootstrap_interval(by_seat)[0] < 0
    a, b, c, d = [evaluate(player, partner, ("greedy", "random"), deals=12, seed=13)
                  for partner in ("random", "greedy") for player in ("random", "greedy")]
    paths = []
    for name, data in zip("abcd", [a, b, c, d]):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        paths.append(str(path))
    out = tmp_path / "diff.json"
    assert paired.main([*paths[:2], "--also", *paths[2:], "--output", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["common_deals"] == 12
    assert result["pair_score_difference"]["mean"] == pytest.approx(
        (a["pairs"]["score"] - b["pairs"]["score"] + c["pairs"]["score"] - d["pairs"]["score"]) / 2)
    # Two hypothetical lineups with exactly opposite effects cannot have
    # any uncertainty in their average, even when each effect is noisy.
    left = paired.lineup_scores([a, dict(c, duplicates=b["duplicates"], pairs=b["pairs"])])
    right = paired.lineup_scores([b, dict(d, duplicates=a["duplicates"], pairs=a["pairs"])])
    assert a["pairs"]["score"] != b["pairs"]["score"]
    for diff in (compare(left, right), compare(left, left)):
        for key in ("difference", "pair_score_difference", "round_win_rate_difference"):
            assert diff[key]["bootstrap_95_ci"] == [0, 0]
    for bad in (a, d, dict(c, seed=7), dict(c, pairing="same_hands"), dict(c, partner="copy"),
                dict(c, candidate={**a["candidate"], "sha256": "9" * 64})):
        with pytest.raises(ValueError):
            paired.lineup_scores([a, bad])


def test_ladder_seat_swap_and_pairing():
    def play(candidate, partner, first="greedy", second="greedy"):
        return evaluate(candidate, partner, (first, second), deals=7, seed=13, same_hands=True)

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
    tied["duplicates"]["results"][0]["first"]["order"] = []
    with pytest.raises(ValueError, match="finishing order"):
        deal_scores(tied)
    with pytest.raises(ValueError, match="pair score"):
        deal_scores(dict(b, pairs={"score": -1}))
    with pytest.raises(ValueError, match="without tribute"):
        deal_scores(dict(b, tribute=True))
    b["opponents"][0] = {"name": "weights.pt", "sha256": None}
    with pytest.raises(ValueError, match="weight digest"):
        deal_scores(b)
    del b["opponents"][0]["sha256"]
    with pytest.raises(ValueError, match="weight digest"):
        deal_scores(b)


def test_ladder_redeals_and_reverses_actual_seats(monkeypatch):
    from eval import ladder
    from eval.duplicate import play_round_seats

    seen = []

    def record(engine, state, players, seed):
        assert state.to_move == 0 and state.level == 0
        hands = [state.hand(seat) for seat in range(4)]
        result = play_round_seats(engine, state, players, seed)
        seen.append((hands, players, result))
        return result

    monkeypatch.setattr(ladder, "play_round_seats", record)
    arms = evaluate("random", "greedy", ("greedy", "greedy"), deals=8, seed=13)
    positions = []
    for i, value in enumerate(arms["duplicates"]["pair_scores"]):
        first, second = seen[2 * i:2 * i + 2]
        assert first[0] != second[0] and first[1] == second[1][::-1]
        seat, = [s for s, player in enumerate(first[1]) if player.name == "random"]
        positions.append(seat)
        assert (first[2].seat_return[seat] + second[2].seat_return[3 - seat]) / 2 == value
    assert sorted(positions) == sorted(list(range(4)) * 2)
    # Greedy vs itself is a guaranteed draw only under fixed hands.
    report = evaluate("greedy", None, ("greedy", "greedy"), deals=7, seed=13)
    assert report["pairing"] == "reverse_redeal"
    assert report["pairs"]["draws"] < 7
    scores = deal_scores(report)
    assert compare(scores, scores)["pair_score_difference"]["mean"] == 0
    with pytest.raises(ValueError, match="opponent"):
        compare(scores, deal_scores({**report, "pairing": "same_hands"}))


@pytest.mark.parametrize("same_hands", [False, True])
def test_batched_ladder_replays_each_scalar_leg(tmp_path, single_thread, same_hands):
    from tests.support.grid import config
    from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint

    actor, critic = fresh_player(config().policy_config(), 23)
    path = tmp_path / "grid.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="t", seed=23))
    # One model plays two adjacent seats. Cross a partial wave and all four
    # starting seats, leaving the reference's absolute-seat observations intact.
    args = (str(path), "greedy", ("greedy", str(path)), 5, 13)
    scalar = evaluate(*args, same_hands=same_hands)
    batch = evaluate(*args, same_hands=same_hands, batch_size=3)
    assert batch["evaluator"] == dict(backend="batched", batch_size=3, device="cpu",
                                     workers=1, kv_cache=True)
    assert scalar["evaluator"]["backend"] == "scalar" and not scalar["evaluator"]["kv_cache"]
    assert batch["duplicates"] == scalar["duplicates"]
    assert batch["pairs"] == scalar["pairs"]
    assert compare(deal_scores(batch), deal_scores(scalar))["deals_with_different_score"] == 0


def test_batched_ladder_requires_a_supported_lineup():
    args = ("greedy", None, ("greedy", "greedy"), 7, 13)
    assert evaluate(*args, batch_size=2)["duplicates"] == evaluate(*args)["duplicates"]
    for extra in (dict(device="cuda"), dict(batch_size=0), dict(batch_size=1, workers=2),
                  dict(batch_size=2, device="cuda")):
        with pytest.raises(ValueError):
            evaluate(*args, **extra)
    for other in ("random", "danlm", "guandan-rl"):
        with pytest.raises(ValueError, match="batched ladder"):
            evaluate("greedy", other, ("greedy", "greedy"), 2, 3, batch_size=2)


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
