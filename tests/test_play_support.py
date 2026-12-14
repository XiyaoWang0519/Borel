"""The audited endgame and public tribute effects at the production entry points."""
import gd
import numpy as np
import pytest

from eval.botzone import pyengine as pe
from eval.history_policy import HistoryPolicy
from play.server import Game, PlayServer
from train.history_config import HistoryPPOConfig

ENDGAME = ["S5 D5 S9 D9 H7 DT", "SJ DJ", "S8 D8 C8 S3 D3", "SK CK DK"]


def deal(hands, prev=None):
    spec = gd.DealSpec()
    spec.hands = hands
    spec.level = 5
    spec.leader = 0
    if prev:
        spec.prev_order = prev
    return spec


@pytest.mark.parametrize("key", [3, 6])
def test_default_training_row_executes_each_endgame_reading(key):
    spec = deal([gd.cards(h) for h in ENDGAME])
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, spec)
    env = gd.VecEnv(1, actions=HistoryPPOConfig().action_config(), log_public_actions=True)
    env.reset([spec])
    batch = env.pending()
    actions = engine.legal_actions(state)
    target = sorted(gd.cards("S5 D5 S9 D9 H7"))
    choices = {a.key: i for i, a in enumerate(actions) if a.type == "FullHouse" and a.cards == target}
    assert set(choices) == {3, 6}
    i = choices[key]
    np.testing.assert_array_equal(batch.cand[i], engine.encode_action(actions[i], state, 0))
    env.step(np.array([i], dtype=np.int32))
    batch = env.pending()  # resolves forced passes before exposing the next decision
    played = env.drain_public_actions()
    assert (played[0].seat, played[0].action.type, played[0].action.key) == (0, "FullHouse", key)
    if key == 3:
        assert int(batch.seat[0]) == 2
        finish = np.flatnonzero(batch.cand[:, :108].sum(axis=1) == 5)
        assert len(finish) == 1
        env.step(finish.astype(np.int32))
        assert env.drain_public_actions()[0].cards_left == 0
    else:
        assert any(e.seat == 2 and e.forced and e.action.is_pass for e in played)


def test_web_prompts_for_both_full_house_readings():
    game = Game.__new__(Game)
    game.engine = PlayServer.new_engine()
    game.state = gd.MatchState()
    game.engine.set_deal(game.state, deal([gd.cards(h) for h in ENDGAME]))
    cards = gd.cards("S5 D5 S9 D9 H7")
    prompt = game.human_play(cards, None)
    assert [o["label"] for o in prompt["choose"]] == ["三带二（三张 5）", "三带二（三张 9）"]


@pytest.mark.parametrize("jokers,flag", [("SB SB", 1), ("HR HR", 1), ("SB HR", 0)])
def test_full_house_wild_flag_for_natural_joker_pair(jokers, flag):
    hands = [gd.cards("S9 D9 H7 " + jokers), [], [], []]
    state = gd.MatchState()
    gd.Engine().set_deal(state, deal(hands))
    assert state.observation(0)[pe.OBS_WILD_FLAGS + 2] == flag
    rules = gd.RuleConfig.house()
    rules.full_house_joker_pair = False
    assert state.observation(0, rules)[pe.OBS_WILD_FLAGS + 2] == 0
    assert pe.encode_observation(pe.State(hands, 5), 0)[pe.OBS_WILD_FLAGS + 2] == flag


def test_tribute_choice_keeps_spade_straight_flush():
    payer = gd.cards("S4 S5 S6 S8 H5 H6 H7 H8 C2 C2 D2 D2 C3 C3 D3 D3 C4 C4 D4 D4 C5 C5 D5 D5 C6 C6 D6")
    hands = [gd.cards("SJ"), gd.cards("C9"), gd.cards("CJ"), payer]
    spec = deal(hands, [0, 1, 2, 3])
    state = gd.MatchState()
    engine = gd.Engine()
    engine.set_deal(state, spec)
    actions = engine.legal_actions(state)
    assert {gd.card_str(a.cards[0]): engine.encode_action(a, state, 3)[151]
            for a in actions} == {"H8": 0, "S8": 1}
    assert actions[engine.greedy(state)].cards == gd.cards("H8")
    port = pe.State(hands, 5, prev_order=spec.prev_order)
    choices = port.legal_actions()
    assert choices[pe.tribute_choice(port, choices)].cards == gd.cards("H8")


def test_public_return_face_can_be_played_or_kept():
    hands = [gd.cards("D3 SJ"), gd.cards("C9"), gd.cards("CJ"), gd.cards("S3 SB")]
    engine = gd.Engine()
    engine.auto_pass = False
    spec = deal(hands, [0, 1, 2, 3])
    state = gd.MatchState()
    engine.set_deal(state, spec)
    port = pe.State(hands, 5, prev_order=spec.prev_order)
    for face in gd.cards("SB D3"):
        engine.apply(state, next(a for a in engine.legal_actions(state) if a.cards == [face]))
        port.apply(next(a for a in port.legal_actions() if a.cards == [face]))
    singles = [a for a in engine.legal_actions(state) if a.type == "Single"]
    assert {a.cards[0] for a in singles} == set(gd.cards("S3 D3"))
    assert {a.cards[0] for a in port.legal_actions() if a.type == pe.SINGLE} == set(gd.cards("S3 D3"))
    d3 = gd.card_id("D3")
    for action in singles:
        child = gd.MatchState.deserialize(state.serialize())
        engine.apply(child, action)
        assert bool(child.observation(0)[pe.OBS_KNOWN + 2 * 54 + d3]) == (action.cards != [d3])


def test_default_training_pair_choices_and_partner_information():
    hands = [gd.cards(h) for h in ("S9 S9 D9 D9", "S3 SJ", "S4 D4 C6", "SK DA")]
    config = HistoryPPOConfig().action_config()
    assert not config.suit_dedup and not config.prune_dominated_readings
    spec = deal(hands)
    engine = gd.Engine()
    engine.auto_pass = False
    st = gd.MatchState()
    engine.set_deal(st, spec)
    actions = engine.legal_actions(st)
    full = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    assert [a.as_tuple() for a in actions] == [a.as_tuple() for a in full.legal_actions(st)]
    rows = [(i, a) for i, a in enumerate(actions) if a.type == "Pair"]
    assert len(rows) == len({tuple(a.cards) for _, a in rows}) == 3
    observed = set()
    for i, action in rows:
        env = gd.VecEnv(1, 1, actions=config)
        env.reset([spec])
        batch = env.pending()
        np.testing.assert_array_equal(batch.cand[i], engine.encode_action(action, st, 0))
        env.step(np.asarray([i], np.int32))
        child = gd.MatchState.deserialize(st.serialize())
        engine.apply(child, action)
        obs = child.observation(2)
        off = pe.OBS_PLAYED + 108  # seat 2 observes partner seat 0
        observed.add(tuple(int(obs[off + c] + obs[off + 54 + c])
                           for c in gd.cards("S9 D9")))
    assert observed == {(2, 0), (0, 2), (1, 1)}


def test_two_pure_wilds_offer_pair_and_set_completion_flag():
    hands = [gd.cards("H7 H7"), gd.cards("S3"), gd.cards("S4"), gd.cards("S5")]
    state = gd.MatchState()
    engine = gd.Engine()
    engine.set_deal(state, deal(hands))
    # The two wild cards are a pair of any declared power 0 to 12 (RULES.md 4, wild rule 2).
    assert [(a.key, a.cards) for a in engine.legal_actions(state) if a.type == "Pair"] == [
        (key, hands[0]) for key in range(13)]
    assert state.observation(0)[pe.OBS_WILD_FLAGS] == 1
    assert pe.encode_observation(pe.State(hands, 5), 0)[pe.OBS_WILD_FLAGS] == 1


@pytest.mark.parametrize("rules", [gd.RuleConfig.house(), gd.RuleConfig.botzone()])
def test_full_house_with_a_wild_pair_is_one_row(rules):
    # Three fives with both wild cards as the pair: the same five cards and the
    # same triple whatever rank is spoken for the pair, so it is one candidate.
    engine = gd.Engine(rules, gd.ActionConfig.full())
    engine.auto_pass = False
    state = gd.MatchState()
    spec = deal([gd.cards(cards) for cards in ("S5 C5 D5 H7 H7 S2", "S3", "S4", "S6")])
    engine.set_deal(state, spec)
    cards = sorted(gd.cards("S5 C5 D5 H7 H7"))
    actions = engine.legal_actions(state)
    rows = [a for a in actions if a.type == "FullHouse" and a.cards == cards]
    assert len(rows) == 1 and rows[0].key == gd.power(3, 5)
    assert [a.bomb_size for a in actions if a.type == "Bomb" and a.cards == cards] == [5]
    encoding = engine.encode_action(rows[0], state, 0)
    assert not encoding[pe.ACT_BOMB_SIZE:pe.ACT_BOMB_SIZE + 7].any()
    encodings = {engine.encode_action(a, state, 0).tobytes() for a in actions}
    assert len(encodings) == len(actions)


def test_botzone_return_candidates_require_an_original_eligible_card():
    engine = gd.Engine(gd.RuleConfig.botzone(), gd.ActionConfig.full())
    engine.auto_pass = False
    for own, expected in (("SK DT", []), ("SK S4", gd.cards("S4"))):
        state = gd.MatchState()
        hands = [gd.cards(cards) for cards in (own, "S3", "S2", "S4 C2")]
        engine.set_deal(state, deal(hands, [0, 1, 2, 3]))
        payment, = engine.legal_actions(state)
        assert payment.cards == gd.cards("S4")
        engine.apply(state, payment)
        assert int(state.phase) == int(gd.Phase.BackTribute)
        assert [a.cards[0] for a in engine.legal_actions(state)] == expected


@pytest.mark.parametrize("declared, partner_can_follow", [(3, True), (12, False)])
def test_lone_wild_declared_low_lets_the_partner_overtake(declared, partner_can_follow):
    # RULES.md T-ORD-06: H7 declared as a single 5 (power 3) or at the level rank.
    hands = [gd.cards("H7 S3"), gd.cards("S4"), gd.cards("S8 D2"), gd.cards("S6")]
    engine = gd.Engine()
    engine.auto_pass = False
    state = gd.MatchState()
    engine.set_deal(state, deal(hands))
    wild = gd.cards("H7")
    singles = {a.key: a for a in engine.legal_actions(state) if a.type == "Single" and a.cards == wild}
    assert sorted(singles) == list(range(13))
    engine.apply(state, singles[declared])
    assert [a.type for a in engine.legal_actions(state)] == ["Pass"]       # S4 cannot follow
    engine.apply(state, engine.legal_actions(state)[0])
    assert state.to_move == 2
    assert state.observation(2)[pe.OBS_TRICK_TOP + pe.ACT_KEY + declared] == 1
    follows = [a.cards for a in engine.legal_actions(state) if a.type == "Single"]
    assert (gd.cards("S8") in follows) == partner_can_follow


@pytest.mark.parametrize("third, dweller, flags", [(2, 0, [1, 0, 0]), (1, 1, [1, 0, 1]), (0, 2, [0, 0, 1])])
def test_anti_tribute_red_jokers_are_public_holdings(third, dweller, flags):
    # RULES.md 10: an anti-tribute shows which seats held the red jokers.
    red = 53
    rest = [c for c in range(54) for _ in range(2) if c != red]
    pool = rest[54:]
    hands = [rest[:27], [red] * third + pool[:27 - third], rest[27:54], [red] * dweller + pool[27 - third:]]
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, deal(hands, prev=[0, 2, 1, 3]))      # double win by seats 0 and 2
    assert state.to_move == 0
    obs = state.observation(0)
    assert [int(obs[pe.OBS_KNOWN + rel * 54 + red]) for rel in range(3)] == flags
    mirror = pe.State(hands, 5, [5, 5], 0, [0, 2, 1, 3])
    np.testing.assert_array_equal(obs[pe.OBS_KNOWN:pe.OBS_KNOWN + 3 * 54],
                                  pe.encode_observation(mirror, 0)[pe.OBS_KNOWN:pe.OBS_KNOWN + 3 * 54])


def test_insight_reads_every_head_from_the_human_seat():
    import threading
    from collections import Counter

    import torch

    from train.history_model import HistoryPolicyConfig, fresh_player

    torch.set_num_threads(1)
    config = HistoryPolicyConfig(width=32, layers=2, heads=4, action_width=24, fusion_width=24,
                                 critic_width=16, critic_layers=1, response_mode="auxiliary",
                                 aux_heads="next,belief,outcome,lead")
    actor, _ = fresh_player(config, seed=3)
    server = PlayServer.__new__(PlayServer)
    server.policy, server.lock = HistoryPolicy(actor), threading.Lock()
    server.win_mapping = {"intercept": 0.0, "slope": 1.0}
    game = Game(server, seed=7)
    view = game.view()
    assert view["pending"]["kind"] == "play"
    assert sum(view["played"]) == sum(len(e["cards"]) for e in game.events if e["kind"] == "play")
    info = game.insight()
    assert game.insight() is info  # one forward pass per decision
    legal = game.engine.legal_actions(game.state)
    assert len(info["plays"]) == len(legal)
    assert sum(p["prob"] for p in info["plays"]) == pytest.approx(1.0)
    assert all(len(p["lead"]) == 5 and sum(p["lead"]) == pytest.approx(1.0, abs=1e-3)
               for p in info["plays"])
    assert 0.0 < info["win"] < 1.0 and isinstance(info["levels"], float)
    # Projected hands match public sizes and, with the human's hand, never
    # exceed the two copies of any card left after the plays so far.
    assert sorted(info["hands"]) == ["1", "2", "3"]
    seen = Counter(game.state.hand(0)) + Counter({c: n for c, n in enumerate(view["played"])})
    projected = Counter()
    for seat, cards in info["hands"].items():
        assert len(cards) == view["counts"][int(seat)]
        assert all(0.0 <= conf <= 1.0 for _, conf in cards)
        projected.update(card for card, _ in cards)
    assert all(projected[c] + seen[c] == 2 for c in range(54))
