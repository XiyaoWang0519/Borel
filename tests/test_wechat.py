"""A visible transcript must yield the same actor input as its original deal."""

import gd
import numpy as np
import pytest

from eval.history_events import apply_and_observe
from eval.tribute import generate_tribute_deals
from play.server import PlayServer, RANKS
from play.wechat import choose, choose_visible, table_sequence
from play.ttigd_predictions import hidden_card_estimates
from types import SimpleNamespace


class CapturePolicy:
    def start_match(self):
        self.events = []

    def observe(self, event):
        self.events.append(event)

    def select(self, engine, state, actions, rng):
        self.observation = state.observation(0)
        self.candidates = [a.as_tuple() for a in actions]
        return 0


def test_displayed_holdings_use_unseen_copies_and_public_seat_totals():
    logits = np.zeros((54, 3))
    logits[5, 0] = 3
    counts = np.zeros(54)
    counts[[5, 13, 19]] = [2, 1, 1]
    holdings = hidden_card_estimates(logits, counts, np.array([1, 0, 3]))
    assert holdings[1] == {"cards_left": 0, "expected": {}, "projected_cards": []}
    for seat in holdings:
        assert len(seat["projected_cards"]) == seat["cards_left"]
        assert sum(seat["expected"].values()) == pytest.approx(seat["cards_left"], abs=1e-5)
    for i, n in enumerate(counts):
        assert sum(seat["projected_cards"].count(gd.card_str(i)) for seat in holdings) == n
        assert sum(seat["expected"].get(gd.card_str(i), 0) for seat in holdings) == pytest.approx(n)
    assert holdings[0]["expected"][gd.card_str(5)] > holdings[0]["expected"][gd.card_str(13)]


def test_visible_transcript_matches_real_deal():
    engine = PlayServer.new_engine()
    state = gd.MatchState()
    engine.new_match(state, 817)
    names = lambda cards: [gd.card_str(c) for c in cards]
    snap = dict(leader=state.to_move, level=RANKS[state.level],
                team_levels=[RANKS[r] for r in state.levels],
                initial_hand=names(state.hand(0)), events=[])
    reference, probe = CapturePolicy(), CapturePolicy()
    reference.start_match()
    decisions = 0
    while state.phase == gd.Phase.Play:
        actions = engine.legal_actions(state)
        if state.to_move == 0:
            snap["hand"] = names(state.hand(0))
            choose(snap, probe)
            decisions += 1
            np.testing.assert_array_equal(probe.observation, state.observation(0))
            assert probe.candidates == [a.as_tuple() for a in actions]
            assert len(probe.events) == len(reference.events)
            for actual, expected in zip(probe.events, reference.events):
                assert (actual.seat, actual.cards_left) == (expected.seat, expected.cards_left)
                np.testing.assert_array_equal(actual.encoded_action, expected.encoded_action)
            if decisions == 1:
                with pytest.raises(ValueError, match="visible hand"):
                    choose(dict(snap, hand=[]), probe)
        act = actions[engine.greedy(state)]
        snap["events"].append(dict(seat=state.to_move, type=act.type, key=act.key,
                                   cards=names(act.cards)))
        apply_and_observe(engine, state, act, [reference])
    assert decisions > 1


def test_visible_tribute_matches_full_engine():
    engine = PlayServer.new_engine()
    seen = set()
    for deal in generate_tribute_deals(100, 18476):
        state = gd.MatchState()
        engine.set_deal(state, deal)
        while state.phase in (gd.Phase.Tribute, gd.Phase.BackTribute):
            options = engine.legal_actions(state)
            expected = options[engine.greedy(state)]
            back = state.phase == gd.Phase.BackTribute
            partner = (deal.prev_order[-1] == (state.to_move + 2) % 4
                       and deal.prev_order[0] == state.to_move)
            seen.add((back, partner))
            hand = state.hand(state.to_move)
            selectable = [option.cards[0] for option in options]
            assert gd.choose_visible_tribute(hand, state.level, back, partner, selectable) == expected.cards[0]
            engine.apply(state, expected)
    assert {(False, False), (True, False), (True, True)} <= seen


def test_table_wild_straight_flush():
    choices = [SimpleNamespace(type="StraightFlush", key=key) for key in (0,1)]
    assert table_sequence(choices, ["S2","S3","S4","S5","H3"], "3") == choices[::-1]
    assert table_sequence(choices, ["H3","S2","S3","S4","S5"], "3") == choices
    assert table_sequence(choices, ["S5","S4","S3","S2","H3"], "3") == choices[::-1]


def test_table_rejection_and_next_public_play_disambiguate_opposite_ways():
    opening = ["S2","S3","S4","S5","H3"]
    reply = ["C2","C3","C4","C5","C6"]
    initial = reply + [s+r for s in "DH" for r in "456789TJQKA"]
    state = dict(initial_hand=initial, hand=initial, level="3",team_levels=["3","3"],
                 leader=2, events=[dict(seat=2,cards=["S9","S9","C9","C9"]),
                                   dict(seat=3,cards=opening,table_order=True)])
    policy = CapturePolicy()
    def keys(snapshot):
        result = choose_visible(snapshot,policy)
        return [v[1][1] for v in result["reading_evidence"]["viable"]]
    assert keys(state) == [1,0]
    assert keys(dict(state, feedback={2:[reply]})) == [1]
    events = state["events"] + [dict(seat=0,cards=reply,type="StraightFlush",key=1)]
    events.extend(dict(seat=seat,cards=[]) for seat in (1,2,3))
    assert keys(dict(state, hand=initial[5:],events=events)) == [0]
