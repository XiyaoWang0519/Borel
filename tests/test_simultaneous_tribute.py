"""Simultaneous double tribute and double back-tribute (RULES.md 9.2, T-FLOW-14).

Both payers of a double tribute, and both returners of a double back-tribute,
choose without seeing each other's card; both cards are revealed and move
together. The engine asks them one after the other (VecEnv keeps one pending
decision per environment), so these tests pin that the first choice leaves no
trace in the second seat's observation, candidates or public stream, and that
both public events appear only after the phase settles, with post-exchange
counts (26 after a tribute, 27 after a back-tribute).
"""
from __future__ import annotations

import random
from collections import Counter

import gd
import numpy as np
import pytest

LEVEL_A = 12
TO_PARTNER = int(gd.OBS_ROLES) + 5
TRIBUTE = int(gd.Phase.Tribute)
BACK = int(gd.Phase.BackTribute)
PLAY = int(gd.Phase.Play)
FLAGS = int(gd.ACT_TRIBUTE_FLAGS)
ACT_DIM = int(gd.ACT_DIM)
HAND = 27


def _cid(text: str) -> int:
    return gd.card_id(text)


def _rank(card: int) -> int:
    """Natural rank index 0..12 (2..A) of a suited card id (id = rank * 4 + suit)."""
    return card // 4


def full_double_deal(seed: int = 5) -> gd.DealSpec:
    """27-card hands after a double win by 0 and 2, at level A.

    Seat 1 (the Third, first payer) tops out at two tied kings, SK and DK, and
    holds nothing higher. Seat 3 (the Dweller, second payer) holds a black
    joker, so it pays the Banker (0) and leads; seat 1's king goes to the
    Follower (2), who returns first. The Banker holds both red jokers.
    """
    pool = Counter({c: 2 for c in range(54)})
    hands: list[list[int]] = [[], [], [], []]
    for seat, text in ((0, "HR"), (0, "HR"), (1, "SK"), (1, "DK"), (3, "SB")):
        hands[seat].append(_cid(text))
        pool[_cid(text)] -= 1
    rest = sorted(pool.elements())
    random.Random(seed).shuffle(rest)
    low = [c for c in rest if c < 52 and _rank(c) <= 10]       # 2..Q, no K, A or joker
    for c in low[:HAND - len(hands[1])]:
        hands[1].append(c)
        rest.remove(c)
    for seat in (3, 0, 2):
        need = HAND - len(hands[seat])
        hands[seat].extend(rest[:need])
        rest = rest[need:]
    assert not rest and all(len(h) == HAND for h in hands)
    deal = gd.DealSpec()
    deal.hands = [sorted(h) for h in hands]
    deal.level = LEVEL_A
    deal.team_levels = [LEVEL_A, 5]
    deal.owner = 0
    deal.prev_order = [0, 2, 1, 3]
    return deal


def short_deal(prev_order) -> gd.DealSpec:
    deal = gd.DealSpec()
    deal.hands = [sorted(gd.cards(t)) for t in ("S3 D3", "S5 SK", "S7 SQ", "S9 SJ")]
    deal.level = LEVEL_A
    deal.team_levels = [LEVEL_A, 5]
    deal.owner = 0
    deal.prev_order = list(prev_order)
    return deal


def _copy(state: gd.MatchState) -> gd.MatchState:
    return gd.MatchState.deserialize(state.serialize())


def _pick(actions, card: int) -> int:
    hits = [k for k, a in enumerate(actions) if list(a.cards) == [card]]
    assert len(hits) == 1, f"card {gd.card_str(card)} is not a single legal choice"
    return hits[0]


def _keys(actions) -> list:
    return [a.as_tuple() for a in actions]


# ---- engine level ---------------------------------------------------------------

def test_full_deal_shape():
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, full_double_deal())
    assert int(state.phase) == TRIBUTE and state.to_move == 1
    assert sorted(a.cards[0] for a in engine.legal_actions(state)) == sorted([_cid("SK"), _cid("DK")])


def test_gate1_engine_first_payer_choice_is_invisible():
    engine = gd.Engine()
    start = gd.MatchState()
    engine.set_deal(start, full_double_deal())
    branches = []
    for text in ("SK", "DK"):
        state = _copy(start)
        actions = engine.legal_actions(state)
        engine.apply(state, actions[_pick(actions, _cid(text))])
        assert int(state.phase) == TRIBUTE and state.to_move == 3
        assert state.tribute_moves == []
        branches.append(state)
    a, b = branches
    for seat in range(4):
        assert a.hand(seat) == b.hand(seat) == start.hand(seat)
        np.testing.assert_array_equal(np.asarray(a.observation(seat)), np.asarray(b.observation(seat)))
    assert _keys(engine.legal_actions(a)) == _keys(engine.legal_actions(b))
    assert a.hash() != b.hash(), "the held card is state, and the hash must cover it"


def test_gate1_engine_first_returner_choice_is_invisible_and_settles_together():
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, full_double_deal())
    for text in ("SK", "SB"):
        actions = engine.legal_actions(state)
        engine.apply(state, actions[_pick(actions, _cid(text))])
    assert int(state.phase) == BACK and state.to_move == 2
    assert state.tribute_moves == [(1, 2, _cid("SK"), False), (3, 0, _cid("SB"), False)]
    options = engine.legal_actions(state)
    assert len(options) >= 2
    branches = []
    for k in (0, len(options) - 1):
        branch = _copy(state)
        engine.apply(branch, engine.legal_actions(branch)[k])
        assert int(branch.phase) == BACK and branch.to_move == 0
        assert branch.tribute_moves == state.tribute_moves
        for seat in range(4):
            assert branch.hand(seat) == state.hand(seat), "nothing moves before both return"
        branches.append((options[k].cards[0], branch))
    (card_a, a), (card_b, b) = branches
    assert card_a != card_b
    for seat in range(4):
        np.testing.assert_array_equal(np.asarray(a.observation(seat)), np.asarray(b.observation(seat)))
    assert _keys(engine.legal_actions(a)) == _keys(engine.legal_actions(b))
    assert a.hash() != b.hash()

    back0 = engine.legal_actions(a)[0].cards[0]
    engine.apply(a, engine.legal_actions(a)[0])
    assert int(a.phase) == PLAY and a.to_move == 3
    assert a.tribute_moves[2:] == [(2, 1, card_a, True), (0, 3, back0, True)]
    assert all(len(a.hand(seat)) == HAND for seat in range(4))


# ---- VecEnv level: observation, candidates and public stream -----------------------

class Driver:
    """One VecEnv on the full deal, recording every drained public event."""

    def __init__(self, drain: str = "actions") -> None:
        self.env = gd.VecEnv(1, num_threads=1, seed=9, log_public_actions=True)
        self.env.reset(deals=[full_double_deal()])
        self.drain = drain
        self.stream: list = []

    def pull(self) -> list:
        if self.drain == "actions":
            got = list(self.env.drain_public_actions())
        else:
            got = [self.env.drain_public_batch()]
        self.stream.extend(got)
        return got

    def view(self) -> dict:
        batch = self.env.pending()
        assert batch.rows == 1
        return {"seat": int(batch.seat[0]), "phase": int(batch.phase[0]),
                "obs": np.array(batch.obs, copy=True), "cand": np.array(batch.cand, copy=True),
                "offsets": np.array(batch.offsets, copy=True),
                "actions": _keys(self.env.row_actions(0))}

    def choose(self, card: int | None = None, index: int | None = None) -> None:
        self.env.pending()
        actions = self.env.row_actions(0)
        k = _pick(actions, card) if card is not None else index
        self.env.step(np.array([k], dtype=np.int32))


def _same_view(a: dict, b: dict) -> None:
    assert a["seat"] == b["seat"] and a["phase"] == b["phase"]
    for key in ("obs", "cand", "offsets"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    assert a["actions"] == b["actions"]


def _event_fields(events) -> list:
    return [(int(e.seat), int(e.phase), int(e.cards_left), int(e.round_index),
             np.asarray(e.encoded_action).tobytes()) for e in events]


def test_gate1_vecenv_second_payer_sees_the_same_world():
    views, streams = [], []
    for text in ("SK", "DK"):
        d = Driver()
        d.choose(_cid(text))
        assert d.pull() == [], "a held tribute must not be published"
        views.append(d.view())
        assert d.pull() == []
        streams.append(_event_fields(d.stream))
    assert views[0]["seat"] == 3 and views[0]["phase"] == TRIBUTE
    _same_view(*views)
    assert streams[0] == streams[1] == []


def test_gate1_vecenv_second_returner_sees_the_same_world():
    probe = Driver()
    probe.choose(_cid("SK"))
    probe.choose(_cid("SB"))
    n_options = len(probe.view()["actions"])
    assert n_options >= 2
    views, streams = [], []
    for k in (0, n_options - 1):
        d = Driver()
        d.choose(_cid("SK"))
        d.choose(_cid("SB"))
        assert len(d.pull()) == 2
        d.choose(index=k)
        assert d.pull() == [], "a held back-tribute must not be published"
        views.append(d.view())
        streams.append(_event_fields(d.stream))
    assert views[0]["seat"] == 0 and views[0]["phase"] == BACK
    _same_view(*views)
    assert streams[0] == streams[1] and len(streams[0]) == 2


def test_simultaneous_reveal_counts_and_order():
    d = Driver()
    d.choose(_cid("DK"))
    assert d.pull() == []
    d.choose(_cid("SB"))
    tribute = d.pull()
    assert [(int(e.seat), int(e.phase), int(e.cards_left)) for e in tribute] == \
        [(1, TRIBUTE, 26), (3, TRIBUTE, 26)]
    assert [list(e.action.cards) for e in tribute] == [[_cid("DK")], [_cid("SB")]]
    for e in tribute:
        assert not np.asarray(e.encoded_action)[FLAGS:].any()
    d.choose(index=0)
    assert d.pull() == []
    d.choose(index=0)
    back = d.pull()
    assert [(int(e.seat), int(e.phase), int(e.cards_left)) for e in back] == \
        [(2, BACK, 27), (0, BACK, 27)]


def _token(event) -> np.ndarray:
    token = np.zeros(4 + ACT_DIM + HAND + 1, dtype=np.uint8)
    token[int(event.seat)] = 1
    token[4:4 + FLAGS] = np.asarray(event.encoded_action)[:FLAGS].astype(np.uint8)
    token[4 + ACT_DIM + int(event.cards_left)] = 1
    return token


def test_drain_public_actions_and_batch_agree_through_both_exchanges():
    scalar, batched = Driver("actions"), Driver("batch")
    for step in range(4):
        for d in (scalar, batched):
            if step < 2:
                d.choose(_cid(("SK", "SB")[step]))
            else:
                d.choose(index=0)
            d.pull()
    for step in range(12):      # a few plays after the exchange as well
        for d in (scalar, batched):
            d.choose(index=0)
            d.pull()
    events = scalar.stream
    assert [int(e.phase) for e in events[:4]] == [TRIBUTE, TRIBUTE, BACK, BACK]
    tokens = np.concatenate([b["tokens"] for b in batched.stream if len(b["tokens"])])
    phases = np.concatenate([b["phase"] for b in batched.stream])
    rounds = np.concatenate([b["round_index"] for b in batched.stream])
    assert len(tokens) == len(events)
    np.testing.assert_array_equal(tokens, np.stack([_token(e) for e in events]))
    np.testing.assert_array_equal(phases, [int(e.phase) for e in events])
    np.testing.assert_array_equal(rounds, [int(e.round_index) for e in events])


def test_fork_between_two_returns_keeps_the_held_return():
    d = Driver()
    d.choose(_cid("SK"))
    d.choose(_cid("SB"))
    d.pull()
    d.choose(index=0)
    assert d.pull() == []
    (child,) = d.env.fork(0, 1)
    batch = d.env.pending()
    assert batch.rows == 2 and list(batch.seat) == [0, 0]
    d.env.step(np.zeros(2, dtype=np.int32))
    events = d.pull()
    per_env = {0: [], child: []}
    for e in events:
        per_env[int(e.env_id)].append((int(e.seat), int(e.phase), int(e.cards_left)))
    assert per_env[0] == per_env[child] == [(2, BACK, 27), (0, BACK, 27)]


# ---- the to_partner bit during the tribute phase -------------------------------

@pytest.mark.parametrize("prev_order, expected", [
    ([0, 1, 3, 2], 1.0),    # Dweller 2 pays its partner, the Banker
    ([0, 1, 2, 3], 0.0),    # Dweller 3 pays an opponent
    ([0, 2, 1, 3], 0.0),    # double tribute: receivers are opponents
])
def test_tribute_phase_to_partner_bit(prev_order, expected):
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, short_deal(prev_order))
    assert int(state.phase) == TRIBUTE
    assert float(np.asarray(state.observation(state.to_move))[TO_PARTNER]) == expected
    env = gd.VecEnv(1, num_threads=1, seed=1)
    env.reset(deals=[short_deal(prev_order)])
    batch = env.pending()
    assert float(np.asarray(batch.obs)[0, TO_PARTNER]) == expected
    if prev_order == [0, 2, 1, 3]:
        engine.apply(state, engine.legal_actions(state)[0])
        assert int(state.phase) == TRIBUTE and state.to_move == 3
        assert float(np.asarray(state.observation(3))[TO_PARTNER]) == 0.0


def test_back_tribute_phase_to_partner_bit_unchanged():
    engine = gd.Engine()
    state = gd.MatchState()
    engine.set_deal(state, short_deal([0, 1, 3, 2]))
    engine.apply(state, engine.legal_actions(state)[0])
    assert int(state.phase) == BACK and state.to_move == 0
    assert float(np.asarray(state.observation(0))[TO_PARTNER]) == 1.0
    assert float(np.asarray(state.observation(2))[TO_PARTNER]) == 1.0
    assert float(np.asarray(state.observation(1))[TO_PARTNER]) == 0.0
