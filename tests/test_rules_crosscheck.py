"""M0 task 3: the C++ reading of a card multiset must agree with the oracle.

10^5 random multisets of 1 to 10 cards at random levels, plus every ordering
and beats() pair the oracle can produce.
"""
import os
import random

import gd
import gd_reference as g
import pytest

# The M0 gate is 10^5 multisets. CI runs a smaller sample by default; set
# GD_XCHECK_N=100000 for the full sweep.
N_MULTISETS = int(os.environ.get("GD_XCHECK_N", 20000))
KINDS = [g.SINGLE, g.PAIR, g.TRIPLE, g.FULL_HOUSE, g.STRAIGHT, g.TUBE,
         g.PLATE, g.BOMB, g.STRAIGHT_FLUSH, g.JOKER_BOMB, g.PASS]


def deck():
    return [c for c in range(54) for _ in range(2)]


def test_power_table_matches_oracle():
    for level in range(13):
        for rank in range(15):
            assert gd.power(rank, level) == g.power(rank, level), (rank, level)


def test_card_text_round_trip():
    for c in range(54):
        s = gd.card_str(c)
        assert s == g.cstr(c)
        assert gd.card_id(s) == c
    assert gd.card_id("zz") == -1
    assert gd.card_str(32) == "ST"
    assert gd.cards(" ".join(g.cstr(c) for c in range(54))) == list(range(54))
    for suit in "SHCD":
        assert gd.card_id(suit + "\0") == -1
        assert gd.cards(f"S3 {suit}\0 D7") == [4, 23]


@pytest.mark.parametrize("card", [-256, -1, 54, 255, 256, 309])
def test_card_str_rejects_out_of_range_ids_before_narrowing(card):
    with pytest.raises(ValueError, match="card id"):
        gd.card_str(card)


@pytest.mark.parametrize("level", [-1, 13, 256])
def test_free_functions_reject_invalid_level(level):
    for fn in (gd.interpret, gd.best_readings, gd.tribute_choices, gd.back_tribute_choices):
        with pytest.raises(ValueError, match="level"):
            fn([0], level)
    with pytest.raises(ValueError, match="level"):
        gd.legal_actions([0], level, None)
    with pytest.raises(ValueError, match="level"):
        gd.is_legal([0], level, None, (g.SINGLE, 0, (0,)))
    with pytest.raises(ValueError, match="level"):
        gd.power(0, level)
    with pytest.raises(ValueError, match="level"):
        gd.promote(level, 1)


@pytest.mark.parametrize("reading", [
    (), ("typo", 0), (g.SINGLE,), (g.PAIR, 256), (g.PAIR, -1), (g.TRIPLE, 13),
    (g.STRAIGHT, 10), (g.TUBE, 12), (g.PLATE, 13), (g.JOKER_BOMB, 1),
    (g.BOMB, (4,)), (g.BOMB, (3, 0)), (g.BOMB, (11, 0)), (g.BOMB, (4, 13)),
])
def test_malformed_reading_cannot_alias_another_action(reading):
    with pytest.raises(ValueError):
        gd.abstract_id(reading)
    with pytest.raises(ValueError):
        gd.beats(reading, None)
    with pytest.raises(ValueError):
        gd.legal_actions([0], 0, reading)


def test_is_legal_checks_action_cards_like_the_hand():
    for cards in ((-1,), (54,), (256,), (0, 0, 0)):
        with pytest.raises(ValueError):
            gd.is_legal([0], 0, None, (g.SINGLE, 12, cards))
    assert gd.is_legal([0], 0, None, (g.SINGLE, 12, (0,)))


def test_rank_and_promotion_bounds():
    for rank in (-1, 15):
        with pytest.raises(ValueError, match="rank"):
            gd.power(rank, 5)
    with pytest.raises(ValueError, match="gain"):
        gd.promote(5, -1)
    for level in range(13):
        for gain in (0, 1, 2, 3, 2**31 - 1):
            assert gd.promote(level, gain) == g.promote(level, gain)


def test_abstract_action_count():
    assert gd.abstract_action_count() == g.abstract_action_count() == 393


def _random_multiset(rng, size):
    pool = deck()
    rng.shuffle(pool)
    return sorted(pool[:size])


@pytest.mark.parametrize("seed", [0])
def test_interpret_matches_oracle(seed):
    rng = random.Random(seed)
    for i in range(N_MULTISETS):
        level = rng.randrange(13)
        size = rng.randint(1, 10)
        cs = _random_multiset(rng, size)
        assert gd.interpret(cs, level) == g.interpret(cs, level), (
            i, level, [g.cstr(c) for c in cs])


@pytest.mark.parametrize("seed", [1])
def test_best_readings_matches_oracle(seed):
    rng = random.Random(seed)
    for _ in range(N_MULTISETS):
        level = rng.randrange(13)
        cs = _random_multiset(rng, rng.randint(1, 10))
        assert gd.best_readings(cs, level) == g.best_readings(cs, level), (
            level, [g.cstr(c) for c in cs])


def test_interpret_rejects_oversized():
    assert gd.interpret(list(range(11)), 5) == set()


def test_beats_matches_oracle_on_every_reading_pair():
    """All 193 non-pass comparison keys, plus pass / leading."""
    widths = {
        g.SINGLE: 15, g.PAIR: 15, g.TRIPLE: 13, g.FULL_HOUSE: 13,
        g.STRAIGHT: len(g.STRAIGHT_WINDOWS), g.TUBE: len(g.TUBE_WINDOWS),
        g.PLATE: len(g.PLATE_WINDOWS), g.STRAIGHT_FLUSH: len(g.STRAIGHT_WINDOWS),
        g.JOKER_BOMB: 1,
    }
    readings = [(kind, k) for kind, width in widths.items() for k in range(width)]
    readings.extend((g.BOMB, (size, rank)) for size in range(4, 11) for rank in range(13))
    assert len(readings) == len(set(readings)) == 193
    for cand in [*readings, (g.PASS, 0)]:
        for top in [None, *readings]:
            assert gd.beats(cand, top) == g.beats(cand, top), (cand, top)


def _full_houses(cards, level):
    engine, state, deal = gd.Engine(), gd.MatchState(), gd.DealSpec()
    deal.hands = [cards, [1], [5], [9]]
    deal.level = level
    deal.team_levels = [level, 5]
    deal.owner = deal.leader = 0
    engine.set_deal(state, deal)
    return [a for a in engine.legal_actions(state) if a.type == g.FULL_HOUSE]


def test_full_house_tuple_abstract_ids():
    for level in (0, 5, 12):
        ids = set()
        for rank in range(13):
            for pair in range(15):
                if rank == pair:
                    continue
                cards = [4 * rank + suit for suit in (0, 2, 3)]
                cards += [4 * pair, 4 * pair + 3] if pair < 13 else [52 + pair - 13] * 2
                action, = _full_houses(cards, level)
                index = gd.abstract_id(action.as_tuple(), level=level)
                assert index == gd.abstract_id(action)
                ids.add(index)
        assert ids == set(range(44, 226))


@pytest.mark.parametrize("cards", ["S2 D2 S3 D3 H7", "S2 C2 D2 H7 H7", "S2 C2 H7 SB SB"])
def test_full_house_tuple_with_wilds(cards):
    actions = _full_houses(gd.cards(cards), 5)
    assert actions
    for action in actions:
        assert gd.abstract_id(action.as_tuple(), 5) == action.abstract_id


def test_abstract_id_rejects_incomplete_readings():
    action = (g.FULL_HOUSE, 0, tuple(gd.cards("S2 H2 D2 S3 D3")))
    assert gd.abstract_id(action, 1) != gd.abstract_id(action, 12)
    with pytest.raises(ValueError, match="level"):
        gd.abstract_id(action)
    with pytest.raises(ValueError, match="FullHouse"):
        gd.abstract_id(action[:2], 12)
    with pytest.raises(ValueError, match="FullHouse"):
        gd.abstract_id((g.FULL_HOUSE, 7, action[2]), 0)
    with pytest.raises(ValueError, match="suit"):
        gd.abstract_id((g.STRAIGHT_FLUSH, 0))


def test_section_12_vectors_through_bindings():
    """Spot-check the RULES.md vectors that the C++ suite also covers, so a
    binding mistake cannot hide a working engine."""
    L7 = g.RANKS.index("7")
    assert gd.interpret(g.cards("H7 SA"), L7) == {(g.PAIR, 11)}
    assert gd.interpret(g.cards("H7 SB"), L7) == set()
    assert gd.interpret(g.cards("SB SB HR HR"), L7) == {(g.JOKER_BOMB, 0)}
    assert gd.interpret(g.cards("S5 D5 C5 SB SB"), L7) == {(g.FULL_HOUSE, 3)}
    assert gd.interpret(g.cards("SA S2 S3 S4 S5"), L7) == {(g.STRAIGHT_FLUSH, 0)}
    eight = g.cards("S7 S7 D7 D7 C7 C7 H7 H7")
    assert gd.interpret(eight, L7) == {(g.BOMB, (8, 12))}
