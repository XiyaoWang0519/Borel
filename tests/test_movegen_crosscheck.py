"""M0 tasks 4 and 5: full mode equals the oracle, canonical mode is a sound
subset of it.
"""
import os
import random

import gd
import gd_reference as g

# The M0 gate is 10^4 hands. The suite runs a small sample by default; set
# GD_XCHECK_HANDS=10000 for the full sweep.
N_SMALL_HANDS = int(os.environ.get("GD_XCHECK_HANDS", 500))


def _random_hand(rng, size):
    pool = [c for c in range(54) for _ in range(2)]
    rng.shuffle(pool)
    return sorted(pool[:size])


def _random_top(rng, hand, level):
    """A top play the oracle can produce, or None for a lead."""
    if rng.random() < 0.25:
        return None
    for _ in range(20):
        cs = _random_hand(rng, rng.randint(1, 6))
        readings = sorted(g.interpret(cs, level), key=repr)
        if readings:
            return readings[rng.randrange(len(readings))]
    return None


def test_full_mode_equals_oracle_on_small_hands():
    rng = random.Random(7)
    for i in range(N_SMALL_HANDS):
        level = rng.randrange(13)
        hand = _random_hand(rng, rng.randint(1, 12))
        top = _random_top(rng, hand, level)
        got = gd.legal_actions(hand, level, top, canonical=False)
        want = g.legal_actions(hand, level, top, canonical=False)
        assert got == want, (i, level, [g.cstr(c) for c in hand], top,
                             sorted(got - want, key=repr)[:3],
                             sorted(want - got, key=repr)[:3])


def test_full_mode_sound_on_full_hands():
    """27-card hands are far too big for the oracle's brute force, so check
    soundness only: every generated action is a real reading that beats top."""
    rng = random.Random(8)
    for _ in range(20):
        level = rng.randrange(13)
        hand = _random_hand(rng, 27)
        top = _random_top(rng, hand, level)
        acts = gd.legal_actions(hand, level, top, canonical=False)
        assert acts
        counts = {}
        for c in hand:
            counts[c] = counts.get(c, 0) + 1
        for kind, key, cs in acts:
            if kind == g.PASS:
                assert top is not None
                continue
            used = {}
            for c in cs:
                used[c] = used.get(c, 0) + 1
            for c, n in used.items():
                assert counts.get(c, 0) >= n, (kind, key, cs)
            assert (kind, key) in g.interpret(list(cs), level)
            assert g.beats((kind, key), top)


def _reading_order(kind, key):
    """A comparable strength for 'a stronger reading of the same cards'."""
    if kind == g.BOMB:
        return g.strength(kind, key)
    if kind in (g.STRAIGHT_FLUSH, g.JOKER_BOMB):
        return g.strength(kind, key)
    return (0, key)


def test_canonical_is_a_sound_subset():
    """Default suit dedup preserves every legal type and key."""
    rng = random.Random(9)
    for _ in range(700):
        level = rng.randrange(13)
        hand = _random_hand(rng, rng.randint(1, 14))
        top = _random_top(rng, hand, level)
        full = gd.legal_actions(hand, level, top, canonical=False)
        canon = gd.legal_actions(hand, level, top, canonical=True)

        assert canon <= full
        assert (top is None) == all(a[0] != g.PASS for a in full)

        assert {(kind, key) for kind, key, _ in canon} == {
            (kind, key) for kind, key, _ in full
        }, (level, hand, top)


def test_lead_and_follow_shape():
    rng = random.Random(10)
    for _ in range(170):
        level = rng.randrange(13)
        hand = _random_hand(rng, rng.randint(1, 20))
        lead = gd.legal_actions(hand, level, None, canonical=True)
        assert lead and all(a[0] != g.PASS for a in lead)
        follow = gd.legal_actions(hand, level, (g.SINGLE, 0), canonical=True)
        assert (g.PASS, 0, ()) in follow


def test_tribute_choices_match_oracle():
    rng = random.Random(11)
    for _ in range(1700):
        level = rng.randrange(13)
        # A real payer holds 27 cards; a hand of nothing but wild cards is not
        # reachable and the oracle does not define it.
        hand = _random_hand(rng, rng.randint(4, 27))
        if all(c == g.wild_id(level) for c in hand):
            continue
        assert gd.tribute_choices(hand, level) == g.tribute_choices(hand, level)
        assert gd.back_tribute_choices(hand, level) == g.back_tribute_choices(hand, level)


def _deal_single_hand(hand, level):
    """Put ``hand`` in seat 0 and valid remaining cards in seats 1..3."""
    pool = [c for c in range(54) for _ in range(2)]
    for c in hand:
        pool.remove(c)
    hands = [sorted(hand), pool[:1], pool[1:2], pool[2:3]]
    deal = gd.DealSpec()
    deal.hands = hands
    deal.level = level
    deal.team_levels = [level, level]
    deal.owner = -1
    deal.leader = 0
    return deal


def test_action_config_wild_usage_binding_and_vectors():
    default_cfg = gd.ActionConfig()
    assert default_cfg.prune_dominated_readings is False
    assert default_cfg.suit_dedup is False
    assert default_cfg.wild_usage == gd.WildUsage.All
    assert gd.ActionConfig.full().wild_usage == gd.WildUsage.All

    min_cfg = gd.ActionConfig()
    min_cfg.wild_usage = gd.WildUsage.Minimal
    assert min_cfg.wild_usage == gd.WildUsage.Minimal

    # T-LEG-03: canonical default keeps DA D2 D3 H5 D5 (preserving 4444 bomb).
    level = 3  # 5s
    hand = gd.cards("DA D2 D3 D4 D5 C4 C4 S4 H5")
    deal = _deal_single_hand(hand, level)
    nat_sf = tuple(sorted(gd.cards("DA D2 D3 D4 D5")))
    wild_sf = tuple(sorted(gd.cards("DA D2 D3 H5 D5")))

    e_all = gd.Engine(gd.RuleConfig.house(), default_cfg)
    e_min = gd.Engine(gd.RuleConfig.house(), min_cfg)
    s_all, s_min = gd.MatchState(), gd.MatchState()
    e_all.set_deal(s_all, deal)
    e_min.set_deal(s_min, deal)
    acts_all = {(a.type, int(a.key), tuple(sorted(a.cards))) for a in e_all.legal_actions(s_all)}
    acts_min = {(a.type, int(a.key), tuple(sorted(a.cards))) for a in e_min.legal_actions(s_min)}
    assert ("StraightFlush", 0, nat_sf) in acts_all
    assert ("StraightFlush", 0, wild_sf) in acts_all
    assert ("StraightFlush", 0, nat_sf) in acts_min
    assert ("StraightFlush", 0, wild_sf) not in acts_min

    # VecEnv respects ActionConfig.wild_usage.
    env_all = gd.VecEnv(1, num_threads=1, seed=1, actions=default_cfg)
    env_min = gd.VecEnv(1, num_threads=1, seed=1, actions=min_cfg)
    env_all.reset([deal])
    env_min.reset([deal])
    b_all, b_min = env_all.pending(), env_min.pending()
    assert int(b_all.offsets[1]) == len(acts_all)
    assert int(b_min.offsets[1]) == len(acts_min)
    assert int(b_all.offsets[1]) > int(b_min.offsets[1])

    # Full default preserves either natural three alongside the wild.
    hand4 = gd.cards("S3 D3 H7 SB")
    canon4 = gd.legal_actions(hand4, 5, (g.PAIR, 0), canonical=True)
    assert canon4 == {
        (g.PASS, 0, ()),
        (g.PAIR, 1, tuple(sorted(gd.cards("S3 D3")))),
        (g.PAIR, 1, tuple(sorted(gd.cards("S3 H7")))),
        (g.PAIR, 1, tuple(sorted(gd.cards("D3 H7")))),
    }


def test_canonical_minimal_is_dominated_or_contained_by_canonical_all_and_full():
    """Without reading pruning, minimal <= all <= full strictly. With
    prune_dominated_readings enabled, every (type, cards) emitted by minimal
    still appears in all, either with the same reading or with a strictly
    stronger reading of the exact same cards (which minimal missed because
    another natural card existed elsewhere in hand)."""
    rng = random.Random(19)
    cfg_all = gd.ActionConfig()
    cfg_min = gd.ActionConfig()
    cfg_min.wild_usage = gd.WildUsage.Minimal
    cfg_all_np = gd.ActionConfig()
    cfg_all_np.prune_dominated_readings = False
    cfg_min_np = gd.ActionConfig()
    cfg_min_np.wild_usage = gd.WildUsage.Minimal
    cfg_min_np.prune_dominated_readings = False
    cfg_all.prune_dominated_readings = cfg_min.prune_dominated_readings = True
    cfg_full = gd.ActionConfig.full()

    e_all = gd.Engine(gd.RuleConfig.house(), cfg_all)
    e_min = gd.Engine(gd.RuleConfig.house(), cfg_min)
    e_all_np = gd.Engine(gd.RuleConfig.house(), cfg_all_np)
    e_min_np = gd.Engine(gd.RuleConfig.house(), cfg_min_np)
    e_full = gd.Engine(gd.RuleConfig.house(), cfg_full)
    saw_extra = 0
    for _ in range(50):
        level = rng.randrange(13)
        wild = g.wild_id(level)
        pool = [c for c in range(54) for _ in range(2) if c != wild]
        rng.shuffle(pool)
        hand = sorted(pool[:rng.randint(4, 10)] + [wild])
        deal = _deal_single_hand(hand, level)
        states = [gd.MatchState() for _ in range(5)]
        for eng, st in zip((e_all, e_min, e_all_np, e_min_np, e_full), states):
            eng.set_deal(st, deal)
        all_acts = e_all.legal_actions(states[0])
        min_acts = e_min.legal_actions(states[1])
        all_np = {a.as_tuple() for a in e_all_np.legal_actions(states[2])}
        min_np = {a.as_tuple() for a in e_min_np.legal_actions(states[3])}
        full_set = {a.as_tuple() for a in e_full.legal_actions(states[4])}

        assert min_np <= all_np <= full_set
        all_set = {a.as_tuple() for a in all_acts}
        assert all_set <= full_set
        all_by_ct = {(a.type, tuple(sorted(a.cards))): a.as_tuple() for a in all_acts}
        for a in min_acts:
            kind, key, cards = a.as_tuple()
            assert (kind, cards) in all_by_ct
            _, all_key, _ = all_by_ct[(kind, cards)]
            assert _reading_order(kind, all_key) >= _reading_order(kind, key)
        if len(all_set) > len(min_acts):
            saw_extra += 1
    assert saw_extra > 15
