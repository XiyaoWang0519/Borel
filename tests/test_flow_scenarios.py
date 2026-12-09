"""M0 task 6: the T-FLOW scenarios of RULES.md section 12.

Each scenario is scripted with an explicit DealSpec and short hands. The engine
does not require 27-card hands, which is what makes these readable.

All of them are played at level A (rank index 12), so the wild card is the
heart ace and the scripted hands simply avoid aces unless the case needs them.
"""
import gd
import gd_reference as g
import pytest

LEVEL_A = 12


def _c(text):
    return g.cards(text)


def _state(hands, level=LEVEL_A, leader=0, prev_order=None,
           team_levels=(LEVEL_A, 5), fails=(0, 0), owner=0, rules=None):
    d = gd.DealSpec()
    d.hands = [sorted(h) for h in hands]
    d.level = level
    d.team_levels = list(team_levels)
    d.fails = list(fails)
    d.owner = owner
    if prev_order is not None:
        d.prev_order = list(prev_order)
    else:
        d.leader = leader
    m = gd.MatchState()
    e = gd.Engine(rules) if rules is not None else gd.Engine()
    e.set_deal(m, d)
    return e, m


def _pass(e, m):
    a = next(a for a in e.legal_actions(m) if a.is_pass)
    e.apply(m, a)


def _play(e, m, text):
    want = tuple(sorted(_c(text)))
    a = next(a for a in e.legal_actions(m) if tuple(sorted(a.cards)) == want)
    e.apply(m, a)
    return a


# ---- tricks and the teammate lead -----------------------------------------

@pytest.mark.parametrize("hands,script,out,to_move", [
    # Seat 0 leads a pair, seats 1 and 2 could beat it and pass, seat 3 takes the
    # trick. Seats 0, 1 and 2 hold only singles now, so the engine passes for them.
    pytest.param(["S3 D3 S7", "S4 D4 C7", "S6 D6 D7", "SK DK H7"], ["S3 D3", None, None, "SK DK"],
                 [], 3, id="01-holder-leads-the-next-trick"),
    # Seat 0 plays its last card and nobody beats it: the partner of the seat
    # that went out inherits the lead.
    pytest.param(["S7", "S8 D8", "S9 D9", "ST DT"], ["S7", None, None, None],
                 [0], 2, id="02-teammate-lead-after-going-out"),
    # Seat 1 beats the finishing card and keeps the lead.
    pytest.param(["S7", "S8 D8", "S9 D9", "ST DT"], ["S7", "S8", None, None],
                 [0], 1, id="03-overtaking-the-finishing-play"),
])
def test_t_flow_trick_lead(hands, script, out, to_move):
    e, m = _state([_c(h) for h in hands])
    for play in script:
        _play(e, m, play) if play else _pass(e, m)
    assert list(m.order[:len(out)]) == out
    assert m.to_move == to_move
    assert m.top_is_open


# ---- round end -------------------------------------------------------------

def test_t_flow_04_double_win_ends_the_round_at_once():
    e, m = _state([_c("S7"), _c("S8 D8"), _c("S9"), _c("ST DT")])
    _play(e, m, "S7")             # seat 0 out
    _pass(e, m)                   # seat 1 declines
    _play(e, m, "S9")             # seat 2 out: both of team 0 are finished
    assert m.phase == gd.Phase.RoundEnd
    assert len(m.hand(1)) == 2 and len(m.hand(3)) == 2, "losers keep their cards"
    r = e.end_round(m)
    assert r.order[:2] == [0, 2]
    assert r.num_finished_seats == 2
    assert r.winning_team == 0 and r.gain == 3
    assert sum(r.seat_return) == 0


def test_t_flow_05_three_out_ends_the_round_with_a_dweller():
    e, m = _state([_c("S7"), _c("S8"), _c("S9 D9"), _c("ST")])
    _play(e, m, "S7")             # seat 0 out
    _play(e, m, "S8")             # seat 1 out
    _pass(e, m)                   # seat 2 declines
    _play(e, m, "ST")             # seat 3 out
    assert m.phase == gd.Phase.RoundEnd
    r = e.end_round(m)
    assert r.order[:3] == [0, 1, 3]
    assert r.order[3] == 2, "seat 2 is the Dweller"
    assert r.winning_team == 0 and r.gain == 1


# ---- tribute ---------------------------------------------------------------

def test_t_flow_06_anti_tribute_single():
    e, m = _state([_c("S3 D3"), _c("S4 D4"), _c("S6 D6"), _c("HR HR S9")],
                  prev_order=[0, 1, 2, 3])
    assert m.phase == gd.Phase.Play, "both red jokers with the Dweller: anti-tribute"
    assert m.to_move == 0, "the Banker leads"


def test_t_flow_07_anti_tribute_double_split_one_and_one():
    e, m = _state([_c("S3 D3"), _c("HR S4"), _c("S6 D6"), _c("HR S9")],
                  prev_order=[0, 2, 1, 3])
    assert m.phase == gd.Phase.Play
    assert m.to_move == 0


def test_t_flow_08_double_tribute_routes_by_card_power():
    e, m = _state([_c("S3 D3 S4"), _c("HR S6 D6"), _c("S7 D7 S8"), _c("SB S9 D9")],
                  prev_order=[0, 2, 1, 3])
    assert m.phase == gd.Phase.Tribute
    assert m.to_move == 1
    _play(e, m, "HR")             # the Third pays
    assert m.to_move == 3
    _play(e, m, "SB")             # the Dweller pays
    # Both cards have moved and both receivers now owe a card back.
    assert m.phase == gd.Phase.BackTribute
    assert g.cid("HR") in m.hand(0), "the higher card goes to the Banker"
    assert g.cid("SB") in m.hand(2), "the other goes to the Follower"
    assert m.to_move == 0
    back0 = _play(e, m, "S3")
    assert m.to_move == 2
    _play(e, m, "S7")
    assert m.phase == gd.Phase.Play
    assert g.cid("S3") in m.hand(1), "the Banker returns to its own payer"
    assert g.cid("S7") in m.hand(3)
    assert m.to_move == 1, "the payer of the higher card leads"
    assert back0 is not None


_FLOW_10_HANDS = [_c("S3 D3 S4"), _c("SB S6 D6"), _c("S7 D7 S8"), _c("SB S9 D9")]


def _flow_10(rules=None):
    """Seats 1 and 3 both pay SB after a double win by 0 and 2. The Banker
    returns S3 and the Follower returns S7, so where those land shows who paid
    whom. Returns the state once play starts."""
    e, m = _state(_FLOW_10_HANDS, prev_order=[0, 2, 1, 3], rules=rules)
    assert m.phase == gd.Phase.Tribute
    _play(e, m, "SB")             # seat 1
    _play(e, m, "SB")             # seat 3
    assert m.hand(0).count(g.cid("SB")) == 1
    assert m.hand(2).count(g.cid("SB")) == 1
    # Receivers return in payer order, so who moves first depends on pairing.
    for _ in range(2):
        assert m.phase == gd.Phase.BackTribute
        _play(e, m, "S3" if m.to_move == 0 else "S7")
    assert m.phase == gd.Phase.Play
    return m


def test_house_default_tribute_tie_is_downstream():
    assert gd.RuleConfig.house().tribute_tie == gd.TributeTie.Downstream
    assert gd.RuleConfig().tribute_tie == gd.TributeTie.Downstream
    assert gd.RuleConfig.ogd().tribute_tie == gd.TributeTie.LastFinisher


def test_t_flow_10_double_tribute_tie_goes_clockwise():
    m = _flow_10()
    # Equal power, official rule: each loser pays its upstream neighbour, so
    # the Banker's downstream seat 1 pays the Banker and leads, 3 pays 2.
    assert g.cid("S3") in m.hand(1), "the Banker returns to seat 1, its payer"
    assert g.cid("S7") in m.hand(3), "the Follower returns to seat 3, its payer"
    assert m.to_move == 1, "the Banker's downstream seat leads on a tie"


def test_t_flow_10_under_tribute_tie_upstream():
    rules = gd.RuleConfig.house()
    rules.tribute_tie = gd.TributeTie.Upstream
    m = _flow_10(rules)
    assert g.cid("S3") in m.hand(3), "the Banker returns to seat 3, its payer"
    assert g.cid("S7") in m.hand(1)
    assert m.to_move == 3, "the upstream seat leads on a tie"


def test_t_flow_10_under_the_ogd_profile_leads_from_the_last_finisher():
    rules = gd.RuleConfig.ogd()
    e, m = _state([_c("S3 D3 S4"), _c("SB S6 D6"), _c("S7 D7 S8"), _c("SB S9 D9")],
                  prev_order=[0, 2, 1, 3], rules=rules)
    _play(e, m, "SB")
    _play(e, m, "SB")
    while m.phase == gd.Phase.BackTribute:
        e.apply(m, e.legal_actions(m)[0])
    assert m.to_move == 3, "prev_order[3] is seat 3 here, so both profiles agree"


# ---- match bookkeeping at level A -----------------------------------------

def test_house_default_has_no_a_fail_reset():
    assert gd.RuleConfig.house().a_fail_limit == 0
    assert gd.RuleConfig.ogd().a_fail_limit == 4


def _house(**fields):
    rules = gd.RuleConfig.house()
    for name, value in fields.items():
        setattr(rules, name, value)
    return rules


# end_of_round(team_levels, fails, owner, level, order[, rules]) -> levels, fails, owner;
# None = not checked. No case finishes the match.
@pytest.mark.parametrize("args,levels,fails,owner", [
    # Banker and Dweller at A is a failed attempt; the owner keeps the round.
    pytest.param(([12, 5], [0, 0], 0, 12, [0, 1, 3, 2]), [12, 5], [1, 0], 0,
                 id="09-banker-and-dweller-at-a-is-a-failed-attempt"),
    pytest.param(([12, 12], [0, 0], 1, 12, [0, 2, 1, 3]), None, [0, 1], 0,
                 id="11-a-round-at-a-lost-by-the-owner"),
    # House rules: the owner stays at A, the winners promote.
    pytest.param(([12, 5], [2, 0], 0, 12, [1, 3, 0, 2]), [12, 8], [3, 0], 1,
                 id="12-third-failure-does-not-reset-under-house-rules"),
    # With a limit of 3 the owner drops to the deuce, the winners promote.
    pytest.param(([12, 5], [2, 0], 0, 12, [1, 3, 0, 2], _house(a_fail_limit=3)), [0, 8], [0, 0], 1,
                 id="12-third-failure-resets-the-owner-with-limit-3"),
    # No failure: the round was not the owner's attempt.
    pytest.param(([12, 11], [1, 0], 1, 11, [0, 2, 1, 3]), [12, 11], [1, 0], 0,
                 id="13-winning-a-round-at-the-other-level-is-not-an-attempt"),
])
def test_t_flow_level_a_bookkeeping(args, levels, fails, owner):
    got_levels, got_fails, got_owner, winner = gd.end_of_round(*args)
    assert winner is None
    assert levels is None or got_levels == levels
    assert got_fails == fails
    assert got_owner == owner


def test_passing_a_requires_winning_your_own_round():
    assert gd.end_of_round([12, 5], [0, 0], 0, 12, [0, 1, 2, 3])[3] == 0
    assert gd.end_of_round([12, 5], [0, 0], 0, 12, [0, 2, 1, 3])[3] == 0


def test_ogd_profile_does_not_count_a_lost_a_round():
    ogd = gd.RuleConfig.ogd()
    house = gd.RuleConfig.house()
    lost = ([12, 12], [0, 0], 1, 12, [0, 2, 1, 3])
    assert gd.end_of_round(*lost, rules=house)[1] == [0, 1]
    assert gd.end_of_round(*lost, rules=ogd)[1] == [0, 0]


def test_python_can_fix_the_first_leader_of_round_one():
    """RULES O6 leaves the first leader random; the Fixed mode is for tests and replays."""
    assert gd.RuleConfig.house().first_leader == gd.FirstLeader.Random
    for seat in range(4):
        rules = gd.RuleConfig.house()
        rules.first_leader = gd.FirstLeader.Fixed
        rules.fixed_first_leader = seat
        engine = gd.Engine(rules)
        for seed in range(8):
            match = gd.MatchState()
            engine.new_match(match, seed)
            assert match.to_move == seat
    leaders = set()
    engine = gd.Engine(gd.RuleConfig.house())
    for seed in range(64):
        match = gd.MatchState()
        engine.new_match(match, seed)
        leaders.add(match.to_move)
    assert leaders == {0, 1, 2, 3}, "the default stays random over seeds"
