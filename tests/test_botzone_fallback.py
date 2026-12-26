"""Fault-injected fallback games under the user's unmodified Botzone judge.

The fixture is the judge supplied on October 22, 2026, not our gd referee.
Its private allocation is used only by this test driver, never given to a bot.
"""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import runpy

import pytest

from eval.botzone.bot import Bot, answer
from eval.botzone.protocol import Move, RoundLog, level_to_gd


JUDGE = Path(__file__).parent / "fixtures" / "botzone_guandan_judge.py"


@pytest.fixture(scope="module")
def judge_source():
    return runpy.run_path(str(JUDGE), run_name="fallback_test_judge")


def run_judge(judge_source, full_input):
    # runpy returns a copy of the module dict; functions retain their globals.
    namespace = judge_source["main"].__globals__
    namespace.update(printed=False, errored=[None] * 4, currplayer=-1,
                     pointorder=list("234567890JQKA"))
    # The pinned judge mutates the allocation and latest request only. It
    # rereads the entire earlier history on each turn, without editing it.
    log = full_input["log"]
    data = copy.deepcopy({**full_input, "log": log[-2:]})
    data["log"][:0] = log[:-2]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            namespace["main"](data)
        except SystemExit as error:
            assert error.code == 0
    result = json.loads(output.getvalue())
    assert not result.get("display", {}).get("error"), result
    return result


def fail_respond(self, log):
    raise RuntimeError("injected mirror/inference failure")


def test_original_judge_fixture():
    assert hashlib.sha256(JUDGE.read_bytes()).hexdigest() == (
        "49a7346ddc0a06ebd8922e582d535fbc6fb5418ddea16b023a5f3384fc9b6fd9")


def test_judge_ten_level_alias():
    assert level_to_gd("0") == level_to_gd("10") == 8


@pytest.mark.parametrize("level", (0, 6, 12))
def test_random_exchange_choices_under_original_judge(level, judge_source, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    rng = random.Random(81000 + level)
    ns = judge_source["main"].__globals__
    level_name = "234567890JQKA"[level]
    ns["pointorder"] = list("234567890JQKA")
    ns["set_level"](level_name)
    bot = Bot(None)
    for _ in range(100):
        log = RoundLog()
        log.me, log.level = 0, level
        log.deliver = rng.sample(range(108), 27)
        for stage, validator in (("tribute", ns["isValidTribute"]),
                                 ("return", ns["isValidReturn"])):
            log.stage = stage
            response = bot.respond(log)
            assert len(response) == 1 and response[0] in log.deliver
            assert validator(log.deliver, response[0], level_name, 0)


def test_tribute_fallback_uses_largest_nonwild(monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.stage, log.me, log.level = "tribute", 0, 0
    log.deliver = [4, 53]  # heart 2 is wild; the big joker must be paid
    assert Bot(None).respond(log) == [53]


@pytest.mark.parametrize("level", (0, 6, 12))
def test_return_uses_original_hand_and_judge_cap(level, judge_source, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.stage, log.me, log.level = "return", 0, level
    # First card is illegal (big joker). Neither a promised receipt nor our
    # earlier return may change the hand used at the return stage.
    log.deliver = [53, 0, 36, 32, 28, 24, 20, 16, 12, 8, 4]
    log.my_return = 4
    response = Bot(None).respond(log)
    ns = judge_source["main"].__globals__
    ns["pointorder"] = list("234567890JQKA")
    level_name = "234567890JQKA"[level]
    ns["set_level"](level_name)
    assert ns["isValidReturn"](log.deliver, response[0], level_name, 0)


@pytest.mark.parametrize("stage", ["tribute", "return"])
def test_anti_tribute_returns_empty(stage, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.stage, log.resist = stage, True
    log.deliver = [4, 53, 107]
    assert Bot(None).respond(log) == []


def test_pending_window_allows_jiefeng_lead(monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.me, log.stage, log.deliver = 2, "play", [4, 8]
    # A finished partner's old play remains in the accumulated record, but
    # the pending judge window has only passes: we must lead, not pass.
    log.moves = [Move(0, [12], [12]), Move(1, [], [])]
    log.feed({"stage": "play", "history": [
        {}, {"player": 1, "response": [[], []]},
        {"player": 2, "response": [[], []]},
        {"player": 3, "response": [[], []]}]})
    assert log.leading
    assert Bot(None).respond(log) == [[8], [8]]  # 3 is below the level 2


@pytest.mark.parametrize("positional", [False, True])
def test_pending_window_requires_following(positional, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.me, log.stage, log.deliver = 0, "play", [4, 8]
    history = ([[[], []], [[12], [12]], [[], []], [[], []]] if positional else
               [{"player": 1, "response": [[12], [12]]},
                {"player": 2, "response": [[], []]},
                {"player": 3, "response": [[], []]}])
    log.feed({"stage": "play", "history": history})
    assert not log.leading
    assert Bot(None).respond(log) == [[], []]


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("me", range(4))
def test_play_uses_received_physical_cards(tied, me, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    log = RoundLog()
    log.me, log.stage, log.tribute = me, "play", 2
    log.first, log.last = 0, 3
    log.tribute_cards = {1: 49, 3: 50 if tied else 45}
    log.return_cards = {0: 4, 2: 8}
    # first=0: payer 1 -> 0 on a tie or with a higher tribute.
    outgoing = {0: 4, 1: 49, 2: 8, 3: log.tribute_cards[3]}
    incoming = {0: 49, 1: 4, 2: log.tribute_cards[3], 3: 8}
    log.deliver = [outgoing[me], 12]
    log.moves = [Move(me, [12], [12])]
    # Public exchange dictionaries suffice, even without my_* caches.
    assert Bot(None).respond(log) == [[incoming[me]], [incoming[me]]]


def fallback_deal(level: int, mode: str) -> dict:
    """Construct the requested exchange even when the shuffle would resist."""
    rng = random.Random(20261022 + level * 17 + len(mode))
    deck = list(range(108))
    rng.shuffle(deck)
    allocation = [deck[s * 27:(s + 1) * 27] for s in range(4)]
    first, last = level % 4, (level + 3) % 4
    tribute = 0 if mode == "none" else (1 if "single" in mode else 2)
    targets = {}
    if mode == "single":
        targets = {53: first}
    elif mode == "double":
        targets = {53: first, 107: last}  # exactly one payer gives a red joker
    elif mode == "double-tie":
        # Equal rank, different suit: verify the physical exchange routing
        # against the real judge, rather than just our own engine's rules.
        base = ((level + 1) % 13) * 4
        targets = {53: first, 107: first, 52: first, 106: first,
                   base + 1: last, base + 2: (last + 2) % 4}
    elif mode.startswith("anti"):
        targets = {53: last, 107: (last + 2) % 4 if mode.endswith("split") else last}
    for card, target in targets.items():
        holder = next(s for s in range(4) if card in allocation[s])
        if holder != target:
            other = next(c for c in allocation[target] if c not in targets)
            allocation[holder].remove(card)
            allocation[target].remove(other)
            allocation[holder].append(other)
            allocation[target].append(card)
    return {"allocation": allocation, "level": ["234567890JQKA"[level]] * 2,
            "tribute": tribute, "first": first, "last": last}


# One level per mode, spread over the ladder (wild-card rank changes with level).
@pytest.mark.parametrize("mode,level", [("none", 0), ("single", 2), ("double", 4),
                                        ("double-tie", 6), ("anti-single", 8),
                                        ("anti-double-split", 10), ("anti-double-both", 12)])
def test_forced_fallback_full_game(level, mode, judge_source, monkeypatch):
    monkeypatch.setattr(Bot, "_respond", fail_respond)
    initdata = fallback_deal(level, mode)
    tribute = initdata["tribute"]
    bots = [Bot(None) for _ in range(4)]
    requests, responses = [[] for _ in range(4)], [[] for _ in range(4)]
    log = []
    stages = set()
    for turn in range(500):
        out = run_judge(judge_source, {"initdata": initdata, "log": log})
        if "initdata" in out:
            initdata = out["initdata"]
        if out["command"] == "finish":
            assert all(value >= 0 for value in out["content"].values())
            assert "play" in stages
            assert ("return" in stages) == bool(tribute)
            return
        seat_text, request = next(iter(out["content"].items()))
        seat = int(seat_text)
        stages.add(request["stage"])
        if request["stage"] in ("tribute", "return"):
            assert request["global"]["resist"] == mode.startswith("anti")
        if request["stage"] == "return" and mode == "double":
            cards = list(request["global"]["tribute_cards"].values())
            assert 107 in cards and 53 not in cards
        if request["stage"] == "return" and mode == "double-tie":
            cards = list(request["global"]["tribute_cards"].values())
            assert cards[0] % 54 // 4 == cards[1] % 54 // 4
            assert cards[0] % 54 % 4 != cards[1] % 54 % 4
        requests[seat].append(request)
        reply = answer(bots[seat], requests[seat], responses[seat])
        response = reply["response"]
        if request["stage"] != "deal":
            assert "injected mirror/inference failure" in reply["debug"]
        responses[seat].append(response)
        log.extend([{"output": out}, {seat_text: {"response": response}}])
    pytest.fail("fallback game failed to terminate")


class _ReadingActor:
    """Give a specific encoded row the highest logit at the normal bot entry."""
    config = {}

    def __init__(self, kind, key, cards):
        self.kind, self.key, self.cards = kind, key, cards
        self.scored = False

    def logits(self, tokens, rounds, phases, obs, seat, cand, round_index=0):
        import numpy as np
        from eval.botzone import pyengine as pe

        counts = pe.counts_of(self.cards)
        encoded = np.r_[np.asarray(counts) > 0, np.asarray(counts) > 1]
        target = ((cand[:, :108] == encoded).all(axis=1)
                  & (cand[:, pe.ACT_TYPE + pe.TYPE_BY_NAME[self.kind]] == 1)
                  & (cand[:, pe.ACT_KEY + self.key] == 1))
        # The two decks are identical and a wild pair has no rank of its own:
        # one play is one row, and the inputs are the ones training produces.
        assert target.sum() == 1
        assert set(np.unique(obs)) <= {0.0, 1.0} and set(np.unique(cand)) <= {0.0, 1.0}
        assert not cand[target, pe.ACT_TRIBUTE_FLAGS:].any()
        if self.kind != "Bomb":
            assert not cand[target, pe.ACT_BOMB_SIZE:pe.ACT_BOMB_SIZE + 7].any()
        self.scored = True
        return target.astype(np.float32)


@pytest.mark.parametrize("kind,key,hand", [
    ("FullHouse", 3, "S5 D5 S9 D9 H7"),
    ("FullHouse", 6, "S5 D5 S9 D9 H7"),
    ("FullHouse", 12, "S7 C7 D7 H7 H7"),
    ("Straight", 2, "H3 H4 H5 H6 H7"),
    ("StraightFlush", 2, "H3 H4 H5 H6 H7"),
    ("Bomb", 6, "S9 S9 C9 C9 D9 D9 H9 H9 H7"),
    ("Bomb", 6, "S9 S9 C9 C9 D9 D9 H9 H9 H7 H7"),
])
def test_selected_reading_under_original_judge(judge_source, kind, key, hand):
    import gd
    from eval.botzone import pyengine as pe
    from eval.botzone.protocol import card_to_gd, face_to_bz

    faces = gd.cards(hand)
    used = [face_to_bz(f, faces[:i].count(f)) for i, f in enumerate(faces)]
    rest = sorted(set(range(108)) - set(used))
    random.Random(431).shuffle(rest)
    # Keep every natural of the tested ranks in the target. Otherwise suit
    # dedup can legitimately choose another physical representative.
    ranks = {f // 4 for f in faces}
    rest.sort(key=lambda c: card_to_gd(c) // 4 in ranks)
    deck = used + rest
    init = dict(tribute=0, level=["7", "7"], allocation=[deck[i:i+27] for i in range(0, 108, 27)])
    log, requests = [], []
    while True:
        msg = run_judge(judge_source, dict(initdata=init, log=log))
        init = msg.get("initdata", init)
        seat, req = next(iter(msg["content"].items()))
        if seat == "0":
            requests.append(req)
        if req["stage"] == "play":
            assert seat == "0"
            break
        log.extend([{"output": msg}, {seat: {"response": []}}])
    bot = Bot(None)
    bot.actor = _ReadingActor(kind, key, faces)
    response = answer(bot, requests, [[]])["response"]
    assert bot.actor.scored and not bot.notes, bot.notes
    actual, claim = [[card_to_gd(c) for c in part] for part in response]
    assert sorted(actual) == sorted(faces)
    reading = pe.classify(claim, actual, 5)
    assert (reading.type_name, reading.key) == (kind, key)
    log.extend([{"output": msg}, {seat: {"response": response}}])
    accepted = run_judge(judge_source, dict(initdata=init, log=log))
    assert accepted["command"] == "request" and "1" in accepted["content"]


@pytest.mark.parametrize("last,heart_tribute", [(2, False), (3, False), (3, True)])
def test_single_tribute_normal_return_and_first_lead(judge_source, last, heart_tribute):
    import gd
    from eval.botzone.mirror import prev_order
    from eval.botzone.protocol import card_to_gd, face_to_bz

    # Only the four 3s can be returned. The house tribute heuristic would
    # prefer the singleton 10 if the platform cap were ignored.
    faces = gd.cards("S3 H3 C3 D3 ST") + [f for f in range(36, 52) for _ in range(2)][:22]
    mine = [face_to_bz(f, faces[:i].count(f)) for i, f in enumerate(faces)]
    rest = sorted(set(range(108)) - set(mine))
    random.Random(105).shuffle(rest)
    alloc = [mine, rest[:27], rest[27:54], rest[54:]]
    if {53, 107} <= set(alloc[last]):
        i = alloc[last].index(53)
        alloc[last][i], alloc[1][0] = alloc[1][0], alloc[last][i]
    if heart_tribute:
        levels = [face_to_bz(f) for f in gd.cards("H7 S7")]
        payer = levels + [c for c in rest if c not in levels and c % 54 < 52][:25]
        others = [c for c in rest if c not in payer]
        alloc = [mine, others[:27], others[27:], payer]
    init = dict(allocation=alloc, level=["7", "7"], tribute=1, first=0, last=last)
    requests, replies = [[] for _ in range(4)], [[] for _ in range(4)]
    bot, log = Bot(None), []
    for _ in range(8):
        msg = run_judge(judge_source, dict(initdata=init, log=log))
        init = msg.get("initdata", init)
        seat, req = next(iter(msg["content"].items()))
        s = int(seat)
        requests[s].append(req)
        response = answer(bot, requests[s], replies[s])["response"]
        assert not bot.notes
        if req["stage"] == "tribute" and heart_tribute:
            response = [face_to_bz(gd.card_id("H7"))]  # a legal platform opponent
        if req["stage"] == "return":
            assert s == 0 and response[0] in mine and card_to_gd(response[0]) // 4 == 1
        replies[s].append(response)
        log.extend([{"output": msg}, {seat: {"response": response}}])
        if req["stage"] == "play":
            assert s == (last + 2) % 4 and bot.last_choice
            if last == 2:
                assert prev_order(RoundLog.from_turns(requests[s], replies[s][:-1])) == [0, -1, -1, 2]
            assert run_judge(judge_source, dict(initdata=init, log=log))["command"] == "request"
            return
    pytest.fail("the judge did not start play")


def test_platform_rows_are_one_per_play_and_reported_point(judge_source):
    import gd
    from eval.botzone import mirror, pyengine as pe
    from eval.botzone.protocol import face_to_bz, card_to_gd

    wild = gd.card_id("H7")
    roots = gd.cards("S5 D5 C5 H7 H7")
    physical = [face_to_bz(c, roots[:i].count(c)) for i, c in enumerate(roots)]
    deck = sorted(set(range(108)) - set(physical))
    random.Random(8624).shuffle(deck)
    deck = physical + deck
    init = dict(seed=8624, tribute=0, level=["7", "7"],
                allocation=[deck[i:i+27] for i in range(0,108,27)])
    history, reqs = [], []
    while True:
        msg = run_judge(judge_source, dict(initdata=init, log=history))
        init = msg.get("initdata", init)
        seat, req = next(iter(msg["content"].items()))
        if seat == "0":
            reqs.append(req)
        if req["stage"] == "play":
            break
        history.extend([{"output": msg}, {seat: {"response": []}}])
    state = mirror.rebuild(RoundLog.from_turns(reqs, [[]])).state
    actions = state.legal_actions()
    # One row per play and reported point. Which of the two identical copies
    # of the wild card is played, the suit written for it, and the rank spoken
    # for a pair made of two wild cards are not separate choices.
    singles = [a for a in actions if a.type == pe.SINGLE and a.cards == [wild]]
    pairs = [a for a in actions if a.type == pe.PAIR and a.cards == [wild, wild]]
    houses = [a for a in actions if a.type == pe.FULL_HOUSE and set(a.physical) == set(physical)]
    assert len(actions) == len({pe.encode_action(a, state, 0).tobytes() for a in actions})
    for group, count in ((singles, 13), (pairs, 13), (houses, 1)):
        assert len(group) == count
        for a in group:
            bot = Bot(None)
            bot.actor = _ReadingActor(a.type_name, a.key, a.cards)
            response = answer(bot, reqs, [[]])["response"]
            assert bot.actor.scored and not bot.notes and set(response[0]) == set(a.physical)
            next_request = run_judge(judge_source, dict(initdata=init, log=history + [
                {"output": msg}, {"0": {"response": response}}]))
            assert "1" in next_request["content"]
            read = pe.classify([card_to_gd(c) for c in response[1]], a.cards, 5)
            assert (read.type, read.key) == (a.type, a.key)
    next_deal = next(entry["output"]["content"]["1"] for entry in history[::2]
                     if "1" in entry["output"]["content"])
    branches = []
    for suit in "SHCD":
        declaration = [[physical[-1]], [face_to_bz(gd.card_id(suit + "5"))]]
        ack = run_judge(judge_source, dict(initdata=init, log=history + [
            {"output": msg}, {"0": {"response": declaration}}]))
        log = RoundLog.from_turns([next_deal, ack["content"]["1"]], [[]])
        built = mirror.rebuild(log)
        obs, choices = mirror.decision_arrays(built, built.state.legal_actions())
        branches.append((built.stream.tokens[-1].tobytes(), obs.tobytes(), choices.tobytes()))
    assert len(set(branches)) == 1


def test_original_judge_public_copy_is_one_choice_and_known_by_face(judge_source):
    import gd
    from eval.botzone import mirror, pyengine as pe
    from eval.botzone.protocol import face_to_bz

    old, received = 10, 64  # the two spade threes
    lead = face_to_bz(gd.card_id("S2"))
    required = [[received], [lead, 107], [], [old, 53]]
    rest = sorted(set(range(108)) - {card for h in required for card in h})
    random.Random(2911).shuffle(rest)
    for hand in required:
        n = 27 - len(hand)
        hand.extend(rest[:n])
        del rest[:n]
    init = dict(seed=2911, allocation=required, level=["7", "7"], tribute=1, first=0, last=3)
    history = []
    reqs, replies = [[] for _ in range(4)], [[] for _ in range(4)]
    for _ in range(9):
        msg = run_judge(judge_source, dict(initdata=init, log=history))
        init = msg.get("initdata", init)
        who, request = next(iter(msg["content"].items()))
        seat = int(who)
        reqs[seat].append(request)
        stage = request["stage"]
        if stage == "play" and seat == 3:
            break
        response = {"deal": [], "tribute": [53], "return": [received],
                    "play": [[lead], [lead]] if seat == 1 else [[], []]}[stage]
        replies[seat].append(response)
        history.extend([{"output": msg}, {who: {"response": response}}])
    assert stage == "play" and seat == 3
    # Seat 3 holds two spade threes, one of them received in public. Playing a
    # spade three is one choice; our answer uses the copy others can place.
    bot = Bot(None)
    bot.actor = _ReadingActor("Single", 1, gd.cards("S3"))
    response = answer(bot, reqs[3], replies[3])["response"]
    assert response == [[received], [received]] and bot.actor.scored and not bot.notes
    # The judge accepts either copy from seat 3. Seat 0 sees the same thing
    # both times: a spade three was played, so one is no longer guaranteed.
    views = []
    for card in (old, received):
        ack = run_judge(judge_source, dict(initdata=init, log=history + [
            {"output": msg}, {"3": {"response": [[card], [card]]}}]))
        log = RoundLog.from_turns(reqs[0] + [ack["content"]["0"]], replies[0])
        built = mirror.rebuild(log)
        obs = pe.encode_observation(built.state, 0)
        assert obs[pe.OBS_KNOWN + 2 * 54 + gd.card_id("S3")] == 0
        views.append((built.stream.tokens[-1].tobytes(),
                      obs[pe.OBS_KNOWN:pe.OBS_KNOWN + 3 * 54].tobytes(),
                      obs[pe.OBS_PLAYED:pe.OBS_PLAYED + 4 * 108].tobytes()))
    assert views[0] == views[1]
