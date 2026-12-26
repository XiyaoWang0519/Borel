"""Opening coverage and public resistance information in the local referee."""
from collections import Counter
import random
import runpy

import gd
import numpy as np
import pytest

from eval.botzone import judge, mirror, pyengine as pe
from eval.botzone.bot import Bot
from eval.botzone.protocol import RoundLog, card_to_gd
from tests.test_botzone_fallback import JUDGE, fallback_deal, run_judge


@pytest.mark.parametrize("swap", [True, False])
def test_openings_cross_actual_seats(monkeypatch, swap):
    observed = []

    def record(self, kind):
        ours = tuple(i for i, seat in enumerate(self.seats) if seat.kind == "bot")
        observed.append((kind, ours))
        return dict(returns=[1, -1, 1, -1], decisions=0, resist=False)

    monkeypatch.setattr(judge, "find_weights", lambda _: None)
    monkeypatch.setattr(judge.Referee, "play_game", record)
    report = judge.run(["bot", "greedy"] * 2, 601, 20261004, None, swap=swap)
    expected = Counter((kind, seats) for kind in ("none", "single", "double")
                       for seats in [(0, 2), (1, 3) if swap else (0, 2)])
    for i in range(0, 600, 6):
        assert Counter(observed[i:i+6]) == expected
    assert observed[-1] == ("none", (0, 2))
    assert report["team_a_returns"] == [1 if seats == (0, 2) else -1 for _, seats in observed]
    for label, pair in (("0/2", (0, 2)), ("1/3", (1, 3))):
        actual = Counter(kind for kind, seats in observed if seats == pair)
        assert report["openings_by_team_a_seats"][label] == actual


@pytest.mark.parametrize("mode", ["none", "single", "double", "double-tie", "anti-single",
                                  "anti-double-split", "anti-double-both"])
def test_fallback_openings_at_every_level(mode):
    for level in range(13):
        deal = fallback_deal(level, mode)
        hands = deal["allocation"]
        assert sorted(sum(hands, [])) == list(range(108))
        assert all(len(h) == 27 for h in hands)
        count = deal["tribute"]
        assert count == (0 if mode == "none" else 1 if "single" in mode else 2)
        payers = [deal["last"], (deal["last"] + 2) % 4][:count]
        red = [len({53, 107}.intersection(hands[s])) for s in payers]
        assert (sum(red) == 2) == mode.startswith("anti")
        if mode.startswith("anti-double"):
            assert sorted(red) == ([1, 1] if mode.endswith("split") else [0, 2])
        if mode in ("double", "double-tie"):
            cards = []
            for seat in payers:
                log = RoundLog()
                log.me, log.level, log.stage, log.deliver = seat, level, "tribute", hands[seat]
                cards.append(Bot(None)._fallback(log)[0] % 54)
            if mode == "double-tie":
                assert cards[0] // 4 == cards[1] // 4 and cards[0] != cards[1]
            else:
                assert 53 in cards and cards[0] != cards[1]


@pytest.mark.parametrize("kind", ["single", "double"])
def test_resisted_exchange_requests_match_original_judge(kind):
    turns = []

    class RecordingSeat(judge.GreedySeat):
        def turn(self, request):
            reply = super().turn(request)
            turns.append((str(self.seat), request, reply))
            return reply

    ref = judge.Referee([RecordingSeat() for _ in range(4)], random.Random(5))
    assert ref.play_game(kind)["resist"]
    fixture = runpy.run_path(str(JUDGE))
    init = dict(tribute=ref.tribute, first=ref.first, last=ref.last,
                allocation=[sorted(cards) for cards in ref.dealt],
                level=["234567890JQKA"[ref.level]] * 2)
    history = []
    for seat, request, reply in turns:
        out = run_judge(fixture, {"initdata": init, "log": history})
        init = out.get("initdata", init)
        assert out["content"] == {seat: request}
        if request["stage"] == "play":
            assert len(history) == 2 * (4 + 2 * ref.tribute)
            return
        assert reply == []
        history.extend([{"output": out}, {seat: {"response": reply}}])
    pytest.fail("play never started")


@pytest.mark.parametrize("stage", ["tribute", "return"])
def test_resistance_rejects_nonempty_exchange(stage):
    class InvalidSeat(judge.GreedySeat):
        def turn(self, request):
            return [53] if request["stage"] == stage else super().turn(request)

    ref = judge.Referee([InvalidSeat() for _ in range(4)], random.Random(5))
    with pytest.raises(judge.IllegalResponse, match=stage):
        ref.play_game("double")


def test_double_resistance_hides_split_but_single_identifies_payer():
    # Keep seat 0's hand and the public request fixed across all three splits.
    hands = fallback_deal(0, "anti-double-both")["allocation"]
    ref = judge.Referee([judge.GreedySeat() for _ in range(4)], random.Random())
    seen = set()
    for tribute, moved in [(1, 0), (2, 0), (2, 1), (2, 2)]:
        if moved:
            index = hands[3].index(53 if moved == 1 else 107)
            hands[1][moved - 1], hands[3][index] = hands[3][index], hands[1][moved - 1]
        log = RoundLog()
        log.level, log.tribute, log.first, log.last = 0, tribute, 0, 3
        log.deliver, log.me, log.resist, log.stage = hands[0], 0, True, "play"
        state = gd.MatchState()
        deal = judge.make_deal(log, [sorted(map(card_to_gd, h)) for h in hands])
        ref.engine.set_deal(state, deal)
        raw = np.asarray(state.observation(0))
        bits = [pe.OBS_KNOWN + pe.RJ, pe.OBS_KNOWN + 108 + pe.RJ]
        assert tuple(raw[bits]) == (int(moved > 0), int(moved < 2))
        projected = judge.platform_observation(state, 0, tribute=tribute, resist=True)
        built = mirror.rebuild(log)
        obs, candidates = mirror.decision_arrays(built, built.state.legal_actions())
        np.testing.assert_array_equal(projected, obs)
        if tribute == 1:
            np.testing.assert_array_equal(projected, raw)
        else:
            assert not projected[bits].any()
            seen.add((projected.tobytes(), candidates.tobytes()))
    assert len(seen) == 1
