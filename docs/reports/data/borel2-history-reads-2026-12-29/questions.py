"""Replay the public pair construction and all independent recorded continuations."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import gd
import numpy as np

from eval.duplicate import generate_deals
from train.history_events import apply_and_observe
from train.public_history import PublicStream

ARCHIVE = "ac82aa22c28cf7941de09420400c7096572657abd2be76fb4235168ca414983f"


class Question:
    def __init__(self, engine: gd.Engine, deal: gd.DealSpec):
        self.state = gd.MatchState()
        engine.set_deal(self.state, deal)
        self.stream = PublicStream(0)

    def observe(self, event) -> None:
        self.stream.append(event)


def signature(action: gd.Action) -> list:
    return [str(action.type), int(action.key), int(action.fh_pair_rank), int(action.wilds),
            sorted(c // 4 if c < 52 else c - 39 for c in action.cards), list(action.cards)]


def swap(deal: gd.DealSpec, row: dict) -> gd.DealSpec:
    replacement = gd.DealSpec()
    hands = [list(h) for h in deal.hands]
    src, dst = row["src"], row["dst"]
    assert row["seat"] not in (src, dst)
    hands[src].remove(row["old"])
    hands[dst].remove(row["new"])
    hands[src].append(row["new"])
    hands[dst].append(row["old"])
    replacement.hands = [sorted(hand) for hand in hands]
    replacement.level = deal.level
    replacement.team_levels = deal.team_levels
    replacement.owner = deal.owner
    replacement.leader = deal.leader
    return replacement


def pair(engine: gd.Engine, deal: gd.DealSpec, row: dict) -> tuple[Question, Question]:
    a = Question(engine, deal)
    b = Question(engine, swap(deal, row))
    picks = iter(row["picks"])
    completed = False
    for t in range(row["t"]):
        assert a.state.phase == b.state.phase == gd.Phase.Play
        assert a.state.to_move == b.state.to_move
        assert a.state.top_is_open == b.state.top_is_open
        if a.state.top_is_open and t > row["j"]:
            completed = True
        legal = engine.legal_actions(a.state)
        move = legal[0] if len(legal) == 1 and legal[0].is_pass else legal[next(picks)]
        others = engine.legal_actions(b.state)
        if t == row["j"]:
            assert a.state.to_move == row["src"] and list(move.cards) == [row["old"]]
            assert 4 * row["level"] + 1 not in (row["old"], row["new"])
            matches = [m for m in others if list(m.cards) == [row["new"]] and m.type == move.type]
        else:
            matches = [m for m in others if signature(m) == signature(move)]
        assert len(matches) == 1, (row["i"], t, len(matches))
        apply_and_observe(engine, a.state, move, [a])
        apply_and_observe(engine, b.state, matches[0], [b])
    assert completed or a.state.top_is_open
    seat = row["seat"]
    for q in (a, b):
        state = q.state
        assert state.phase == gd.Phase.Play and state.to_move == seat
        assert [len(state.hand(k)) for k in range(4)] == row["n"]
        assert state.level == row["level"] and list(state.hand(seat)) == row["hand"]
        assert state.top_is_open == row["open"]
        q.actions = engine.legal_actions(state)
        assert [signature(m) for m in q.actions] == row["actions"]
        q.cand = np.stack([engine.encode_action(m, state, seat) for m in q.actions])
        q.obs = np.asarray(state.observation(seat))
    assert np.array_equal(a.cand, b.cand)
    assert np.flatnonzero((a.stream.tokens != b.stream.tokens).any(1)).tolist() == [row["j"]]
    return a, b


def replay(engine: gd.Engine, q: Question, records: list) -> None:
    seat = q.state.to_move
    assert len(records) == 8 * len(q.actions)
    seen = set()
    for i, side, world, action, gain, leaders, order, picks in records:
        assert (world, action) not in seen and 0 <= world < 8 and 0 <= action < len(q.actions)
        assert picks[0] == action
        seen.add((world, action))
        state = q.state.determinize_uniform(seat, 25251200000 + 1000 * i + world)
        assert np.array_equal(q.obs, state.observation(seat))
        assert [signature(m) for m in engine.legal_actions(state)] == [signature(m) for m in q.actions]
        leads = []
        used = 0
        while state.phase == gd.Phase.Play:
            legal = engine.legal_actions(state)
            if len(legal) == 1 and legal[0].is_pass:
                idx = 0
            else:
                if used and state.top_is_open:
                    leads.append((state.to_move - seat) % 4)
                idx = picks[used]
                assert 0 <= idx < len(legal)
                used += 1
            engine.apply(state, legal[idx])
        end = engine.end_round(state)
        assert used == len(picks) and leads == leaders
        assert list(end.order) == order and end.seat_return[seat] == gain


def questions(path: Path) -> tuple[list, dict]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE
    with gzip.open(path) as src:
        archive = json.load(src)
    deals = generate_deals(1024, 2026122598)
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    records = defaultdict(list)
    assert len(archive["records"]) == 16176
    for record in archive["records"]:
        records[tuple(record[:2])].append(record)
    assert len(archive["pairs"]) == len({r["i"] for r in archive["pairs"]}) == 355
    result = []
    for row in archive["pairs"]:
        both = pair(engine, deals[row["i"]], row)
        for side, q in enumerate(both):
            replay(engine, q, records.pop((row["i"], side)))
            # The only fields kept for scoring are visible to the acting seat.
            result.append((q.stream, row["seat"], q.obs, q.cand))
    assert not records
    return result, archive


if __name__ == "__main__":
    import sys
    result, archive = questions(Path(sys.argv[1]))
    print(len(result), "questions", len(archive["records"]), "verified continuations")
