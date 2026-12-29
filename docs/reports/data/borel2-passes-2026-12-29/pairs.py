"""Find unopposed natural pairs and verify legal, observation-matched histories."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random

import gd
import numpy as np

from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.duplicate import deal_set_sha256, generate_deals
from infra.history_artifacts import engine_digest
from train.history_events import apply_and_observe
from train.public_history import PublicStream

GROUPS = ("low", "swap", "high")


@dataclass
class Step:
    seat: int
    lead: bool
    move: gd.Action
    index: int


def original(engine: gd.Engine, deal: gd.DealSpec, record: dict) -> tuple[list, list]:
    state = gd.MatchState()
    engine.set_deal(state, deal)
    picks = iter(record["picks"])
    steps, candidates = [], []
    while state.phase == gd.Phase.Play:
        legal = engine.legal_actions(state)
        if (
            len(steps) >= 4
            and state.top_is_open
            and steps[-4].lead
            and steps[-4].seat == state.to_move
            and steps[-4].move.type == "Pair"
            and not steps[-4].move.wilds
            and all(step.move.is_pass for step in steps[-3:])
            and 4 * state.level + 1 not in steps[-4].move.cards
            and all(state.hand(j) for j in range(4))
            and len(state.hand(state.to_move)) >= 3
            and {"Single", "Pair"} <= {m.type for m in legal}
        ):
            candidates.append(len(steps))
        pick = 0 if len(legal) == 1 and legal[0].is_pass else next(picks)
        assert 0 <= pick < len(legal)
        steps.append(Step(state.to_move, state.top_is_open, legal[pick], pick))
        engine.apply(state, legal[pick])
    assert next(picks, None) is None and state.phase == gd.Phase.RoundEnd
    end = engine.end_round(state)
    assert list(end.order) == record["order"] and end.seat_return[0] == record["net"]
    return steps, candidates


def identity(move: gd.Action) -> tuple:
    return (*move.as_tuple(), move.wilds, move.fh_pair_rank)


def power(card: int, level: int) -> int:
    rank = card // 4 if card < 52 else card - 39
    return rank if rank >= 13 or rank < level else 12 if rank == level else rank - 1


def alternatives(steps: list[Step], t: int, level: int):
    """Try the most recent stronger pair first. It may be part of a full house."""
    recent = steps[t - 4]
    for j in range(t - 5, -1, -1):
        m = steps[j].move
        if (
            steps[j].seat != recent.seat
            or m.type not in ("Pair", "FullHouse")
            or m.wilds
            or 4 * level + 1 in m.cards
        ):
            continue
        counts = Counter(power(c, level) for c in m.cards)
        (high,) = (k for k, v in counts.items() if v == 2)
        if high < recent.move.key + 2:
            continue
        held = sorted(c for c in m.cards if power(c, level) == high)
        rest = [c for c in m.cards if power(c, level) != high]
        if rest and power(rest[0], level) == recent.move.key:
            continue
        yield j, {j: (m.type, sorted(rest + list(recent.move.cards))), t - 4: ("Pair", held)}


def changed(
    engine: gd.Engine, deal: gd.DealSpec, steps: list[Step], t: int, changes: dict | None
) -> list[int] | None:
    """Indices include sole passes. Regenerate every legal list after the first edit."""
    state = gd.MatchState()
    engine.set_deal(state, deal)
    first_edit = min(changes) if changes else t - 4
    picks = [s.index for s in steps[:first_edit]]
    for s in steps[:first_edit]:
        engine.apply(state, s.move)
    if changes is None:
        recent = steps[t - 4]
        pattern = [
            (seat, typ, cards)
            for c in sorted(recent.move.cards)
            for seat, typ, cards in (
                [(recent.seat, "Single", [c])] + [(step.seat, "Pass", []) for step in steps[t - 3 : t]]
            )
        ]
        for seat, typ, cards in pattern:
            assert state.to_move == seat and state.phase == gd.Phase.Play
            legal = engine.legal_actions(state)
            (k,) = (i for i, m in enumerate(legal) if m.type == typ and list(m.cards) == cards)
            picks.append(k)
            engine.apply(state, legal[k])
    else:
        for j in range(first_edit, t):
            step = steps[j]
            if (
                state.phase != gd.Phase.Play
                or state.to_move != step.seat
                or state.top_is_open != step.lead
            ):
                return None
            legal = engine.legal_actions(state)
            if j in changes:
                typ, cards = changes[j]
                matching = [
                    i
                    for i, m in enumerate(legal)
                    if m.type == typ and sorted(m.cards) == cards and not m.wilds
                ]
            else:
                key = identity(step.move)
                matching = [i for i, m in enumerate(legal) if identity(m) == key]
            if not matching:
                return None
            (k,) = matching
            picks.append(k)
            engine.apply(state, legal[k])
    if state.phase != gd.Phase.Play or state.to_move != steps[t].seat or not state.top_is_open:
        return None
    return picks


class Position:
    def __init__(self, engine: gd.Engine, deal: gd.DealSpec, picks: list[int]):
        self.state = gd.MatchState()
        self.stream = PublicStream(0)
        engine.set_deal(self.state, deal)
        for k in picks:
            assert self.state.phase == gd.Phase.Play
            legal = engine.legal_actions(self.state)
            assert 0 <= k < len(legal)
            move = legal[k]
            apply_and_observe(engine, self.state, move, [self], forced=len(legal) == 1 and move.is_pass)
        self.seat = self.state.to_move
        self.legal = engine.legal_actions(self.state)
        self.obs = np.array(self.state.observation(self.seat))
        self.cand = np.stack([engine.encode_action(m, self.state, self.seat) for m in self.legal])
        assert self.state.top_is_open and self.stream.prefix == len(picks)

    def observe(self, event) -> None:
        self.stream.append(event)

    def inputs(self) -> tuple:
        return self.stream, self.seat, self.obs, self.cand


def positions(engine: gd.Engine, deal: gd.DealSpec, row: dict) -> tuple[Position, Position]:
    a, b = [Position(engine, deal, row[s]) for s in ("a", "b")]
    assert a.seat == b.seat == row["seat"]
    assert a.obs.shape == (1849,) and np.array_equal(a.obs, b.obs)
    assert np.array_equal(a.cand, b.cand)
    assert [identity(m) for m in a.legal] == [identity(m) for m in b.legal]
    for j in range(4):
        assert a.state.hand(j) == b.state.hand(j)
        assert a.state.played(j) == b.state.played(j)
    if row["group"] == "swap":
        assert a.stream.prefix == b.stream.prefix
        diff = np.flatnonzero((a.stream.tokens != b.stream.tokens).any(1))
        assert diff.tolist() == [row["earlier"], len(row["a"]) - 4]
        assert np.array_equal(a.stream.tokens[:, :4], b.stream.tokens[:, :4])
    else:
        assert b.stream.prefix == a.stream.prefix + 4
        assert np.array_equal(a.stream.tokens[:-4], b.stream.tokens[:-8])
    return a, b


def select(engine: gd.Engine, deal: gd.DealSpec, record: dict) -> list:
    steps, candidates = original(engine, deal, record)
    options = {k: [] for k in GROUPS}
    for t in candidates:
        assert len(steps[t - 4].move.cards) == 2
        low = steps[t - 4].move.key <= 7
        options["low" if low else "high"].append((t, None, None))
        if low:
            for j, changes in alternatives(steps, t, deal.level):
                picks = changed(engine, deal, steps, t, changes)
                if picks is not None:
                    options["swap"].append((t, j, picks))
                    break
    rows = []
    for group in GROUPS:
        if not options[group]:
            continue
        t, j, other = random.Random(3292199999 + record["i"]).choice(options[group])
        if other is None:
            other = changed(engine, deal, steps, t, None)
            assert other is not None
        row = dict(
            i=record["i"],
            group=group,
            seat=steps[t].seat,
            key=steps[t - 4].move.key,
            eligible=len(options[group]),
            earlier=j,
            a=[s.index for s in steps[:t]],
            b=other,
        )
        positions(engine, deal, row)
        rows.append(row)
    return rows


def read_part(file: Path, part: int) -> tuple:
    with gzip.open(file) as src:
        data = json.load(src)
    assert data["source"] == SOURCE and data["policy"] == SKETCH and data["engine"] == ENGINE
    assert data["part"] == part and data["deals"] == N and data["seed"] == seed_for(part)
    deals = generate_deals(N, seed_for(part))
    assert data["hash"] == deal_set_sha256(deals)
    assert [r["i"] for r in data["rows"]] == list(range(N * part, N * (part + 1)))
    return data["rows"], deals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("draw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parts", type=int, default=PARTS)
    args = parser.parse_args()
    assert engine_digest() == ENGINE
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    args.out.mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        dest = args.out / f"part-{part:02}.json.gz"
        if dest.exists():
            continue
        records, deals = read_part(args.draw / dest.name, part)
        rows = [
            r for record, deal in zip(records, deals, strict=True) for r in select(engine, deal, record)
        ]
        compressed = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
        with dest.open("xb") as out:
            out.write(compressed)
        print(part, dict(Counter(r["group"] for r in rows)), flush=True)


if __name__ == "__main__":
    main()
