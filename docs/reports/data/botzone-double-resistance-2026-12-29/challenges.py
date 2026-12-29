"""Check every Sketch action against the platform adapter and select masked decision pairs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import time

import gd
import numpy as np

from episodes import (
    ENGINE,
    PARTS,
    SKETCH,
    SOURCE,
    deals,
    deposit,
    engine_digest,
    load,
    seed_for,
    source_identity,
)
from eval.botzone import pyengine as pe
from eval.botzone.judge import platform_observation
from eval.botzone.mirror import TokenStream, apply_and_record
from eval.botzone.platform_state import PlatformState, assign_ids
from eval.duplicate import deal_set_sha256
from public_marks import ROLE, UNSEEN, deduce, mask
from train.history_events import apply_and_observe
from train.public_history import PublicStream

GROUPS = ("payer", "winner")


def engine():
    ref = gd.Engine(gd.RuleConfig.botzone())
    ref.auto_pass = False
    return ref


def signature(a):
    return [a.type, int(a.key), int(a.bomb_size), int(a.wilds), list(sorted(a.cards))]


class Prefix:
    def __init__(self, ref, deal, path=()):
        self.state = gd.MatchState()
        ref.set_deal(self.state, deal)
        self.stream = PublicStream(0)
        assert self.state.phase == gd.Phase.Play and self.state.round_index == 1
        for k in path:
            actions = ref.legal_actions(self.state)
            self.step(ref, actions, k)

    def observe(self, event):
        self.stream.append(event)

    def step(self, ref, actions, index):
        assert self.state.phase == gd.Phase.Play and 0 <= index < len(actions)
        apply_and_observe(
            ref, self.state, actions[index], [self], forced=len(actions) == 1 and actions[0].is_pass
        )


def scan(ref, deal, game):
    """Use the deal only in the referees. Validate deductions after forming them."""
    pos = Prefix(ref, deal)
    state = pos.state
    rng = random.Random(89 + game["i"])
    port = PlatformState(
        deal.hands, deal.level, 0, list(deal.prev_order), assign_ids(deal.hands, {}, rng)
    )
    events = TokenStream()
    counts = Counter()
    choices = {g: [] for g in GROUPS}
    path, picks = [], iter(game["picks"])
    assert port.anti_tribute and port.round_index == 1
    while state.phase == gd.Phase.Play:
        seat = state.to_move
        actions = ref.legal_actions(state)
        moves = port.legal_actions()
        public = mask(state.observation(seat))
        assert seat == port.to_move
        assert np.array_equal(public, pe.encode_observation(port, seat))
        assert np.array_equal(public, platform_observation(state, seat, tribute=2, resist=True))
        assert [signature(a) for a in actions] == [
            [a.type_name, a.key, a.bomb_size, a.wilds, list(a.cards)] for a in moves
        ]
        candidates = np.stack([ref.encode_action(a, state, seat) for a in actions])
        assert np.array_equal(candidates, pe.encode_actions(moves, port, seat))
        marks = deduce(public)
        # Only the offline checker compares these public deductions to the actual locations.
        for rel, flag in enumerate(marks, 1):
            if flag:
                assert 53 in state.hand((seat + rel) % 4)
        role = int(public[ROLE].argmax())
        assert deal.prev_order[role] == seat
        category = "payer" if role >= 2 else "winner"
        k = 0 if len(actions) == 1 and actions[0].is_pass else next(picks)
        counts["events"] += 1
        counts["candidates"] += len(actions)
        if len(actions) > 1:
            counts[category] += 1
            if marks.any():
                counts[category + "_marked"] += 1
                hand = list(state.hand(seat))
                if not any(len(a.cards) == len(hand) for a in actions):
                    counts[category + "_eligible"] += 1
                    choices[category].append(
                        dict(
                            i=game["i"],
                            group=category,
                            seat=seat,
                            hand=hand,
                            level=deal.level,
                            t=len(path),
                            role=role,
                            unseen=int(public[UNSEEN].sum()),
                            marks=marks.astype(int).tolist(),
                            options=len(actions),
                            sketch=k,
                        )
                    )
        path.append(k)
        apply_and_record(port, moves[k], events)
        pos.step(ref, actions, k)
    assert state.phase == gd.Phase.RoundEnd and next(picks, None) is None
    assert events.prefix == len(path) == pos.stream.prefix
    assert all(np.array_equal(a, b) for a, b in zip(events.arrays(), pos.stream.arrays(), strict=True))
    order = ref.end_round(state)
    assert list(order.order) == game["order"] and order.seat_return[0] == game["net"]
    selected = []
    for kind, group in enumerate(GROUPS):
        if pool := choices[group]:
            r = random.Random(3292900000 + game["i"] * 2 + kind).choice(pool)
            selected.append(dict(r, eligible=len(pool), prefix=path[: r["t"]]))
    return dict(i=game["i"], **counts), selected


def select(directory, part):
    games, digest = load(directory, part, "draw")
    assert games["source"] == SOURCE and games["engine"] == ENGINE and games["policy"] == SKETCH
    assert games["threads"] == 1 and games["cache"] is True
    assert games["part"] == part and games["seed"] == seed_for(part)
    deck = deals(part)[: games["deals"]]
    assert deal_set_sha256(deck) == games["hash"]
    ref = engine()
    totals, selected = [], []
    for deal, game in zip(deck, games["rows"], strict=True):
        summary, questions = scan(ref, deal, game)
        totals.append(summary)
        selected.extend(questions)
    return dict(part=part, source=SOURCE, engine=ENGINE, draw=digest, totals=totals, rows=selected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--parts", type=int, default=PARTS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    assert __debug__ and 1 <= args.parts <= PARTS and engine_digest() == ENGINE
    if not args.verify:
        assert source_identity()["source_sha256"] == SOURCE
        (args.directory / "positions").mkdir(exist_ok=True)
    for part in range(args.parts):
        output = args.directory / f"positions/part-{part:02}.json.gz"
        if not args.verify and output.exists():
            continue
        start = time.monotonic()
        data = select(args.directory, part)
        if args.verify:
            assert data == load(args.directory, part, "positions")[0]
        else:
            deposit(output, data)
        print(
            part,
            len(data["totals"]),
            len(data["rows"]),
            sum(x["events"] for x in data["totals"]),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
