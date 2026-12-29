"""Replay the first disagreement in each direction and outcome, from the original deal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gd

from draw import N, PARTS, seed_for
from eval.duplicate import generate_deals
from positions import Position, engine
from recheck import GROUPS, indicators, read


def cards(hand):
    return [gd.card_str(c) for c in hand]


def describe(eng, root, record):
    state = gd.MatchState.deserialize(root.state.serialize())
    moves = []
    for k in record["picks"]:
        legal = eng.legal_actions(state)
        action = legal[k]
        moves.append([(state.to_move - root.seat) % 4, action.type, cards(action.cards)])
        eng.apply(state, action)
    end = eng.end_round(state)
    assert list(end.order) == record["order"] and int(end.seat_return[root.seat]) == record["net"]
    return dict(net=record["net"], moves=moves)


def one(eng, entry):
    row, choice, lines, alt = entry
    part, index = divmod(row["i"], N)
    deal = generate_deals(N, seed_for(part))[index]
    root = Position(eng, deal, row)
    top = row["top"]
    info = dict(
        i=row["i"],
        level=gd.card_str(4 * deal.level)[1:],
        group=row["group"],
        top=None if top is None else [(row["holder"] - root.seat) % 4, top[0], cards(top[-1])],
        hands=[cards(root.state.hand((root.seat + k) % 4)) for k in range(4)],
    )
    for name in ("u16824", "theorem"):
        k = choice[name]["index"]
        info[name] = dict(sketch=describe(eng, root, lines[k]), team=describe(eng, root, alt[k]))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--group", choices=GROUPS)
    ap.add_argument("--deal", type=int, help="Show a particular u16824/Theorem disagreement instead")
    args = ap.parse_args()
    assert __debug__
    entries, _ = read(args.games, args.answers, PARTS, False)
    eng = engine()
    examples = {}
    for group, rows in entries.items():
        if args.group and args.group != group:
            continue
        column = {"mate": "play", "bomb": "bomb", "lead": "single"}[group]
        for entry in sorted(rows, key=lambda x: x[0]["i"]):
            row, choice, lines, _ = entry
            a, b = choice["u16824"], choice["theorem"]
            if a["index"] == b["index"] or (args.deal is not None and row["i"] != args.deal):
                continue
            x, y = [indicators(c["move"])[column] for c in (a, b)]
            if x == y and args.deal is None:
                continue
            diff = lines[a["index"]]["net"] - lines[b["index"]]["net"]
            sign = (diff > 0) - (diff < 0)
            key = f"{group}/{column}/{x - y:+d}/{sign:+d}"
            if key not in examples:
                examples[key] = one(eng, entry)
    if not examples:
        ap.error("No matching disagreement")
    print(json.dumps(examples, indent=2))


if __name__ == "__main__":
    main()
