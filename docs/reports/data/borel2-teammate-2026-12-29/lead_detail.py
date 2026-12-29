"""Explore what happens before the next free lead. The hands below are judge-only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import gd
import numpy as np

from draw import N, PARTS, seed_for
from eval.duplicate import generate_deals
from positions import Position, engine, signature
from recheck import intervals, read


def first_trick(ref, pos, record):
    """Score one recorded line without invoking a player or changing the public prefix."""
    state = gd.MatchState.deserialize(pos.state.serialize())
    assert state.top_is_open
    mate = pos.seat ^ 2
    free = None
    mate_first = None
    mate_out = foe_out = own_out = False
    for j, k in enumerate(record["picks"]):
        assert state.phase == gd.Phase.Play
        if j and state.top_is_open:
            assert record["lead"] == (state.to_move - pos.seat) % 4
            break
        seat = state.to_move
        legal = ref.legal_actions(state)
        assert 0 <= k < len(legal)
        a = legal[k]
        if j == 0:
            kind, rank, _, _, size, _ = signature(a)
            top = (kind, (size, rank) if kind == "Bomb" else rank)
            hand = state.hand(mate)
            free = any(len(cs) == len(hand) for _, _, cs in gd.legal_actions(hand, state.level, top))
        done = len(a.cards) == len(state.hand(seat))
        if seat == mate:
            if mate_first is None:
                mate_first = done
            mate_out |= done
        elif seat == pos.seat:
            own_out |= done
        else:
            foe_out |= done
        ref.apply(state, a)
    else:
        assert record["lead"] == -1 and state.phase == gd.Phase.RoundEnd
    assert free is not None
    return dict(
        could_finish=free,
        first_chance=bool(mate_first),
        mate_out=mate_out,
        foe_out=foe_out,
        own_out=own_out,
        mate_first=record["order"][0] == mate,
        own_first=record["order"][0] == pos.seat,
        mate_lead=record["lead"] == 2,
        net=record["net"],
    )


def compare(ref, pos, first, second):
    a, b = (first_trick(ref, pos, x) for x in (first, second))
    return {k: int(a[k]) - int(b[k]) for k in a}


def analyze(entries):
    rows = defaultdict(list)
    ref = engine()
    part = None
    fields = None
    observations = []
    for q, actions, lines, alt in entries:
        assert q["group"] == "lead"
        n = q["sizes"][q["seat"] ^ 2]
        a, b = (actions[t] for t in ("u16824", "theorem"))
        x, y = (m["index"] for m in (a, b))
        single = int(a["move"][0] == "Single") - int(b["move"][0] == "Single")
        diff = {}
        labels = ["all", f"hand_{n}"]
        if x != y:
            if part != q["i"] // N:
                part = q["i"] // N
                deals = generate_deals(N, seed_for(part))
            pos = Position(ref, deals[q["i"] % N], q)
            for kind, logs in (("sketch", lines), ("team", alt)):
                values = compare(ref, pos, logs[x], logs[y])
                diff.update({kind + "_" + k: v for k, v in values.items()})
            if fields is None:
                fields = tuple(diff)
            assert tuple(diff) == fields
            direction = {0: "other", -1: "only_theorem_single", 1: "only_borel_single"}[single]
            labels += [direction, f"hand_{n}_{direction}"]
        observations.append((labels, single, diff))
    for labels, single, values in observations:
        values = dict(d_single=single, **(values or dict.fromkeys(fields, 0)))
        for tag in labels:
            rows[tag].append(values)
    result = {}
    for name, sample in rows.items():
        data = np.array([list(row.values()) for row in sample], dtype=float)
        result[name] = dict(n=len(sample), estimates=dict(zip(sample[0], intervals(data), strict=True)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("answers", type=Path)
    args = p.parse_args()
    assert __debug__
    entries, _ = read(args.games, args.answers, PARTS, False)
    print(json.dumps(analyze(entries["lead"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
