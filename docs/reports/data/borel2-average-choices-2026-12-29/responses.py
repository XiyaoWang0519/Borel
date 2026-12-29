"""Exploratory follow-up for B vs W. Condition on legal choices, never on the eventual result."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import gd

from recheck import POWER
from summarize import PARTS, consequences, intervals, read


def key(move):
    name, rank, _, _, size, _ = move
    return name, (size, rank) if name == "Bomb" else rank


def cards(xs):
    return [gd.card_str(c) for c in xs]


def describe(row, moves, picks, lines):
    return dict(
        i=row["i"],
        t=row["t"],
        seat=row["seat"],
        sizes=row["sizes"],
        level=row["level"],
        hand=cards(row["hand"]),
        holder=row["holder"],
        top=[row["top"][0], cards(row["top"][-1])],
        plays={
            name: dict(move=m[0], cards=cards(m[-1]), net=lines[k]["net"], order=lines[k]["order"])
            for name, m, k in zip("BW", moves, picks, strict=True)
        },
    )


def analyze(rows):
    counts = Counter()
    groups = defaultdict(list)
    examples = {}
    for q, r, lines in rows:
        if q["holder"] == -1:
            assert q["top"] is None
            counts["lead"] += 1
            continue
        opponent = (q["seat"] - q["holder"]) % 2
        side = "foe" if opponent else "mate"
        state = "live" if q["sizes"][q["holder"]] else "out"
        counts[side] += 1
        moves, picks = r["moves"][1:3], r["choices"][1:3]
        legal = gd.legal_actions(q["hand"], q["level"], key(q["top"]))
        assert all((*key(m), tuple(m[-1])) in legal for m in moves)
        assert any(name == "Pass" for name, _, _ in legal)
        assert len(legal) <= q["options"]
        counts["collapsed"] += int(len(legal) != q["options"])
        if not any(name in POWER for name, _, _ in legal):
            continue
        b, w = (int(m[0] in POWER) for m in moves)
        keep = int(b and moves[1][0] == "Pass")
        spend = int(w and moves[0][0] == "Pass")
        b_k, w_k = picks
        y = consequences(lines, w_k, b_k)
        assert not (keep and spend)
        tags = ["all", side, side + "_" + state]
        if keep or spend:
            direction = "save" if keep else "spend"
            counts["->".join(m[0] for m in moves)] += 1
            sign = "tie" if not y["net"] else ("up" if y["net"] > 0 else "down")
            tag = f"{side}_{direction}_{sign}"
            if tag not in examples:
                examples[tag] = describe(q, moves, picks, lines)
            tags += [direction, side + "_" + direction]
        for tag in tags:
            groups[tag].append(
                dict(
                    B_bomb=b,
                    W_bomb=w,
                    d_bomb=w - b,
                    save=keep,
                    spend=spend,
                    d_saves=keep - spend,
                    via_saves=(keep + spend) * y["net"],
                    **y,
                )
            )
    return dict(
        counts=counts,
        groups={
            tag: dict(
                n=len(rs),
                B=sum(r["B_bomb"] for r in rs),
                W=sum(r["W_bomb"] for r in rs),
                saved=sum(r["save"] for r in rs),
                spent=sum(r["spend"] for r in rs),
                stats=intervals(rs),
            )
            for tag, rs in groups.items()
        },
        examples=examples,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    assert __debug__
    rows, _ = read(args.games, args.archive, PARTS)
    print(json.dumps(analyze(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
