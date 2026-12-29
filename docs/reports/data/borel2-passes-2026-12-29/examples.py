"""The first lead-pair vs lead-single switch of each sign, with the same true continuation policy."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import zipfile

import gd
from draw import N, PARTS, seed_for
from eval.duplicate import generate_deals
from pairs import Position
from recheck import read


def examples(path: Path):
    rows, _ = read(path, PARTS)
    examples = {}
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    with zipfile.ZipFile(path) as archive:
        for row in rows:
            if row["group"] != "low":
                continue
            picks = row["answers"]["u16824"]
            a, b = picks["a"], picks["b"]
            if a["move"] != "Pair" or b["move"] != "Single":
                continue
            left, right = [row["lines"][str(k["choice"])] for k in (a, b)]
            diff = left["net"] - right["net"]
            direction = (diff > 0) - (diff < 0)
            if direction in examples:
                continue
            part, index = divmod(row["i"], N)
            deal = generate_deals(N, seed_for(part))[index]
            questions = json.loads(gzip.decompress(archive.read(f"questions/part-{part:02}.json.gz")))
            (q,) = (q for q in questions if q["i"] == row["i"] and q["group"] == "low")
            root = Position(engine, deal, q["a"])
            before = Position(engine, deal, q["a"][:-4])
            m = before.legal[q["a"][-4]]
            assert m.type == "Pair" and m.key == q["key"]

            def cards(hand):
                return [gd.card_str(c) for c in hand]

            history = []
            for line in (left, right):
                state = gd.MatchState.deserialize(root.state.serialize())
                steps = []
                for k in line["picks"]:
                    legal = engine.legal_actions(state)
                    action = legal[k]
                    steps.append(
                        dict(
                            seat=(state.to_move - root.seat) % 4,
                            move=action.type,
                            cards=cards(action.cards),
                        )
                    )
                    engine.apply(state, action)
                assert engine.end_round(state).seat_return[root.seat] == line["net"]
                history.append(dict(net=line["net"], steps=steps))
            examples[direction] = dict(
                i=row["i"],
                level=gd.card_str(deal.level * 4)[1:],
                recent=cards(m.cards),
                hand=cards(root.state.hand(root.seat)),
                remaining=[len(root.state.hand((root.seat + j) % 4)) for j in range(4)],
                real=history[0],
                split=history[1],
            )
            if len(examples) == 3:
                return list(examples.values())
    raise AssertionError("missing switch type")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    print(json.dumps(examples(p.parse_args().path), indent=2))
