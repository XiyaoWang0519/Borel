"""First neutral, favorable and unfavorable Theorem pass-to-bomb switches in deal order."""

from pathlib import Path
import sys

import gd

from challenges import Prefix, engine
from episodes import N, PARTS, deals, load


def cards(indices):
    return [gd.card_str(c) for c in indices]


def examples(path):
    seen = set()
    for i in range(PARTS):
        rows = load(path, i, "positions")[0]["rows"]
        ans = load(path, i, "answers")[0]["answers"]
        net = {(r["j"], r["picks"][0]): r["net"] for r in load(path, i, "roll")[0]["results"]}
        for j, q in enumerate(rows):
            decision = ans["theorem"][j]
            if q["group"] != "payer" or [m[0] for m in decision["moves"]] != ["Pass", "Bomb"]:
                continue
            before, after = [net[j, k] for k in decision["indices"]]
            change = (before < after) - (before > after)
            if change in seen:
                continue
            seen.add(change)
            ref = engine()
            pos = Prefix(ref, deals(i)[q["i"] % N])
            print("deal", q["i"], "level", gd.card_str(q["level"] * 4), "unseen", q["unseen"])
            for t, k in enumerate(q["prefix"]):
                actions = ref.legal_actions(pos.state)
                if t >= len(q["prefix"]) - 4:
                    print(t, pos.state.to_move, actions[k].type, cards(actions[k].cards))
                pos.step(ref, actions, k)
            print(
                "to move",
                pos.state.to_move,
                "remaining",
                [len(pos.state.hand(s)) for s in range(4)],
                "change to",
                cards(decision["moves"][1][-1]),
                "outcomes",
                before,
                after,
            )
            if len(seen) == 3:
                return
    raise ValueError("missing one or more switch types")


if __name__ == "__main__":
    examples(Path(sys.argv[1]))
