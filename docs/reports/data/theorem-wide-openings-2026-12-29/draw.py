"""Re-deal the independent wide openings with the C++ rules and compare to the packaged Python rules."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import gd
import numpy as np

from eval.botzone import pyengine
from eval.botzone.mirror import rebuild
from eval.botzone.protocol import RoundLog, face_to_bz
from infra.history_artifacts import engine_digest

FIRST = 3696000000
STOP = FIRST + 300000
RULES = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def extract(state, engine, actions, seed):
    seat = state.to_move
    hand = [face_to_bz(f, d) for f, n in Counter(state.hand(seat)).items() for d in range(n)]
    assert len(set(hand)) == len(hand) == 27 and state.level == 0
    turns = [
        {
            "stage": "deal",
            "deliver": hand,
            "your_id": seat,
            "global": {"level": "2", "first": -1, "last": -1, "tribute": 0},
        },
        {"stage": "play", "history": [{}] * 4, "done": [], "pass_on": -1},
    ]
    obs = rebuild(RoundLog.from_turns(turns, [[]])).state
    assert obs.to_move == seat
    legal = obs.legal_actions()
    assert len(legal) == len(actions)
    native = np.stack([engine.encode_action(x, state, seat) for x in actions])
    portable = pyengine.encode_actions(legal, obs, seat)
    assert native.dtype == portable.dtype == np.float32
    np.testing.assert_array_equal(native, portable)
    digest = hashlib.sha256(portable.tobytes()).hexdigest()
    return dict(seed=seed, requests=turns, choices=len(actions), matrix=digest)


def sample():
    assert __debug__ and engine_digest() == RULES
    engine = gd.Engine(gd.RuleConfig.botzone())
    engine.auto_pass = False
    state = gd.MatchState()
    rows = []
    for seed in range(FIRST, STOP):
        engine.new_match(state, seed)
        assert state.phase == gd.Phase.Play and state.level == 0
        actions = engine.legal_actions(state)
        if len(actions) >= 4000:
            rows.append(extract(state, engine, actions, seed))
            print(seed, len(rows), len(actions), flush=True, file=sys.stderr)
            if len(rows) == 96:
                break
    assert len(set(r["matrix"] for r in rows)) == len(rows)
    return dict(first=FIRST, stop=seed + 1, engine=RULES, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    output = sample()
    if args.file.is_file():
        assert json.loads(args.file.read_bytes()) == output
    else:
        with args.file.open("x") as f:
            json.dump(output, f, separators=(",", ":"))
            f.write("\n")
    print(output["stop"] - FIRST, len(output["rows"]), sum(x["choices"] for x in output["rows"]))


if __name__ == "__main__":
    main()
