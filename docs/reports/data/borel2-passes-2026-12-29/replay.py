"""Independently rebuild the deal set, questions and outcomes without actor weights."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import zipfile

import gd

from draw import N, PARTS, SKETCH, SOURCE, ENGINE, seed_for
from eval.duplicate import generate_deals
from infra.history_artifacts import engine_digest
from judge import verify
from pairs import Position, select
from recheck import read
from score import POLICIES, Visible


def legal_reply(state: gd.MatchState, seat: int, top: gd.Action) -> int:
    moves = gd.legal_actions(state.hand(seat), state.level, ("Pair", top.key))
    kinds = {name for name, _, _ in moves} - {"Pass"}
    return 2 if "Pair" in kinds else int(bool(kinds))


def replay(data: Path, parts: int) -> Counter:
    assert __debug__ and 1 <= parts <= PARTS and engine_digest() == ENGINE
    checked, meta = read(data, parts)
    versions, sketch, source, engine = meta["versions"]
    assert (sketch, source, engine) == (SKETCH, SOURCE, ENGINE)
    assert {n: value["policy"] for n, value in versions.items()} == POLICIES
    rows = {(r["i"], r["group"]): r for r in checked}
    counts = Counter()
    e = gd.Engine(gd.RuleConfig.house())
    e.auto_pass = False
    with zipfile.ZipFile(data) if data.is_file() else nullcontext(None) as z:
        for part in range(parts):

            def load(folder: str):
                path = f"{folder}/part-{part:02}.json.gz"
                return json.loads(gzip.decompress(z.read(path) if z else (data / path).read_bytes()))

            deals = generate_deals(N, seed_for(part))
            draw = load("draw")
            expected = [q for d, r in zip(deals, draw["rows"], strict=True) for q in select(e, d, r)]
            assert expected == load("questions")
            counts["deals"] += N
            counts["picks"] += sum(len(r["picks"]) for r in draw["rows"])
            unique = {}
            for q in expected:
                counts[q["group"]] += 1
                row = rows.pop((q["i"], q["group"]))
                root = Position(e, deals[q["i"] % N], q["a"])
                face = Visible.from_position(root)
                assert face.target == row["target"]
                for model in row["answers"].values():
                    assert len(face.types) == model["choices"]
                    for field in ("a", "b", "reviews"):
                        if field in model:
                            choice = model[field]
                            assert face.types[choice["choice"]] == choice["move"]
                if face.target is not None:
                    reply = [
                        legal_reply(root.state, (root.seat + r) % 4, root.legal[face.target])
                        for r in (1, 3)
                    ]
                    assert reply == row["replies"]
                    counts["labels"] += len(reply)
                for k, line in row["lines"].items():
                    key = (q["i"], len(q["a"]), int(k))
                    if key in unique:
                        assert unique[key] == line
                    else:
                        assert all(type(pick) is int and pick >= 0 for pick in line["picks"])
                        verify(e, root, line)
                        counts["steps"] += len(line["picks"])
                        unique[key] = line
            counts["lines"] += len(unique)
    assert not rows
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    print(json.dumps(replay(args.data, args.parts), sort_keys=True))
