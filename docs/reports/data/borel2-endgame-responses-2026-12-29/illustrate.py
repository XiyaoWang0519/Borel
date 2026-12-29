"""Show how a move chosen before unveiling the hands fares under different responders."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import zipfile

import gd
import numpy as np

from check_responses import REPLIES, proposal
from examples import line
from select_endings import N, engine, generate_deals, seed_for
from worlds import Root, hand_key


def describe(tables, replies, i):
    part = i // N
    data = json.loads(gzip.decompress(tables.read(f"played-{part:02}.json.gz")))
    extra = json.loads(gzip.decompress(replies.read(f"response-{part:02}.json.gz")))
    (row,) = (v for v in extra["rows"] if v["i"] == i)
    j = row["j"]
    q, r = data["questions"]["rows"][j], data["table"][j]
    assert q["i"] == i
    selected = proposal(q, r)
    assert selected == row["choices"]
    ref = engine()
    deal = generate_deals(N, seed_for(part))[i % N]
    root = Root(ref, deal, q)
    state = root.truth
    assert r["keys"][r["truth"]] == [list(h) for h in hand_key(state, q["seat"])]
    cards = [[gd.card_str(c) for c in state.hand(s)] for s in range(4)]
    prefix = []
    start = gd.MatchState()
    ref.set_deal(start, deal)
    for k in q["path"]:
        move = ref.legal_actions(start)[k]
        prefix.append([start.to_move, str(move)])
        ref.apply(start, move)
    result = {}
    for label in REPLIES:
        choices = {}
        for k, (path, order) in zip(sorted(set(selected)), row["routes"][label], strict=True):
            description = line(ref, state, path)
            assert path[0] == k and description["order"] == order
            choices[k] = description
        result[label] = choices
    matrix = np.asarray(r["returns"]).reshape(q["worlds"], q["legal"])
    diff = matrix[:, selected[1]] - matrix[:, selected[0]]
    assert (diff >= 0).all()
    return dict(
        i=i,
        seat=q["seat"],
        level=q["level"],
        remaining=cards,
        prefix=prefix[-8:],
        moves=[str(m) for m in ref.legal_actions(state)],
        selected=selected,
        tied=int((diff == 0).sum()),
        better=int((diff > 0).sum()),
        predicted=matrix[r["truth"]].tolist(),
        continuation=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("replies", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    assert __debug__
    with zipfile.ZipFile(a.tables) as t, zipfile.ZipFile(a.replies) as r:
        print(json.dumps([describe(t, r, i) for i in a.indices], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
