"""Reconstruct the first saved level, first two-level gain, and costly switches."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import zipfile

import gd

from examples import line
from select_endings import N, engine, generate_deals, seed_for
from worlds import Root, hand_key


def describe(ref, deal, r):
    q = r["q"]
    root = Root(ref, deal, q)
    seat = q["seat"]
    s = root.truth
    legal = ref.legal_actions(s)
    prefix = gd.MatchState()
    ref.set_deal(prefix, deal)
    last = []
    for idx in q["path"]:
        move = ref.legal_actions(prefix)[idx]
        last.append([prefix.to_move, str(move)])
        ref.apply(prefix, move)
    before, after = [line(ref, s, path) for path in r["grade"]["paths"]]
    assert [before["gain"], after["gain"]] == r["grade"]["net"]
    true = [list(x) for x in hand_key(s, seat)]
    return dict(
        i=q["i"],
        level=q["level"],
        seat=seat,
        hands=[[gd.card_str(c) for c in s.hand(j)] for j in range(4)],
        last=last[-8:],
        actions=[str(legal[k]) for k in r["top"]],
        means=r["record"]["means"],
        worlds=r["worlds"],
        true_draws=r["worlds"].count(true),
        earlier=before,
        chosen=after,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    assert __debug__
    ref = engine()
    examples = {}
    margins = Counter()
    turns = Counter()
    gain = Counter()
    draws = Counter()
    with zipfile.ZipFile(args.archive) as z:
        for name in sorted(z.namelist()):
            data = json.loads(gzip.decompress(z.read(name)))
            deals = generate_deals(N, seed_for(data["part"]))
            for r in data["rows"]:
                q = r["q"]
                distinct = len(set(map(str, r["worlds"])))
                draws[distinct] += 1
                if r["record"]["baseline"] == r["choice"]:
                    continue
                old, new = r["grade"]["net"]
                margins[f"{old} to {new}"] += 1
                tags = [
                    "three" if 0 in q["sizes"] else "four",
                    "lead" if q["opened"] else "reply",
                    str(distinct),
                ]
                for k in tags:
                    turns[k] += 1
                    gain[k] += new - old
                for case, yes in (
                    ("save", old < new < 0),
                    ("plus_two", new - old == 2),
                    ("loss", new < old),
                ):
                    if yes and case not in examples:
                        examples[case] = describe(ref, deals[q["i"] % N], r)
    print(
        json.dumps(
            dict(draws=draws, changes=turns, net=gain, results=margins, examples=examples),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
