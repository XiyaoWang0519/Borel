"""Which greedy choices are impossible under every convex blend of the two raw score vectors?"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import zipfile

import numpy as np

from recheck import N, PARTS, read_one
from summarize import intervals, move_ranks, read


def ratio_window(a, b, pick):
    """Intersect all winner constraints in exact arithmetic. Earlier rivals win ties."""
    a, b = [list(map(Fraction.from_float, map(float, v))) for v in (a, b)]
    lo, hi = Fraction(0), Fraction(1)
    open_lo = open_hi = False
    for j in range(len(a)):
        if j == pick:
            continue
        gap_a, gap_b = a[pick] - a[j], b[pick] - b[j]
        strict = j < pick
        slope = gap_a - gap_b
        if slope == 0:
            if gap_b < 0 or (strict and gap_b == 0):
                return None
            continue
        cut = -gap_b / slope
        if slope > 0:
            if cut > lo:
                lo, open_lo = cut, strict
            elif cut == lo:
                open_lo |= strict
        else:
            if cut < hi:
                hi, open_hi = cut, strict
            elif cut == hi:
                open_hi |= strict
        if lo > hi or (lo == hi and (open_lo or open_hi)):
            return None
    # Check an exact witness, including a window that contains a single winning tie.
    t = (lo + hi) / 2
    assert max(range(len(a)), key=lambda i: t * a[i] + (1 - t) * b[i]) == pick
    return (lo, hi)


def position(scores, k):
    return 1 + int((scores > scores[k]).sum()) + int((scores[:k] == scores[k]).sum())


def analyze(entries, archive):
    lookup = {q["i"]: (q, r, lines) for q, r, lines in entries}
    results = defaultdict(list)
    examples = {}
    counts = Counter()
    with zipfile.ZipFile(archive) as src:
        for part in range(PARTS):
            rows, _ = read_one(src, "score", part)
            for q, r in zip(rows["rows"], rows["answers"], strict=True):
                i = q["i"]
                assert i // N == part and q == lookup[i][0]
                a, b, w, _, l, p = r["choices"]
                if w in (a, b):
                    continue
                raw = np.frombuffer(base64.b64decode(r["scores"], validate=True), dtype="<f4").reshape(
                    4, -1
                )
                assert all(j == int(s.argmax()) for s, j in zip(raw, r["choices"][:4], strict=True))
                ra, rb = [position(s, w) for s in raw[:2]]
                assert min(ra, rb) > 1
                feasible = ratio_window(*raw[:2], w)
                # If both parents use the same winner it wins every convex blend.
                assert a != b or feasible is None
                assert l != w or feasible is not None
                assert l != w or feasible[0] <= Fraction(1, 2) <= feasible[1]
                ma, mb, mw = r["moves"][:3]
                new_ranks = move_ranks(mw) not in [move_ranks(m) for m in (ma, mb)]
                different_type = mw[0] not in {ma[0], mb[0]}
                solo = feasible is None
                dominated = bool(np.any(np.all(raw[:2] > raw[:2, w, None], axis=0)))
                assert not dominated or solo
                # Every blend, including a convex mixture of probabilities,
                # must prefer this same rival under strict two-model dominance.
                assert not dominated or p != w
                lines = lookup[i][2]
                values = dict(
                    impossible=int(solo),
                    dominated=int(dominated),
                    new_ranks=int(new_ranks),
                    new_type=int(different_type),
                    both_top_2=int(max(ra, rb) <= 2),
                    both_top_3=int(max(ra, rb) <= 3),
                    both_top_5=int(max(ra, rb) <= 5),
                    neither_top_3=int(min(ra, rb) > 3),
                    both_blends=int(w == l == p),
                    equal_logits=int(w == l),
                    equal_probs=int(w == p),
                    net=lines[w]["net"] - lines[b]["net"],
                )
                tags = ["outside", "agree" if a == b else "split", "impossible" if solo else "possible"]
                if new_ranks:
                    tags.append("new_ranks")
                if different_type:
                    tags.append("new_type")
                if a != b:
                    tags.append("split_impossible" if solo else "split_possible")
                for k in tags:
                    results[k].append(values)
                counts[tuple(sorted((ra, rb)))] += 1
                example = f"{'same' if a == b else 'split'}_{'impossible' if solo else 'possible'}"
                if different_type and example not in examples:
                    examples[example] = dict(
                        i=i,
                        t=q["t"],
                        seat=q["seat"],
                        sizes=q["sizes"],
                        hand=q["hand"],
                        level=q["level"],
                        top=q["top"],
                        moves=r["moves"][:3],
                        choices=[a, b, w],
                        ranks=[ra, rb],
                        scores=raw[:3, [a, b, w]].tolist(),
                        weight_a=None if solo else [str(x) for x in feasible],
                    )
    return dict(
        groups={
            k: dict(n=len(v), sums={f: sum(item[f] for item in v) for f in v[0]}, intervals=intervals(v))
            for k, v in results.items()
        },
        positions=[[list(k), n] for k, n in sorted(counts.items())],
        examples=examples,
    )


def test_windows():
    # Differences are at most 2. All crossings within [0,1] lie on the
    # twelfths grid. Check every crossing and interval with integer scores.
    for values in product((-1, 0, 1), repeat=6):
        a, b = values[:3], values[3:]
        winners = {max(range(3), key=lambda k: a[k] * n + b[k] * (24 - n)) for n in range(25)}
        assert winners == {k for k in range(3) if ratio_window(a, b, k) is not None}

    assert ratio_window([2, 0], [0, 2], 0) == (Fraction(1, 2), 1)
    assert ratio_window([1, 2, 0], [1, 0, 2], 0) == (Fraction(1, 2), Fraction(1, 2))
    assert ratio_window([2, 0, 1], [0, 2, 1], 2) is None
    assert ratio_window([1, 1, 0], [1, 1, 3], 1) is None
    assert ratio_window([3, 0, 2], [0, 3, 2], 2) == (Fraction(1, 3), Fraction(2, 3))
    assert ratio_window([3, 1, 0], [3, 2, 1], 0) == (0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    assert __debug__
    test_windows()
    rows, _ = read(args.games, args.archive, PARTS)
    print(json.dumps(analyze(rows, args.archive), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
