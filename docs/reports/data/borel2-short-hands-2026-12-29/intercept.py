"""Audit what survives the next opponent. Reuses only the two recorded, public-policy choices."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import gd
import numpy as np

import check_feed
from draw import N, PARTS, seed_for
from eval.duplicate import generate_deals
from lead_detail import first_trick
from positions import Position, engine
from probability import adjust
from recheck import intervals, read
from short_hands import finish, strength

SEED = 2026122962
FIELDS = ("free", "lowered", "bombed", "available", "declined", "exit", "net", "ours_first")


def line(ref, pos, game, free):
    """Check legality and the first chance to play. All state here belongs to the judge."""
    mate = pos.seat ^ 2
    left = (pos.seat + 1) % 4
    detail = first_trick(ref, pos, game)
    assert bool(detail["could_finish"]) == free
    state = gd.MatchState.deserialize(pos.state.serialize())
    picks = iter(game["picks"])
    ref.apply(state, pos.legal[next(picks)])
    between = None
    if state.to_move == left:
        between = ref.legal_actions(state)[next(picks)]
        ref.apply(state, between)
    can = out = False
    if state.phase == gd.Phase.Play:
        assert state.to_move == mate and not state.top_is_open
        legal = ref.legal_actions(state)
        n = len(state.hand(mate))
        can = any(len(a.cards) == n for a in legal)
        out = len(legal[next(picks)].cards) == n
    assert out == detail["first_chance"] and int(out) <= int(can) <= int(free)
    blocked = bool(free and not can)
    if blocked:
        assert between is not None and not between.is_pass
    bomb = blocked and between.type not in ("Single", "Pair")
    return np.asarray(
        [
            free,
            blocked and not bomb,
            bomb,
            can,
            can and not out,
            out,
            game["net"],
            game["order"][0] % 2 == pos.seat % 2,
        ],
        np.int64,
    )


def preferences(scores, unseen, sizes, levels, keys):
    # Only publicly available scores, sizes and first moves. No judge data.
    weights = adjust(scores, unseen, sizes)
    for w, u, s, level, (a, b, _) in zip(weights, unseen, sizes, levels, keys, strict=True):
        p, _ = finish(w[None], u, s, int(level))
        u_score = p[0, a] if a >= 0 else 0.0
        t_score = p[0, b] if b >= 0 else 0.0
        # Post hoc check: all matching one- or two-card replies have
        # nested success sets, whatever weight is given to each hand.
        u_count = p[1, a] if a >= 0 else 0.0
        t_count = p[1, b] if b >= 0 else 0.0
        assert (t_score > u_score) == (t_count > u_count)
        yield bool(t_score > u_score)


def analyze(entries, features):
    ref = engine()
    part = None
    rows = defaultdict(list)
    take = list(
        preferences(
            features["scores"][0],
            features["unseen"],
            features["sizes"],
            features["rows"][:, 2],
            features["keys"],
        )
    )
    assert len(entries) == len(take)
    for j, (q, choices, lines, alt) in enumerate(entries):
        assert tuple(features["rows"][j]) == tuple(q[k] for k in ("i", "t", "level", "seat"))
        i = q["i"]
        a, b = (choices[t]["index"] for t in ("u16824", "theorem"))
        n = int(features["sizes"][j, 1])
        if a != b:
            if part != i // N:
                part = i // N
                deals = generate_deals(N, seed_for(part))
            pos = Position(ref, deals[i % N], q)
            hand = np.repeat(np.arange(54), features["mate"][j])
            top = strength(hand[None], q["level"])[0]
            free = [0 <= v < top for v in features["keys"][j, :2]]
        else:
            assert not take[j]
        for name, games in (("sketch", lines), ("team", alt)):
            left, right = np.zeros((2, len(FIELDS)), np.int64)
            if a != b:
                left = line(ref, pos, games[a], free[0])
                right = line(ref, pos, games[b], free[1])
            rows[f"{name}_{n}"].append((a != b, take[j], left, right))
    return rows


def summarize(rows):
    different, switch, left, right = (np.asarray(x) for x in zip(*rows, strict=True))
    assert (~switch | different).all()
    assert ((left[:, 0] == left[:, 1:4].sum(1)) & (right[:, 0] == right[:, 1:4].sum(1))).all()
    d = left - right
    gain = -d * switch[:, None]
    results = dict(n=len(d), different=int(different.sum()), switch=int(switch.sum()))
    for name, x in (("borel", left), ("theorem", right)):
        results[name + "_in_differences"] = dict(zip(FIELDS, x.sum(0).tolist(), strict=True))
    for name, x in (("borel_minus_theorem", d), ("switch_minus_borel", gain)):
        results[name] = dict(zip(FIELDS, intervals(x.astype(float), seed=SEED), strict=True))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rounds", "choices", "feed"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", type=int, help="Validation only for a prefix")
    a = p.parse_args()
    parts = a.check or PARTS
    assert __debug__ and 0 < parts <= PARTS
    x, _ = check_feed.read(a.feed, a.rounds, a.choices, parts)
    groups, _ = read(a.rounds, a.choices, parts, False)
    subset = [e for e in groups["lead"] if e[0]["sizes"][e[0]["seat"] ^ 2] <= 2]
    rows = analyze(subset, x)
    if a.check:
        print({k: len(v) for k, v in rows.items()})
    else:
        result = {k: summarize(v) for k, v in rows.items()}
        for n, c in ((1, -89), (2, 29)):
            for tag in ("sketch", "team"):
                r = result[f"{tag}_{n}"]
                assert r["borel_in_differences"]["free"] - r["theorem_in_differences"]["free"] == c
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
