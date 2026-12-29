"""First flip to a win, first costly switch and first gain after first place is taken."""

from pathlib import Path
import argparse
import gzip
import json
import zipfile

import gd

from check_endings import choices
from select_endings import N, engine, generate_deals, seed_for
from worlds import Root, hand_key


def line(ref, state, record):
    branch = gd.MatchState.deserialize(state.serialize())
    result = []
    picks = iter(record)
    while branch.phase == gd.Phase.Play:
        legal = ref.legal_actions(branch)
        k = 0 if len(legal) == 1 and legal[0].is_pass else next(picks)
        result.append([branch.to_move, str(legal[k])])
        ref.apply(branch, legal[k])
    assert next(picks, None) is None
    end = ref.end_round(branch)
    return dict(path=result, order=list(end.order), gain=int(end.seat_return[state.to_move]))


def illustrate(ref, deal, q, r):
    root = Root(ref, deal, q)
    s = root.truth
    idx = r["truth"]
    assert idx == r["keys"].index([list(h) for h in hand_key(s, q["seat"])])
    a, u, b, naive, learned, uniform, belief, values = choices(q, r)
    moves = ref.legal_actions(s)
    h = q["seat"]
    before = gd.MatchState()
    ref.set_deal(before, deal)
    prefix = []
    for k in q["path"]:
        move = ref.legal_actions(before)[k]
        prefix.append([before.to_move, str(move)])
        ref.apply(before, move)
    start = len(moves) * idx
    plans = {i: line(ref, s, r["lines"][start + i]) for i in sorted({a, u, b})}
    assert all(p["gain"] == values[idx, k] for k, p in plans.items())
    return dict(
        i=q["i"],
        level=q["level"],
        seat=h,
        hands=[s.hand(i) for i in range(4)],
        last=prefix[-8:],
        actions=list(map(str, moves)),
        uniform=naive.tolist(),
        belief=learned.tolist(),
        probability_true=[float(uniform[idx]), float(belief[idx])],
        real=values[idx].tolist(),
        choices=[a, u, b],
        plans=plans,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    assert __debug__
    ref = engine()
    found = {}
    with zipfile.ZipFile(args.archive) as z:
        for name in sorted(z.namelist()):
            data = json.loads(gzip.decompress(z.read(name)))
            meta = data["questions"]
            for q, r in zip(meta["rows"], data["table"], strict=True):
                a, _, b, *_, values = choices(q, r)
                v = values[r["truth"]]
                for key, test in (
                    ("flip", v[b] > 0 > v[a]),
                    ("mistake", v[b] < v[a]),
                    ("after_first", v[b] > v[a] and 0 in q["sizes"]),
                ):
                    if key not in found and test:
                        d = generate_deals(N, seed_for(meta["part"]))[q["i"] % N]
                        found[key] = illustrate(ref, d, q, r)
                if len(found) == 3:
                    print(json.dumps(found, indent=2))
                    return
    raise ValueError("missing expected example")


if __name__ == "__main__":
    main()
