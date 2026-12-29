"""Choose short, fully enumerable continuations without consulting the tested policy."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import zipfile

import gd

from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.duplicate import deal_set_sha256, generate_deals
from infra.history_artifacts import engine_digest


def engine():
    eng = gd.Engine(gd.RuleConfig.house())
    eng.auto_pass = False
    return eng


def public_pool(state, seat):
    cards = Counter({k: 2 for k in range(54)})
    cards.subtract(state.hand(seat))
    for s in range(4):
        cards.subtract(state.played(s))
    assert min(cards.values()) >= 0
    return sorted(cards.elements())


def sizes(state, seat):
    return tuple(len(state.hand((seat + 1 + i) % 4)) for i in range(3))


def support(pool, counts):
    """Exact multiplicities of face-level hands under uniform physical dealing."""
    assert len(pool) == sum(counts)
    out = Counter()
    for first in itertools.combinations(range(len(pool)), counts[0]):
        rest = [i for i in range(len(pool)) if i not in first]
        for second in itertools.combinations(rest, counts[1]):
            last = [i for i in rest if i not in second]
            key = tuple(tuple(pool[i] for i in group) for group in (first, second, last))
            out[key] += 1
    assert sum(out.values()) == math.factorial(len(pool)) // math.prod(math.factorial(x) for x in counts)
    return out


def candidate(state, legal):
    seat = int(state.to_move)
    own = len(state.hand(seat))
    if not 2 <= own <= 8 or not 2 <= len(legal) <= 6 or any(len(a.cards) == own for a in legal):
        return None
    counts = sizes(state, seat)
    if sum(counts) > 8 or counts.count(0) > 1:
        return None
    copies = math.factorial(sum(counts)) // math.prod(math.factorial(x) for x in counts)
    if copies > 32:
        return None
    pool = public_pool(state, seat)
    worlds = len(support(pool, counts))
    if worlds < 2 or worlds * len(legal) > 96:
        return None
    return dict(
        seat=seat,
        sizes=counts,
        own=own,
        legal=len(legal),
        copies=copies,
        worlds=worlds,
        opened=bool(state.top_is_open),
        level=state.level,
    )


def scan(eng, deal, game):
    state = gd.MatchState()
    eng.set_deal(state, deal)
    options = []
    moves = iter(game["picks"])
    path = []
    while state.phase == gd.Phase.Play:
        legal = eng.legal_actions(state)
        if q := candidate(state, legal):
            options.append(dict(q, step=len(path)))
        k = 0 if len(legal) == 1 and legal[0].is_pass else next(moves)
        assert 0 <= k < len(legal)
        path.append(k)
        eng.apply(state, legal[k])
    assert next(moves, None) is None and state.phase == gd.Phase.RoundEnd
    result = eng.end_round(state)
    assert list(result.order) == game["order"] and result.seat_return[0] == game["net"]
    if options:
        i = game["i"]
        row = random.Random(3294750000 + i).choice(options)
        return dict(row, i=i, eligible=len(options), path=path[: row["step"]])
    return None


def records(games, part):
    raw = games.read(f"draw/part-{part:02d}.json.gz")
    meta = json.loads(gzip.decompress(raw))
    assert meta["source"] == SOURCE and meta["engine"] == ENGINE and meta["policy"] == SKETCH
    assert meta["part"] == part and meta["seed"] == seed_for(part) and meta["deals"] == N
    deals = generate_deals(N, seed_for(part))
    assert deal_set_sha256(deals) == meta["hash"]
    ref = engine()
    rows = []
    for j, (deal, game) in enumerate(zip(deals, meta["rows"], strict=True)):
        assert game["i"] == part * N + j
        if row := scan(ref, deal, game):
            rows.append(row)
    return dict(part=part, sha=hashlib.sha256(raw).hexdigest(), rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--parts", type=int, default=PARTS)
    args = ap.parse_args()
    assert __debug__ and engine_digest() == ENGINE and 1 <= args.parts <= PARTS
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.games) as archive:
        for part in range(args.parts):
            target = args.output / f"roots-{part:02d}.json.gz"
            if target.exists():
                continue
            packet = records(archive, part)
            with target.open("xb") as f:
                f.write(
                    gzip.compress(
                        json.dumps(packet, allow_nan=False, separators=(",", ":")).encode(), mtime=0
                    )
                )
            rows = packet["rows"]
            print(
                part,
                len(rows),
                sum(q["worlds"] * q["legal"] for q in rows),
                sum(0 not in q["sizes"] for q in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
