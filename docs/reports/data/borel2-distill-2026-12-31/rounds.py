"""Two team assignments per held-out deal. Reuse the verified all-original prefix."""

import gzip
import json
import math
import sys

import gd
import torch
from extract import (
    ACTOR,
    ENGINE,
    GAMES,
    POLICY,
    D,
    N,
    embed,
    engine,
    generate_deals,
    load,
    seed_for,
)

from eval.duplicate import deal_set_sha256


def eligible(s, legal):
    seat = s.to_move
    own = s.hand_size(seat)
    if (
        not 2 <= own <= 8
        or not 2 <= len(legal) <= 6
        or any(len(a.cards) == own for a in legal)
    ):
        return False
    sizes = [s.hand_size((seat + j) % 4) for j in (1, 2, 3)]
    return (
        sum(sizes) <= 8
        and sizes.count(0) <= 1
        and math.factorial(sum(sizes))
        <= 32 * math.prod(math.factorial(x) for x in sizes)
    )


def scan(ref, deal, g):
    s = gd.MatchState()
    ref.set_deal(s, deal)
    path = []
    choices = iter(g["picks"])
    while s.phase == gd.Phase.Play:
        legal = ref.legal_actions(s)
        k = 0 if len(legal) == 1 and legal[0].is_pass else next(choices)
        if eligible(s, legal):
            q = dict(
                i=g["i"],
                seat=s.to_move,
                step=len(path),
                path=list(path),
                legal=len(legal),
                sizes=[s.hand_size((s.to_move + j) % 4) for j in (1, 2, 3)],
            )
            yield deal, q, None, k
        path.append(k)
        ref.apply(s, legal[k])
    result = ref.end_round(s)
    assert (
        next(choices, None) is None
        and list(result.order) == g["order"]
        and result.seat_return[0] == g["net"]
    )


def games(part):
    raw = (GAMES / f"draw/part-{part}.json.gz").read_bytes()
    g = json.loads(gzip.decompress(raw))
    assert g["part"] == part and g["seed"] == seed_for(part) and g["kv_cache"]
    assert (g["file"], g["engine"], g["policy"]) == (ACTOR, ENGINE, POLICY)
    deals = generate_deals(N, g["seed"])
    assert deal_set_sha256(deals) == g["hash"] and len(g["rows"]) == N
    return deals, g["rows"]


@torch.no_grad()
def prepare(p, e, part):
    deals, gs = games(part)
    tasks = [row for deal, g in zip(deals, gs, strict=True) for row in scan(e, deal, g)]
    saved = []
    for j in range(0, len(tasks), 24):
        block = tasks[j : j + 24]
        z, l, off = embed(p, e, block)
        for ix, (_, q, _, k) in enumerate(block):
            a, b = off[ix : ix + 2]
            u, v = z[a:b], l[a:b]
            if int(v.argmax()) != k or float(-torch.diff(v.topk(2).values)[0]) < 0.001:
                u, v, _ = embed(p, e, [block[ix]])
            saved.append((q, u.clone(), int(v.argmax()), k))
    torch.save(saved, D / f"open-{part}.pt")
    print("open", part, len(tasks), sum(v != k for q, u, v, k in saved), flush=True)


if __name__ == "__main__":
    model = load()
    ref = engine()
    for n in range(int(sys.argv[1]), 20025, 2):
        prepare(model, ref, n)
