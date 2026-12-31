"""Evaluate frozen choices without search. Pack full games and the independent transfer probe."""

import copy
import gzip
import json
import sys
import time
from collections import defaultdict

import gd
import torch
from extract import D, N, Root, engine, load
from fit import METHODS, SEEDS
from rounds import eligible, games
from train.history_events import apply_and_observe


def models(p):
    heads = {}
    for method in METHODS:
        for seed in SEEDS:
            key = f"{method}-{seed}"
            net = copy.deepcopy(p.actor.candidate_router.score_head)
            net.load_state_dict(torch.load(D / f"{key}.pt", weights_only=True))
            heads[key] = net.eval()
    return heads


def rate(head, z):
    v = head(z).flatten()
    assert torch.isfinite(v).all()
    return int(v.argmax())


def features(p, e, s, legal):
    x = p.decision_inputs(e, s, legal)
    cache = []
    h = p.actor.candidate_router.score_head.register_forward_pre_hook(
        lambda m, a: cache.append(a[0])
    )
    try:
        logits, _ = p.actor.score_candidates(x)
    finally:
        h.remove()
    (z,) = cache
    assert torch.isfinite(logits).all()
    return int(logits.argmax()), z


def finish(e, p, team, deal, q, heads):
    root = Root(e, deal, q)
    p.stream = root.stream

    # Every arm shares the same prefix until an actual difference in play.
    def step(s, observer, active, route):
        while s.phase == gd.Phase.Play:
            legal = e.legal_actions(s)
            if len(legal) == 1:
                k = 0
            else:
                observer.begin_decision(s)
                k, z = features(observer, e, s, legal)
                if s.to_move % 2 == team and eligible(s, legal):
                    groups = defaultdict(dict)
                    for name, net in active.items():
                        groups[rate(net, z)][name] = net
                    if len(groups) > 1:
                        for move, sub in groups.items():
                            b = gd.MatchState.deserialize(s.serialize())
                            branch = copy.copy(observer)
                            branch.stream = copy.deepcopy(observer.stream)
                            apply_and_observe(e, b, legal[move], [branch])
                            yield from step(b, branch, sub, route + [move])
                        return
                    k = next(iter(groups))
            apply_and_observe(
                e, s, legal[k], [observer], forced=len(legal) == 1 and legal[0].is_pass
            )
            route.append(k)
        res = e.end_round(s)
        for name in active:
            yield name, [q["step"], route, list(res.order), int(res.seat_return[team])]

    return dict(step(root.truth, p, heads, []))


@torch.no_grad()
def play(p, heads, part):
    e = engine()
    deals, gs = games(part)
    keys = list(heads)
    cache = torch.load(D / f"open-{part}.pt", weights_only=True)
    changes = defaultdict(dict)
    for q, z, base, k in cache:
        assert base == k
        group = changes[q["i"], q["seat"] % 2]
        for key, net in heads.items():
            if key not in group and (choice := rate(net, z)) != base:
                group[key] = (q, choice)
    rows = []
    for (i, team), data in changes.items():
        j = i % N
        assert gs[j]["i"] == i
        active = defaultdict(dict)
        for key, (q, k) in data.items():
            active[q["step"]][key] = heads[key]
        for step, subset in active.items():
            q = data[next(iter(subset))][0]
            result = finish(e, p, team, deals[j], q, subset)
            for key, r in result.items():
                assert r[1][0] == data[key][1]
            rows.append([i, team, result])
    return dict(keys=keys, eligible=len(cache), team_deals=len(changes), changes=rows)


def transfer(heads):
    rows = []
    for part in range(1, 64):
        saved = torch.load(D / f"test-{part}.pt", weights_only=True)
        for i, z, logits, base in saved:
            assert int(logits.argmax()) == base
            rows.append([i, base] + [rate(net, z) for net in heads.values()])
    assert len(rows) == 4212
    return dict(keys=list(heads), rows=rows)


if __name__ == "__main__":
    p = load()
    heads = models(p)
    start = time.time()
    with torch.no_grad():
        if sys.argv[1] == "transfer":
            out = transfer(heads)
            (D / "transfer.json.gz").write_bytes(
                gzip.compress(json.dumps(out).encode(), mtime=0)
            )
        else:
            for part in range(int(sys.argv[1]), 20025, 2):
                out = play(p, heads, part)
                (D / f"played-{part}.json.gz").write_bytes(
                    gzip.compress(json.dumps(out).encode(), mtime=0)
                )
                print(
                    part, len(out["changes"]), round(time.time() - start, 1), flush=True
                )
