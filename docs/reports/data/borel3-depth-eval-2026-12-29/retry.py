"""Pilot a single-seat tie resolution using only the mover's previous queries."""

import gzip
import json
import torch
from unittest.mock import patch
from pathlib import Path
from collections import Counter, defaultdict
import argparse
from probe import ev, recipe, run, Borel3Actor
from train.borel3.play import decision_inputs


@torch.no_grad()
def scalar_pick(actor, engine, table, actions, d, starts):
    x = decision_inputs(engine, [table], [actions], actor.history.bos.device)
    cache = ev.PublicCache()
    for end in starts:
        actor.history(
            x.streams, x.match_index, torch.full_like(x.prefix, end), x.seat, x.round_index, [cache]
        )
    choice, _ = actor.act(x, depth=d, caches=[cache])
    return choice.item()


def revisit(root, rep, force=False):
    cfg, depths, n, batch = recipe(rep, False)
    torch.manual_seed(241200 + rep)
    actor = Borel3Actor(cfg).eval()
    with gzip.open(root / "results" / f"rep-{rep:02d}.json.gz") as src:
        old = json.load(src)
    if rep == 99:
        n = batch = 1
    seen = defaultdict(list)
    counts = Counter()
    fast = ev.greedy_play

    def update(engine, model, tables, actions, depth, cache):
        picks = fast(engine, model, tables, actions, depth, cache)
        for j, (t, legal, d) in enumerate(zip(tables, actions, depth, strict=True)):
            prior = seen[t.stream, t.state.to_move]
            counts["queries"] += 1
            if picks[j] is None or force and counts["queries"] % 13 == 2:
                counts["ties"] += int(picks[j] is None)
                counts["singles"] += 1
                counts["prior"] += len(prior)
                k = scalar_pick(model, engine, t, legal, d, prior)
                counts["changed"] += int(picks[j] is not None and picks[j] != k)
                picks[j] = k
            prior.append(t.stream.prefix)
        return picks

    with patch.object(ev, "greedy_play", update):
        result = run(actor, 3294300000 + rep * 1000, depths, n, batch)
    assert not result["retries"]
    assert old["reference"]["report"]["model"] == result["report"]["model"]
    path = root / ("stress" if force else "trials") / f"rep-{rep:02d}.json.gz"
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path, "xt") as out:
        json.dump(dict(counts=counts, result=result), out, allow_nan=False)
    print(
        rep,
        counts,
        "prior cpu",
        round(old["batched"]["cpu"], 3),
        "now",
        round(result["cpu"], 3),
        "same",
        result["moves"] == old["reference"]["moves"],
        json.loads(json.dumps(result["report"]["records"])) == old["reference"]["report"]["records"],
        flush=True,
    )
    assert not counts["changed"]
    assert result["moves"] == old["reference"]["moves"]
    assert json.loads(json.dumps(result["report"]["records"])) == old["reference"]["report"]["records"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("reps", nargs="+", type=int)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for rep in args.reps:
        revisit(args.root, rep, args.force)
