"""Enumerate the training deals from u16824 self-play only; never read a true return."""

import gzip
import json
import sys
import time

import numpy as np
import torch
from extract import D, Root, engine, load, tasks
from continue_all import root_scores
from worlds import enumerate_states

from eval.search import SearchConfig, SearchPolicy
from eval.search_rollout import rollout_values


@torch.no_grad()
def generate(index, stride):
    p = load()
    e = engine()
    start = time.time()
    for part in range(20001 + index, 20017, stride):
        out = D / f"labels-{part}.json.gz"
        if out.exists():
            continue
        rows = []
        for deal, q, d, base in tasks("train", part):
            root = Root(e, deal, q)
            assert d == root.visible
            state = root.redrawn
            p.start_match()
            p.stream = root.stream
            actions = e.legal_actions(state)
            l, w = root_scores(p, e, state, actions)
            assert np.argmax(l) == base
            keys, mult, worlds, _ = enumerate_states(e, state, q)
            logw = np.log(mult) + [
                sum(w[c][j] for j, h in enumerate(k) for c in h) for k in keys
            ]
            prob = np.exp(logw - logw.max())
            prob /= prob.sum()
            s = SearchPolicy(
                p,
                SearchConfig(
                    rollout_batch_size=96, rollout_kv_cache=True, max_rollout_steps=0
                ),
            )
            ret = rollout_values(
                s,
                e,
                [a for a in worlds for _ in actions],
                actions,
                list(range(len(actions))) * len(worlds),
                q["seat"],
                float("inf"),
                {},
            )
            assert all(v in (-3, -2, -1, 1, 2, 3) for v in ret)
            val = prob @ np.array(ret).reshape(len(keys), -1)
            rows.append(dict(i=q["i"], p=prob.tolist(), r=ret, v=val.tolist()))
            if len(rows) % 15 == 0:
                print(part, len(rows), round(time.time() - start, 1), flush=True)
        out.write_bytes(
            gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
        )
        print("done", part, len(rows), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    generate(int(sys.argv[1]), int(sys.argv[2]))
