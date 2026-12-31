"""Cache the final candidate embeddings. Public inputs only, no rollout at inference."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

D = Path(__file__).resolve().parent
DATA = Path("docs/reports/data")
A = DATA / "borel2-passes-2026-12-29"
B = DATA / "borel2-endgame-2026-12-29"
C = DATA / "borel2-short-search-2026-12-29"
sys.path[:0] = list(map(str, (A, B, C)))
from select_endings import ENGINE, N, engine, generate_deals, seed_for
from worlds import ACTOR, POLICY, Root, read

from eval.policies import load_policy
from infra.history_artifacts import engine_digest

MODEL = Path(".work/borel2-u16824-20261229/u16824.actor.pt")
GAMES = D


def load():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert (
        engine_digest() == ENGINE
        and hashlib.sha256(MODEL.read_bytes()).hexdigest() == ACTOR
    )
    p = load_policy(str(MODEL))
    assert p.policy_id == POLICY and not p.sample and not p.actor.training
    p.start_match()
    return p


def tasks(mode, part):
    assert mode in ("train", "test")
    deals = generate_deals(N, seed_for(part))
    if mode == "train":
        for row in read(C / "four.zip", f"part-{part}.json.gz")["rows"]:
            q = row["q"]
            yield deals[q["i"] % N], q, row["visible"], row["record"]["baseline"]
    else:
        raw = read(B / "played.zip", f"played-{part:02d}.json.gz")
        for q, row in zip(raw["questions"]["rows"], raw["table"], strict=True):
            yield deals[q["i"] % N], q, row["visible"], int(np.argmax(row["logits"]))


@torch.no_grad()
def embed(p, ref, rows):
    streams, obs, cand, seats = [], [], [], []
    for deal, q, digest, _ in rows:
        root = Root(ref, deal, q)
        assert digest is None or root.visible == digest
        s = root.redrawn
        streams.append(root.stream)
        seats.append(s.to_move)
        obs.append(s.observation(s.to_move))
        cand.append(ref.encode_actions(ref.legal_actions(s), s, s.to_move))
    x = p.batch_inputs(
        streams,
        np.arange(len(rows)),
        np.array(seats),
        np.asarray(obs, np.float32),
        np.concatenate(cand),
        np.cumsum([0] + list(map(len, cand))),
        round_index=np.zeros(len(rows), np.int64),
    )
    cache = []
    head = p.actor.candidate_router.score_head
    h = head.register_forward_pre_hook(lambda m, args: cache.append(args[0]))
    try:
        logits, _ = p.actor.score_candidates(x)
    finally:
        h.remove()
    (z,) = cache
    assert torch.isfinite(logits).all() and torch.isfinite(z).all()
    torch.testing.assert_close(head(z).flatten(), logits)
    return z, logits, x.offsets.tolist()


@torch.no_grad()
def extract(mode, lo, hi):
    p = load()
    ref = engine()
    start = time.time()
    print(
        mode, lo, hi, torch.__version__, p.actor.candidate_router.score_head, flush=True
    )
    for part in range(lo, hi):
        rows = list(tasks(mode, part))
        pack = []
        for j in range(0, len(rows), 24):
            block = rows[j : j + 24]
            z, l, off = embed(p, ref, block)
            for ix, (deal, q, d, original) in enumerate(block):
                a, b = off[ix : ix + 2]
                u, v = z[a:b], l[a:b]
                if (
                    int(v.argmax()) != original
                    or float(-torch.diff(v.topk(2).values)[0]) < 0.001
                ):
                    u, v, _ = embed(p, ref, [block[ix]])
                if d is not None:
                    assert int(v.argmax()) == original
                pack.append((q["i"], u.clone(), v.clone(), original))
        torch.save(pack, D / f"{mode}-{part}.pt")
        print(mode, part, len(pack), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    extract(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
