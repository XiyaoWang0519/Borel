"""Inspect one divergent leg. No weight changes. Alternative moves are diagnostics only."""

import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from eval.danlm import pure, pure_arena as arena

if hasattr(arena, "play_turns"):
    from eval.danlm import rounds as game
else:
    from eval.v1t import arena as game
from infra.history_artifacts import engine_digest, source_identity


def key(a):
    return [
        a.type,
        int(a.key),
        int(a.bomb_size),
        int(a.wilds),
        int(a.fh_pair_rank),
        list(map(int, a.cards)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=1059)
    parser.add_argument("--leg", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--flip", type=int, help="Use the nearest other choice on one decision, counted from zero"
    )
    a = parser.parse_args()
    seed = 2026111001
    deal = arena.generate_deals(a.index + 1, seed, 0.5)[-1]
    arena._init_worker(str(a.player), None, 1)
    policy = arena._WORKER["policy"]
    danlm = arena._WORKER["danlm"]
    trace = []
    pending = {}
    seats = arena.SEATINGS[a.leg][1]
    assert not policy.sample and not policy.actor.training

    def record(side, scores, c):
        scores = np.asarray(scores, dtype=float).ravel()
        order = np.argsort(-scores, kind="stable")
        assert np.isfinite(scores).all() and scores[c] == scores[order[0]] and len(scores) > 1
        alternate = int(next(j for j in order if j != c))
        pending.update(
            side=side,
            n=len(scores),
            choice=int(c),
            other=alternate,
            score=float(scores[c]),
            gap=float(scores[c] - scores[alternate]),
        )
        return alternate if a.flip == len(trace) else c

    orig_logits = policy.actor.candidate_logits
    orig_select = policy.select
    orig_ties = pure.break_ties
    orig_apply = game.apply_and_observe
    raw = []

    def logits(*args, **kwargs):
        z = orig_logits(*args, **kwargs)
        raw.append(z.detach().cpu().numpy())
        return z

    def select(engine, state, actions, rng):
        raw.clear()
        c = orig_select(engine, state, actions, rng)
        if not raw:
            return c
        assert len(raw) == 1
        chosen = record("ours", raw[0], int(c))
        pending["other_play"] = key(actions[pending["other"]])
        return chosen

    def ties(scores, plays, level):
        c = orig_ties(scores, plays, level)
        return record("danlm", scores, c)

    def apply(engine, state, action, listeners):
        trace.append(
            dict(
                i=len(trace),
                seat=int(state.to_move),
                phase=int(state.phase),
                play=key(action),
                **pending,
            )
        )
        pending.clear()
        orig_apply(engine, state, action, listeners)

    with (
        patch.object(policy.actor, "candidate_logits", logits),
        patch.object(policy, "select", select),
        patch.object(pure, "break_ties", ties),
        patch.object(game, "apply_and_observe", apply),
    ):
        final = game.play_leg(deal, seats, policy, danlm, random.Random(seed + a.index))
    if a.flip is not None:
        assert "gap" in trace[a.flip]
    out = dict(
        deal=a.index,
        leg=a.leg,
        seed=seed,
        flip=a.flip,
        torch=str(torch.__version__),
        capability=torch.backends.cpu.get_cpu_capability(),
        numpy=np.__version__,
        engine=engine_digest(),
        policy=policy.policy_id,
        checkpoint=policy.checkpoint_id,
        source=source_identity()["source_sha256"],
        decisions=trace,
        result=final,
    )
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(final)
    for r in sorted((r for r in trace if "gap" in r), key=lambda r: r["gap"])[:4]:
        print(r)


if __name__ == "__main__":
    main()
