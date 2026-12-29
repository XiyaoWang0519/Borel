"""Compare the previous house referee loop to both new backends on identical deals."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
from unittest.mock import patch

import gd
import numpy as np
import torch

from eval.danlm import pure_arena, rounds
from eval.danlm.pure import PureDanLM, DanLMPlayer
from eval.history_policy import load_history_policy


def digest(*fields):
    h = sha256()
    for x in fields:
        arr = np.ascontiguousarray(x)
        h.update(repr((arr.shape, arr.dtype)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def action(a):
    return str(a.as_tuple()), int(a.wilds), int(a.fh_pair_rank)


def trace(module, cases, policy, model, batch):
    # Match slot assignment follows the input list even if finishes interleave.
    next_slot = iter(range(len(cases)))
    start = DanLMPlayer.start_match
    decide = DanLMPlayer.decide_from_actions
    apply = module.apply_and_observe
    score = policy.actor.score_candidates
    events = [[] for _ in cases]
    opponents = [[] for _ in cases]
    tensors = Counter()
    calls = []
    canonical = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    canonical.auto_pass = False

    def assign(self, *args, **kwargs):
        self.slot_id = next(next_slot)
        return start(self, *args, **kwargs)

    def choose(self, state, moves):
        d = decide(self, state, moves)
        opponents[self.slot_id].append(
            (
                int(state.to_move),
                d.phase,
                digest(d.tokens, d.hand, d.legal, d.q, d.vector),
                int(d.choice),
                action(d.action),
                bool(d.declared),
                str(d.legal_cards),
            )
        )
        return d

    def check_event(engine, state, move, listeners):
        slot = listeners[0].slot_id
        seat = int(state.to_move)
        legal = canonical if cases[slot][1][seat] == "ours" else engine
        moves = legal.legal_actions(state)
        events[slot].append(
            (
                int(state.hash()),
                int(state.phase),
                seat,
                action(move),
                len(moves),
                digest(
                    *listeners[1].stream.arrays(),
                    state.observation(seat),
                    np.stack([legal.encode_action(m, state, seat) for m in moves]),
                ),
                sha256(repr([action(m) for m in moves]).encode()).hexdigest(),
            )
        )
        apply(engine, state, move, listeners)

    def check_inputs(inp, encoded=None, **kwargs):
        calls.append(len(inp.prefix))
        for i, prefix in enumerate(inp.prefix):
            begin, end = inp.offsets[i : i + 2].tolist()
            tensors[
                digest(inp.obs[i], inp.seat[i], inp.cand[begin:end], int(prefix), inp.round_index[i])
            ] += 1
        return score(inp, encoded, **kwargs)

    with ExitStack() as patches:
        patches.enter_context(patch.object(DanLMPlayer, "start_match", assign))
        patches.enter_context(patch.object(DanLMPlayer, "decide_from_actions", choose))
        patches.enter_context(patch.object(module, "apply_and_observe", check_event))
        patches.enter_context(patch.object(policy.actor, "score_candidates", check_inputs))
        if batch:
            outcomes = pure_arena._play_batch(cases, policy, model)
        else:
            danlm = DanLMPlayer(model)
            outcomes = [
                module.play_round(deal, seats, policy, danlm, random.Random(seed))
                for deal, seats, seed in cases
            ]
    assert all(events) and all(opponents) and calls and tensors
    details = dict(events=events, opponents=opponents, outcomes=outcomes)
    stats = dict(
        legs=len(cases),
        events=sum(map(len, events)),
        candidates=sum(e[4] for row in events for e in row),
        opponent_choices=sum(map(len, opponents)),
        calls=len(calls),
        scored=sum(calls),
        max_batch=max(calls),
        sha256=sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(),
    )
    return stats, details, tensors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("old_rounds", type=Path)
    p.add_argument("actor")
    p.add_argument("danlm")
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location("previous_rounds", args.old_rounds)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    policy = load_history_policy(args.actor)
    model = PureDanLM(args.danlm)
    seed = 3292490000
    cases = [
        (deal, seats, seed + i)
        for i, deal in enumerate(rounds.generate_deals(4, seed, 0.5))
        for _, seats in pure_arena.SEATINGS
    ]
    args.dest.mkdir(exist_ok=True, parents=True)
    summaries = {}
    for name, module in (("old", previous), ("scalar", rounds), ("batch", rounds)):
        stats, details, tensors = trace(module, cases, policy, model, name == "batch")
        record = dict(details=details, tensors=tensors, stats=stats)
        with (args.dest / f"{name}.json").open("x") as f:
            json.dump(record, f)
        print(name, json.dumps(stats), flush=True)
        if name == "old":
            expected, rows = details, tensors
        else:
            for key in expected:
                if details[key] != expected[key]:
                    raise ValueError(f"{name} differs on {key}")
            # Ambiguous batched rows may be scored a second time at scalar shape.
            assert not rows - tensors and set(rows) == set(tensors)
            stats["replays"] = sum((tensors - rows).values())
        summaries[name] = stats
    source = sha256(args.old_rounds.read_bytes()).hexdigest()
    with (args.dest / "summary.json").open("x") as f:
        json.dump(dict(previous_rounds=source, seed=seed, results=summaries), f, indent=2)


if __name__ == "__main__":
    main()
