"""Evaluate a policy on all physically possible short deals. Never score on private labels."""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from eval import search_rollout
from eval.policies import load_policy
from eval.search import SearchConfig, SearchPolicy
from infra.history_artifacts import engine_digest, source_identity
from pairs import identity
from select_endings import ENGINE, N, PARTS, engine, generate_deals, records, seed_for
from worlds import (
    POLICY,
    ACTOR,
    CODE,
    Root,
    check_lines,
    digest,
    enumerate_states,
    hand_key,
    read,
    replay,
)


def root_scores(base, ref, state, actions):
    x = base.decision_inputs(ref, state, actions)
    actor = base.actor
    ranks = actor.rank_out()
    rep = actor.decision_states(None, x, rank_out=ranks)
    logits = actor.candidate_logits(
        rep, x.cand, x.offsets, rows=x.rows, obs=x.obs, rank_tokens=actor.rank_tokens(ranks)
    )
    weights = actor.belief_logits(rep)[0]
    assert weights.shape == (54, 3) and torch.isfinite(weights).all() and torch.isfinite(logits).all()
    assert int(logits.argmax()) == base.select(ref, state, actions, random.Random(0))
    return logits.tolist(), weights.tolist()


class Trace:
    """Tap the real calls and repeat close decisions in isolation."""

    def __init__(self, policy):
        self.old_apply = search_rollout.apply_and_observe
        self.batch = policy.batch_inputs
        self.act = policy.act
        self.score = policy.actor.score_candidates
        self.branch = {}
        self.streams = []
        self.checked = self.changed = self.evaluated = 0
        self.lowest = None
        self.scores = None

    def play(self, ref, state, move, listeners):
        legal = ref.legal_actions(state)
        key = identity(move)
        (index,) = (i for i, a in enumerate(legal) if identity(a) == key)
        self.branch.setdefault(id(state), []).append(index)
        self.old_apply(ref, state, move, listeners)

    def prepare(self, streams, *args, **kwargs):
        self.streams = streams
        return self.batch(streams, *args, **kwargs)

    def logits(self, *args, **kwargs):
        out = self.score(*args, **kwargs)
        self.scores = out[0].detach().numpy()
        return out

    def decide(self, x, generator=None, encoded=None):
        self.scores = None
        chosen = self.act(x, generator, encoded).copy()
        scores = self.scores
        assert np.isfinite(scores).all() and len(chosen) == len(self.streams)
        off = x.offsets.numpy()
        for j, k in enumerate(chosen):
            self.evaluated += 1
            start, end = off[j : j + 2]
            z = scores[start:end]
            assert int(z.argmax()) == k
            gap = float(np.diff(np.sort(z)[-2:])[0])
            self.lowest = min(self.lowest, gap) if self.lowest is not None else gap
            if gap < 1e-3:
                inp = self.batch(
                    [self.streams[j]],
                    np.array([0]),
                    x.seat[j : j + 1].numpy(),
                    x.obs[j : j + 1].numpy(),
                    x.cand[start:end].numpy(),
                    np.array([0, end - start]),
                    round_index=np.array([0]),
                )
                single = int(self.act(inp)[0])
                self.checked += 1
                self.changed += int(k != single)
                chosen[j] = single
        return chosen


@torch.no_grad()
def solve(model, ref, state, stream, row):
    base = copy.copy(model)
    base.start_match()
    base.stream = copy.deepcopy(stream)
    seat = row["seat"]
    actions = ref.legal_actions(state)
    visible = digest(stream, ref, state)
    logits, weights = root_scores(base, ref, state, actions)
    keys, mults, worlds, trials = enumerate_states(ref, state, row)
    faces = sorted({c for hand in keys[0] for c in hand})
    picked = [weights[c] for c in faces]
    samples = [world for world in worlds for _ in actions]
    moves = list(range(len(actions))) * len(worlds)
    search = SearchPolicy(
        base, SearchConfig(rollout_batch_size=96, rollout_kv_cache=True, max_rollout_steps=0)
    )
    trace = Trace(base)
    with (
        patch.object(search_rollout, "apply_and_observe", trace.play),
        patch.object(base, "batch_inputs", trace.prepare),
        patch.object(base, "act", trace.decide),
        patch.object(base.actor, "score_candidates", trace.logits),
    ):
        returns = search_rollout.rollout_values(
            search, ref, samples, actions, moves, seat, float("inf"), {}
        )
    assert len(returns) == len(samples) == len(trace.branch) and all(v is not None for v in returns)
    assert digest(base.stream, ref, state) == visible
    record = dict(
        i=row["i"],
        visible=visible,
        logits=logits,
        faces=faces,
        weights=picked,
        keys=keys,
        copies=mults,
        draws=trials,
        lines=list(trace.branch.values()),
        returns=list(map(int, returns)),
        evaluated=trace.evaluated,
        checked=trace.checked,
        changed=trace.changed,
        minimum_gap=trace.lowest,
    )
    return record, worlds


def evaluate(model, archive, part, directory, limit):
    raw = read(directory, f"roots-{part:02d}.json.gz")
    assert json.loads(json.dumps(records(archive, part))) == raw
    questions = raw["rows"][:limit]
    raw["rows"] = questions
    table = []
    performance = []
    ref = engine()
    deals = generate_deals(N, seed_for(part))
    for row in questions:
        start = time.monotonic()
        cpu = time.process_time()
        root = Root(ref, deals[row["i"] % N], row)
        answer, worlds = solve(model, ref, root.redrawn, root.stream, row)
        assert answer["visible"] == root.visible
        # The original, unobserved hands enter for grading, only after all continuations.
        seat = row["seat"]
        truth = hand_key(root.truth, seat)
        answer["truth"] = answer["keys"].index(truth)
        answer["changed_root"] = truth != hand_key(root.redrawn, seat)
        check_lines(ref, worlds, row, answer)
        table.append(answer)
        performance.append([time.process_time() - cpu, time.monotonic() - start])
        if len(table) % 8 == 0:
            gc.collect()
            print("progress", part, len(table), round(sum(p[1] for p in performance), 2), flush=True)
    return dict(
        questions=raw,
        table=table,
        code=CODE,
        engine=ENGINE,
        policy=POLICY,
        actor=ACTOR,
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        performance=performance,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--roots", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--stop", type=int, default=PARTS)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--test", type=int)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    assert __debug__ and engine_digest() == ENGINE and args.stride > 0
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not args.replay:
        assert source_identity()["source_sha256"] == CODE
        assert hashlib.sha256(args.model.read_bytes()).hexdigest() == ACTOR
        policy = load_policy(str(args.model))
        assert policy.policy_id == POLICY and not policy.sample and not policy.actor.training
        assert policy.device.type == "cpu" and next(policy.actor.parameters()).dtype == torch.float32
        args.out.mkdir(parents=True, exist_ok=True)
    if args.test:
        assert 0 < args.test <= N
        parts = [0]
    else:
        assert 1 <= args.start < args.stop <= PARTS
        parts = range(args.start, args.stop, args.stride)
    with zipfile.ZipFile(args.games) as archive:
        for part in parts:
            path = args.out / f"played-{part:02d}.json.gz"
            if args.replay:
                expected = json.loads(json.dumps(records(archive, part)))
                if args.test:
                    expected["rows"] = expected["rows"][: args.test]
                assert expected == read(args.out, path.name)["questions"]
                print(json.dumps(replay(args.out, part)), flush=True)
                continue
            if path.exists():
                saved = read(args.out, path.name)
                assert (
                    saved["policy"] == POLICY
                    and saved["code"] == CODE
                    and saved["questions"]["part"] == part
                )
                continue
            started = time.monotonic()
            data = evaluate(policy, archive, part, args.roots, args.test)
            with path.open("xb") as f:
                f.write(
                    gzip.compress(
                        json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
                    )
                )
            print(
                "done",
                part,
                len(data["table"]),
                sum(len(r["lines"]) for r in data["table"]),
                round(time.monotonic() - started, 2),
                flush=True,
            )
            gc.collect()


if __name__ == "__main__":
    main()
