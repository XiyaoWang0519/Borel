"""Force the selected plays only after reading the sealed choice record, then replay every line."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
from pathlib import Path
import time

import gd
import numpy as np
import torch

from decide import IDS
from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.batched import _greedy_history_choices
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from positions import Position, deposit, engine, load, signature
from train.history_events import apply_and_observe
from train.history_inference import BatchedHistoryCache

WIDTH = 96


class Line:
    def __init__(self, ref, pos, slot, k, team):
        self.state = gd.MatchState.deserialize(pos.state.serialize())
        self.stream = copy.deepcopy(pos.stream)
        self.key = (slot, 0)
        self.observer = pos.seat
        self.team = team
        self.picks = []
        self.lead = -1
        self.legal = pos.legal
        self.play(ref, k)

    def observe(self, event):
        self.stream.append(event)

    def play(self, ref, index):
        assert self.state.phase == gd.Phase.Play and 0 <= index < len(self.legal)
        if self.picks and self.lead == -1 and self.state.top_is_open:
            self.lead = (self.state.to_move - self.observer) % 4
        self.picks.append(index)
        apply_and_observe(
            ref,
            self.state,
            self.legal[index],
            [self],
            forced=len(self.legal) == 1 and self.legal[index].is_pass,
        )

    def pending(self, ref):
        while self.state.phase == gd.Phase.Play:
            self.legal = ref.legal_actions(self.state)
            if len(self.legal) > 1:
                return int(self.team and (self.state.to_move - self.observer) % 2 == 0)
            self.play(ref, 0)
        assert self.state.phase == gd.Phase.RoundEnd
        return -1

    def result(self, ref):
        end = ref.end_round(self.state)
        return dict(
            order=list(end.order), net=end.seat_return[self.observer], lead=self.lead, picks=self.picks
        )


@torch.inference_mode()
def rollout(ref, policies, active):
    cache = [BatchedHistoryCache(p.actor) for p in policies]
    with ExitStack() as scope:
        for c in cache:
            scope.enter_context(c.frozen_weights())
        for _ in range(500):
            groups = [[] for _ in policies]
            for line in active:
                who = line.pending(ref)
                if who >= 0:
                    groups[who].append(line)
            active = [line for g in groups for line in g]
            if not active:
                return
            keys = {line.key for line in active}
            for lines, p, c in zip(groups, policies, cache, strict=True):
                c.prune(keys)
                if not lines:
                    continue
                streams = [l.stream for l in lines]
                seats = np.array([l.state.to_move for l in lines])
                obs = np.stack([l.state.observation(l.state.to_move) for l in lines])
                cand = np.stack(
                    [ref.encode_action(m, l.state, l.state.to_move) for l in lines for m in l.legal]
                )
                offsets = np.cumsum([0] + [len(l.legal) for l in lines])
                rounds = [0] * len(lines)
                sb, enc = c.encode(
                    [l.key for l in lines],
                    streams,
                    decision_rounds=rounds if p.actor.config.round_summary_tokens else None,
                )
                x = p.batch_inputs(
                    streams,
                    np.arange(len(lines)),
                    seats,
                    obs,
                    cand,
                    offsets,
                    stream_batch=sb,
                    round_index=np.asarray(rounds),
                )
                choices = (
                    _greedy_history_choices(p, x, enc, streams)
                    if p.actor.config.private_hidden
                    else p.act(x, encoded=enc)
                )
                for line, k in zip(lines, choices, strict=True):
                    line.play(ref, int(k))
    raise RuntimeError("unfinished continuation")


def replay(ref, pos, record):
    state = gd.MatchState.deserialize(pos.state.serialize())
    lead = -1
    for j, k in enumerate(record["picks"]):
        assert state.phase == gd.Phase.Play
        legal = ref.legal_actions(state)
        assert 0 <= k < len(legal)
        if j and lead == -1 and state.top_is_open:
            lead = (state.to_move - pos.seat) % 4
        ref.apply(state, legal[k])
    assert state.phase == gd.Phase.RoundEnd and lead == record["lead"]
    result = ref.end_round(state)
    assert list(result.order) == record["order"] and result.seat_return[pos.seat] == record["net"]


def run(directory, part, team, policies):
    q, qsha = load(directory, "questions", part)
    answers, asha = load(directory, "answers", part)
    assert q["part"] == answers["part"] == part and qsha == answers["questions"]
    assert q["engine"] == answers["engine"] == ENGINE and q["source"] == answers["source"] == SOURCE
    assert {k: v["policy"] for k, v in answers["policies"].items()} == IDS
    assert all(len(rows) == len(q["rows"]) for rows in answers["answers"].values())
    settings = dict(
        part=part,
        questions=qsha,
        answers=asha,
        engine=ENGINE,
        source=SOURCE,
        players=[SKETCH, IDS["u16824"]] if team else [SKETCH],
        width=WIDTH,
    )
    if not policies:
        old, _ = load(directory, "alt" if team else "lines", part)
        assert old["metadata"] == settings
    ref, deals = engine(), generate_deals(N, seed_for(part))
    output, roots, work = [], {}, {}
    for j, row in enumerate(q["rows"]):
        indices = set()
        for name in ("theorem", "u16824") if team else IDS:
            decision = answers["answers"][name][j]
            assert (decision["i"], decision["t"]) == (row["i"], row["t"])
            indices.add(decision["index"])
        if len(indices) <= 1:
            continue
        pos = Position(ref, deals[row["i"] % N], row)
        roots[j] = pos
        for name in IDS:
            a = answers["answers"][name][j]
            assert 0 <= a["index"] < len(pos.legal) and signature(pos.legal[a["index"]]) == a["move"]
        for k in sorted(indices):
            if policies:
                work[j, k] = Line(ref, pos, len(work), k, team)
            else:
                work[j, k] = None
    if policies:
        lines = list(work.values())
        for k in range(0, len(lines), WIDTH):
            rollout(ref, policies, lines[k : k + WIDTH])
    else:
        assert len(old["results"]) == len(work)
    for idx, ((j, k), line) in enumerate(work.items()):
        if line is not None:
            result = dict(j=j, **line.result(ref))
        else:
            result = old["results"][idx]
        assert result["j"] == j and result["picks"][0] == k
        replay(ref, roots[j], result)
        output.append(result)
    return dict(metadata=settings, results=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--sketch", type=Path)
    p.add_argument("--current", type=Path)
    p.add_argument(
        "--team", action="store_true", help="u16824 on the starting side after the first play"
    )
    p.add_argument("--replay", action="store_true")
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    assert 1 <= args.parts <= PARTS and engine_digest() == ENGINE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = "alt" if args.team else "lines"
    policies = []
    if not args.replay:
        assert source_identity()["source_sha256"] == SOURCE
        assert args.sketch and (not args.team or args.current)
        policies.append(load_policy(str(args.sketch)))
        assert policies[0].policy_id == SKETCH
        if args.team:
            policies.append(load_policy(str(args.current)))
            assert policies[1].policy_id == IDS["u16824"]
        for actor in policies:
            assert not actor.sample and not actor.actor.training
            assert all(
                p.dtype == torch.float32 and p.device.type == "cpu" for p in actor.actor.parameters()
            )
        (args.directory / folder).mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        path = args.directory / f"{folder}/part-{part:02}.json.gz"
        if path.exists() and not args.replay:
            continue
        start = time.monotonic()
        record = run(args.directory, part, args.team, policies)
        if not args.replay:
            deposit(path, record)
        print(part, folder, len(record["results"]), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
