"""Intervene on one action per marked position. All subsequent choices use masked inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import gd
import numpy as np
import torch

from challenges import Prefix, engine
from decisions import IDS, build
from episodes import (
    ENGINE,
    N,
    PARTS,
    SKETCH,
    SOURCE,
    deals,
    deposit,
    engine_digest,
    load,
    source_identity,
)
from eval.batched import BatchActor, HistoryStreamStore
from eval.policies import load_policy
from public_marks import mask

WIDTH = 96


class Line(Prefix):
    def __init__(self, ref, deal, row, pick):
        super().__init__(ref, deal, row["prefix"])
        self.seat = row["seat"]
        assert self.seat == self.state.to_move
        self.picks = [pick]
        self.step(ref, ref.legal_actions(self.state), pick)

    def pending(self, ref):
        while self.state.phase == gd.Phase.Play:
            legal = ref.legal_actions(self.state)
            if len(legal) > 1:
                return legal
            self.picks.append(0)
            self.step(ref, legal, 0)
        assert self.state.phase == gd.Phase.RoundEnd
        return None

    def result(self, ref, j):
        end = ref.end_round(self.state)
        return dict(j=j, picks=self.picks, order=list(end.order), net=end.seat_return[self.seat])


@torch.inference_mode()
def play(ref, model, lines):
    streams = HistoryStreamStore(len(lines))
    for i, line in enumerate(lines):
        streams.streams[i] = line.stream
    actor = BatchActor(model, 0, streams, kv_cache=True)
    active = list(range(len(lines)))
    with actor.cache.frozen_weights():
        for _ in range(500):
            todo = [(i, legal) for i in active if (legal := lines[i].pending(ref)) is not None]
            if not todo:
                return
            active = [i for i, _ in todo]
            states = [lines[i].state for i in active]
            seats = np.asarray([s.to_move for s in states])
            obs = mask(np.stack([s.observation(s.to_move) for s in states]))
            moves = np.stack(
                [
                    ref.encode_action(a, state, state.to_move)
                    for (_, legal), state in zip(todo, states, strict=True)
                    for a in legal
                ]
            )
            offsets = np.cumsum([0] + [len(legal) for _, legal in todo])
            rounds = np.asarray([s.round_index for s in states])
            assert (rounds == 1).all()
            choices = actor.act_history(np.asarray(active), seats, obs, moves, offsets, rounds)
            for (i, legal), k in zip(todo, choices, strict=True):
                lines[i].picks.append(int(k))
                lines[i].step(ref, legal, int(k))
    raise RuntimeError("unfinished line")


def replay(ref, deal, row, record):
    pos = Prefix(ref, deal, row["prefix"])
    for k in record["picks"]:
        pos.step(ref, ref.legal_actions(pos.state), k)
    assert pos.state.phase == gd.Phase.RoundEnd
    end = ref.end_round(pos.state)
    assert list(end.order) == record["order"] and end.seat_return[row["seat"]] == record["net"]


def run(directory, part, model, smoke):
    q, qsha = load(directory, part, "positions")
    a, asha = load(directory, part, "answers")
    assert part == q["part"] == a["part"] and qsha == a["positions"]
    assert q["source"] == a["source"] == SOURCE and q["engine"] == a["engine"] == ENGINE
    assert {k: v["policy"] for k, v in a["players"].items()} == IDS and set(a["answers"]) == set(IDS)
    deck, ref = deals(part), engine()
    _, actions, visible = build(q["rows"], part)
    assert visible == a["views"]
    planned = []
    for j, row in enumerate(q["rows"]):
        indices = {row["sketch"], (row["sketch"] + 1) % row["options"]} if smoke else set()
        for name, records in a["answers"].items():
            assert len(records) == len(q["rows"])
            answer = records[j]
            assert all(0 <= k < row["options"] for k in answer["indices"])
            assert [actions[j][k] for k in answer["indices"]] == answer["moves"]
            if len(set(answer["indices"])) > 1:
                indices.update(answer["indices"])
        planned.extend((j, k) for k in sorted(indices))
    meta = dict(
        part=part,
        source=SOURCE,
        engine=ENGINE,
        policy=SKETCH,
        width=WIDTH,
        cache=True,
        positions=qsha,
        answers=asha,
        smoke=smoke,
    )
    if model:
        results = []
        for start in range(0, len(planned), WIDTH):
            block = planned[start : start + WIDTH]
            group = []
            for j, k in block:
                row = q["rows"][j]
                group.append(Line(ref, deck[row["i"] % N], row, k))
            play(ref, model, group)
            results.extend(line.result(ref, j) for (j, _), line in zip(block, group, strict=True))
    else:
        stored, _ = load(directory, part, "roll")
        assert stored["metadata"] == meta
        results = stored["results"]
    for (j, k), record in zip(planned, results, strict=True):
        assert record["j"] == j and record["picks"][0] == k
        row = q["rows"][j]
        replay(ref, deck[row["i"] % N], row, record)
    return dict(metadata=meta, results=results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--model")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    assert __debug__ and engine_digest() == ENGINE and 1 <= args.parts <= PARTS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = None
    if not args.replay:
        assert args.model and source_identity()["source_sha256"] == SOURCE
        model = load_policy(args.model)
        assert not model.sample and model.policy_id == SKETCH and not model.actor.training
        assert all(t.dtype == torch.float32 and t.device.type == "cpu" for t in model.actor.parameters())
        (args.directory / "roll").mkdir(exist_ok=True)
    for part in range(args.parts):
        path = args.directory / f"roll/part-{part:02}.json.gz"
        if not args.replay and path.exists():
            continue
        start = time.monotonic()
        data = run(args.directory, part, model, args.smoke)
        if model:
            deposit(path, data)
        print(part, len(data["results"]), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
