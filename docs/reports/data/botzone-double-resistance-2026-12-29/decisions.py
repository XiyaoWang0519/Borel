"""Score M (platform) and K (provable marks) on the same player-visible inputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import gd
import numpy as np
import torch

from challenges import Prefix, engine, signature
from episodes import ENGINE, N, PARTS, SOURCE, deals, deposit, engine_digest, load, source_identity
from eval.policies import load_policy
from public_marks import HOLD, deduce, mask
from train.public_history import PublicStream

IDS = dict(
    theorem="1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
    u16824="4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
)
BATCH, GAP = 32, 0.001


@dataclass
class View:
    observed: np.ndarray
    candidates: np.ndarray
    history: PublicStream
    seat: int


def observations(ref, pos, question):
    state = pos.state
    seat = state.to_move
    legal = ref.legal_actions(state)
    assert state.round_index == 1 and state.phase == gd.Phase.Play and seat == question["seat"]
    assert list(state.hand(seat)) == question["hand"] and len(legal) == question["options"]
    assert pos.stream.prefix == question["t"] and (pos.stream.rounds == 1).all()
    obs = mask(state.observation(seat))
    marks = deduce(obs)
    assert marks.astype(int).tolist() == question["marks"] and marks.any()
    marked = obs.copy()
    marked[HOLD] = marks
    candidates = np.stack([ref.encode_action(a, state, seat) for a in legal])
    assert obs.dtype == candidates.dtype == np.float32
    return [View(x, candidates, pos.stream, seat) for x in (obs, marked)], [signature(a) for a in legal]


def build(rows, part):
    deck, ref = deals(part), engine()
    digest = hashlib.sha256()
    inputs, outputs = [], []
    for q in rows:
        pos = Prefix(ref, deck[q["i"] % N], q["prefix"])
        views, actions = observations(ref, pos, q)
        inputs.extend(views)
        outputs.append(actions)
        for v in views:
            key = np.asarray([v.seat, v.history.prefix, len(actions)], dtype="<i8")
            for arr in (key, *v.history.arrays(), v.observed, v.candidates):
                digest.update(arr.tobytes())
    return inputs, outputs, digest.hexdigest()


def batch(policy, views):
    return policy.batch_inputs(
        [v.history for v in views],
        np.arange(len(views)),
        np.array([v.seat for v in views]),
        np.stack([v.observed for v in views]),
        np.concatenate([v.candidates for v in views]),
        np.cumsum([0] + [len(v.candidates) for v in views]),
        round_index=np.ones(len(views), dtype=np.int64),
    )


@torch.inference_mode()
def choose(policy, views, moves):
    predictions = []
    for start in range(0, len(views), BATCH):
        block = views[start : start + BATCH]
        inputs = batch(policy, block)
        logits, _ = policy.actor.score_candidates(inputs)
        assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
        rows = np.split(logits.numpy(), inputs.offsets[1:-1])
        for j in range(0, len(rows), 2):
            k = (start + j) // 2
            tentative, gaps = [], []
            for scores in rows[j : j + 2]:
                second, best = np.partition(scores, -2)[-2:]
                tentative.append(int(scores.argmax()))
                gaps.append(float(best - second))
            check = k % 37 == 0 or min(gaps) < GAP or tentative[0] != tentative[1]
            indices = (
                [int(policy.act(batch(policy, [v]))[0]) for v in block[j : j + 2]]
                if check
                else tentative
            )
            predictions.append(
                dict(
                    indices=indices,
                    moves=[moves[k][i] for i in indices],
                    batch=tentative,
                    gaps=gaps,
                    check=check,
                )
            )
    return predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("theorem", type=Path)
    p.add_argument("u16824", type=Path)
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    assert __debug__ and 1 <= args.parts <= PARTS and engine_digest() == ENGINE
    assert source_identity()["source_sha256"] == SOURCE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actors, meta = {}, {}
    for tag, policy in IDS.items():
        path = getattr(args, tag)
        actor = load_policy(str(path))
        assert actor.policy_id == policy and not actor.sample and not actor.actor.training
        assert all(x.dtype == torch.float32 and x.device.type == "cpu" for x in actor.actor.parameters())
        actors[tag] = actor
        with path.open("rb") as f:
            meta[tag] = dict(
                file=hashlib.file_digest(f, "sha256").hexdigest(),
                policy=policy,
                greedy_logits=actor.actor.config.greedy_from_logits,
            )
    (args.directory / "answers").mkdir(exist_ok=True)
    for part in range(args.parts):
        output = args.directory / f"answers/part-{part:02}.json.gz"
        if output.exists():
            continue
        start = time.monotonic()
        q, digest = load(args.directory, part, "positions")
        assert q["part"] == part and q["source"] == SOURCE and q["engine"] == ENGINE
        views, actions, visible = build(q["rows"], part)
        results = {tag: choose(model, views, actions) for tag, model in actors.items()}
        assert all(len(r) == len(q["rows"]) for r in results.values())
        deposit(
            output,
            dict(
                part=part,
                positions=digest,
                source=SOURCE,
                engine=ENGINE,
                torch=str(torch.__version__),
                numpy=np.__version__,
                threads=torch.get_num_threads(),
                players=meta,
                batch=BATCH,
                gap=GAP,
                views=visible,
                answers=results,
            ),
        )
        corrections = {
            tag: sum(r["batch"] != r["indices"] for r in rows) for tag, rows in results.items()
        }
        print(part, len(actions), corrections, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
