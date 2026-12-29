"""Score frozen choices by returning to the real deal and the original history."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import time

import gd
import numpy as np
import torch

from draw import N, PARTS, SKETCH, SOURCE, ENGINE, seed_for
from eval.batched import _greedy_history_choices
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from pairs import Position, identity
from score import POLICIES, Visible
from train.history_aux import can_beat_targets
from train.history_events import apply_and_observe
from train.history_inference import BatchedHistoryCache
from train.rollout_targets import hidden_counts


@dataclass
class Line:
    root: Position
    key: tuple[int, int]
    state: gd.MatchState = field(init=False)
    stream: object = field(init=False)
    picks: list[int] = field(default_factory=list)
    legal: list = field(default_factory=list)
    lead: int = -1
    passed: bool | None = None

    def __post_init__(self):
        self.state = gd.MatchState.deserialize(self.root.state.serialize())
        self.stream = copy.deepcopy(self.root.stream)
        self.legal = self.root.legal

    def observe(self, event):
        self.stream.append(event)

    def play(self, engine: gd.Engine, index: int) -> None:
        assert self.state.phase == gd.Phase.Play and 0 <= index < len(self.legal)
        if len(self.picks) == 1:
            assert (self.state.to_move - self.root.seat) % 4 == 1
            self.passed = bool(self.legal[index].is_pass)
        if self.picks and self.state.top_is_open and self.lead == -1:
            self.lead = (self.state.to_move - self.root.seat) % 4
        self.picks.append(index)
        apply_and_observe(
            engine,
            self.state,
            self.legal[index],
            [self],
            forced=len(self.legal) == 1 and self.legal[index].is_pass,
        )

    def ready(self, engine: gd.Engine) -> bool:
        while self.state.phase == gd.Phase.Play:
            self.legal = engine.legal_actions(self.state)
            if len(self.legal) > 1:
                return True
            self.play(engine, 0)
        assert self.state.phase == gd.Phase.RoundEnd
        return False

    def result(self, engine: gd.Engine) -> dict:
        end = engine.end_round(self.state)
        assert self.passed is not None
        return dict(
            order=list(end.order),
            net=end.seat_return[self.root.seat],
            next_pass=self.passed,
            self_lead=self.lead == 0,
            picks=self.picks,
        )


@torch.inference_mode()
def finish(engine, policy, lines: list[Line]) -> None:
    cache = BatchedHistoryCache(policy.actor)
    with cache.frozen_weights():
        for step in range(500):
            lines = [line for line in lines if line.ready(engine)]
            if not lines:
                return
            keys = [line.key for line in lines]
            streams = [line.stream for line in lines]
            cache.prune(set(keys))
            # Only the acting player's observation and public stream enter the model.
            seats = np.array([line.state.to_move for line in lines])
            obs = np.stack([line.state.observation(line.state.to_move) for line in lines])
            cand = np.stack(
                [
                    engine.encode_action(m, line.state, line.state.to_move)
                    for line in lines
                    for m in line.legal
                ]
            )
            off = np.cumsum([0] + [len(line.legal) for line in lines])
            assert not policy.actor.config.round_summary_tokens
            sb, enc = cache.encode(keys, streams)
            x = policy.batch_inputs(
                streams,
                np.arange(len(lines)),
                seats,
                obs,
                cand,
                off,
                stream_batch=sb,
                round_index=np.zeros(len(lines), dtype=int),
            )
            actions = _greedy_history_choices(policy, x, enc, streams)
            for line, action in zip(lines, actions, strict=True):
                line.play(engine, int(action))
    raise RuntimeError("unfinished line")


def verify(engine: gd.Engine, root: Position, answer: dict) -> None:
    """Replay all decisions, including single-option plays and passes."""
    state = gd.MatchState.deserialize(root.state.serialize())
    lead, passed = None, None
    for j, k in enumerate(answer["picks"]):
        assert state.phase == gd.Phase.Play
        if j and state.top_is_open and lead is None:
            lead = state.to_move
        moves = engine.legal_actions(state)
        if j == 1:
            passed = moves[k].is_pass
        engine.apply(state, moves[k])
    assert state.phase == gd.Phase.RoundEnd
    end = engine.end_round(state)
    assert list(end.order) == answer["order"] and end.seat_return[root.seat] == answer["net"]
    assert (lead == root.seat) == answer["self_lead"] and passed == answer["next_pass"]


def run(part: int, policy, questions: bytes, answers: bytes) -> dict:
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    deals = generate_deals(N, seed_for(part))
    data = json.loads(gzip.decompress(answers))
    assert data["part"] == part and data["questions_sha256"] == hashlib.sha256(questions).hexdigest()
    assert data["source"] == SOURCE and data["engine"] == ENGINE
    assert data["versions"]["u16824"]["policy"] == POLICIES["u16824"]
    rows = json.loads(gzip.decompress(questions))
    entries = []
    lines = {}
    prefixes = {}
    for row, ans in zip(rows, data["rows"]["u16824"], strict=True):
        assert (row["i"], row["group"]) == (ans["i"], ans["group"])
        prefix = (row["i"], len(row["a"]))
        assert prefixes.setdefault(prefix, row["a"]) == row["a"]
        pos = Position(engine, deals[row["i"] % N], row["a"])
        assert Visible.from_position(pos).target == ans["target"]
        response = None
        first = {ans[k]["choice"] for k in ("a", "b", "reviews")}
        if ans["target"] is not None:
            first.add(ans["target"])
            # Offline labels only. The choice file above is closed and hashed.
            labels = can_beat_targets(
                pos.cand[[ans["target"]]],
                hidden_counts(pos.state, pos.seat)[None],
                np.array([pos.state.level]),
            )
            response = labels[0, [0, 2], 0].tolist()
            assert all(0 <= c <= 2 for c in response)
        keys = {}
        for action in sorted(first):
            # The same natural prefix may qualify for both low and swap.
            key = (row["i"], len(row["a"]), action)
            if key not in lines:
                line = Line(pos, (len(lines), 0))
                line.play(engine, action)
                lines[key] = line
            else:
                old = lines[key].root
                assert old.state.hash() == pos.state.hash()
                assert old.seat == pos.seat and np.array_equal(old.obs, pos.obs)
                assert np.array_equal(old.cand, pos.cand)
                assert [identity(m) for m in old.legal] == [identity(m) for m in pos.legal]
                for seat in range(4):
                    assert old.state.hand(seat) == pos.state.hand(seat)
                    assert old.state.played(seat) == pos.state.played(seat)
                assert np.array_equal(old.stream.tokens, pos.stream.tokens)
            keys[action] = key
        entries.append((row, keys, response))

    active = list(lines.values())
    for i in range(0, len(active), 64):
        finish(engine, policy, active[i : i + 64])
    results = {}
    for key, line in lines.items():
        output = line.result(engine)
        verify(engine, line.root, output)
        results[key] = output
    return dict(
        part=part,
        source=SOURCE,
        engine=ENGINE,
        policy=policy.policy_id,
        lines=len(lines),
        answers_sha256=hashlib.sha256(answers).hexdigest(),
        records=[
            dict(
                i=row["i"],
                group=row["group"],
                reply_class=reply,
                results={k: results[v] for k, v in keys.items()},
            )
            for row, keys, reply in entries
        ],
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("directory", type=Path, help="contains questions/ and answers/")
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy = load_policy(args.policy)
    assert policy.policy_id == SKETCH and not policy.sample
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    (args.directory / "scores").mkdir(exist_ok=True)
    for part in range(args.parts):
        filename = f"part-{part:02}.json.gz"
        dest = args.directory / "scores" / filename
        if dest.exists():
            continue
        start = time.monotonic()
        record = run(
            part,
            policy,
            (args.directory / "questions" / filename).read_bytes(),
            (args.directory / "answers" / filename).read_bytes(),
        )
        payload = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        with dest.open("xb") as out:
            out.write(gzip.compress(payload, mtime=0))
        print(part, record["lines"], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
