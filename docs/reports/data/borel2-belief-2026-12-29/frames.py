"""Rebuild one decision per first round and separate the mover's view from the labels."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import zipfile

import gd
import numpy as np

from draw import ENGINE, N, SKETCH, SOURCE, seed_for
from eval.duplicate import deal_set_sha256, generate_deals
from train.history_events import apply_and_observe
from train.public_history import PublicStream
from train.rollout_targets import hidden_counts


@dataclass
class View:
    stream: PublicStream
    seat: int
    obs: np.ndarray
    cand: np.ndarray

    @classmethod
    def make(cls, stream, engine, state):
        seat = state.to_move
        moves = engine.legal_actions(state)
        return cls(
            stream,
            seat,
            np.array(state.observation(seat)),
            np.stack([engine.encode_action(move, state, seat) for move in moves]),
        )

    def sizes(self):
        group = self.obs[648:732].reshape(3, 28)
        assert np.all(group.sum(1) == 1)
        return group.argmax(1).astype(np.uint8)

    def unseen(self):
        return self.obs[108:216].reshape(2, 54).sum(0).astype(np.uint8)

    def identity(self):
        digest = hashlib.sha256()
        for a in (self.stream.tokens, self.stream.rounds, self.stream.phases, self.obs, self.cand):
            digest.update(np.ascontiguousarray(a).tobytes())
        digest.update(bytes([self.seat]))
        return digest.digest()


class Reader:
    def __init__(self):
        self.stream = PublicStream(0)

    def observe(self, event) -> None:
        self.stream.append(event)


def source(path: Path, part: int):
    name = f"draw/part-{part:02}.json.gz"
    if path.is_dir():
        blob = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            blob = archive.read(name)
    draw = json.loads(gzip.decompress(blob))
    deals = generate_deals(N, seed_for(part))
    assert draw["part"] == part and draw["seed"] == seed_for(part)
    assert draw["hash"] == deal_set_sha256(deals)
    assert draw["policy"] == SKETCH and draw["source"] == SOURCE and draw["engine"] == ENGINE
    assert [r["i"] for r in draw["rows"]] == list(range(N * part, N * (part + 1)))
    return draw, deals, hashlib.sha256(blob).hexdigest()


def find(engine, deal, row):
    """Stop before reading how the selected move or any later decision was played."""
    state, reader = gd.MatchState(), Reader()
    engine.set_deal(state, deal)
    picks = iter(row["picks"])
    start = (12, 36, 60)[row["i"] % 3]
    while state.phase == gd.Phase.Play:
        moves = engine.legal_actions(state)
        if reader.stream.prefix >= start and len(moves) > 1:
            view = View.make(reader.stream, engine, state)
            if np.count_nonzero(view.sizes()) < 2:
                return None, "one_left"
            assert not view.obs[1687:].any() and state.round_index == 0
            return view, state
        forced = len(moves) == 1 and moves[0].is_pass
        choice = 0 if forced else next(picks)
        assert 0 <= choice < len(moves)
        apply_and_observe(engine, state, moves[choice], [reader], forced=forced)
    assert state.phase == gd.Phase.RoundEnd
    return None, "finished" if reader.stream.prefix <= start else "no_choice"


def prepare(path: Path, part: int, *, limit: int = N):
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    draw, deals, sha = source(path, part)
    rows, labels, views, excluded = [], [], [], []
    for deal, record in zip(deals[:limit], draw["rows"][:limit], strict=True):
        view, state = find(engine, deal, record)
        if view is None:
            excluded.append((record["i"], state))
            continue
        rows.append([record["i"], view.stream.prefix, view.seat, state.level, len(view.cand)])
        labels.append(state)
        views.append(view)
    assert len(views) + len(excluded) == limit
    alternate = None
    for i, (v, state) in enumerate(zip(views, labels, strict=True)):
        other = state.determinize_uniform(v.seat, 3294000000 + rows[i][0])
        if not np.array_equal(hidden_counts(other, v.seat), hidden_counts(state, v.seat)):
            test = View.make(v.stream, engine, other)
            assert test.identity() == v.identity()
            alternate = i, test
            break
    assert alternate is not None
    info = dict(
        part=part,
        seed=draw["seed"],
        deals=draw["hash"],
        sha256=sha,
        excluded=excluded,
        changed=rows[alternate[0]][0],
    )
    public = dict(
        rows=np.array(rows, np.int32),
        sizes=np.stack([v.sizes() for v in views]),
        unseen=np.stack([v.unseen() for v in views]),
        inputs=np.stack([np.frombuffer(v.identity(), np.uint8) for v in views]),
    )
    return views, alternate, public, info, labels


def score_labels(views, labels, public):
    value = np.stack([hidden_counts(state, v.seat).T for v, state in zip(views, labels, strict=True)])
    assert np.array_equal(value.sum(1), public["sizes"])
    assert np.array_equal(value.sum(2), public["unseen"])
    return value
