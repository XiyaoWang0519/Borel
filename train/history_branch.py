"""Branch learning from training decisions (Borel 2 component 4).

Plan: docs/reports/borel2-components-brief-2026-12-16.md, section 7, after the
first version in docs/reports/borel2-exploration-2026-12-14.md. Off unless
``branch_points > 0`` (and the ``branch`` head exists).

1. **Points.** During collection ``BranchSampler`` looks at the learner's Play
   rows with two or more candidates, using only the learner's own sampling
   probabilities (``HistoryActor.act(table_out=...)``). A row is *hesitant*
   when its two best candidates lie within ``HESITANT_MARGIN`` and *confident*
   when its best has at least ``CONFIDENT_TOP``; others are not drawn. Each
   class keeps a uniform reservoir sample of its rows over the update
   (``branch_points`` in all, ``branch_confident_share`` of them confident).
   A kept row copies its match state (``VecEnv.row_state``) at once; its public
   stream is the store's, cut at the row's prefix when the branches start. The
   sampler has its own generator, seeded by (seed, rank, update): it draws
   nothing from the rollout's generators and changes no stored row.
2. **Candidates.** After collection, before the update, each point's
   probabilities are computed again by ``train.rerun.SeatRerunner`` (the
   reference forward of component 1, same weights). The candidates are the
   highest-scored one, the executed one, then the next most probable, up to
   ``branch_candidates``; with probability ``RARE_PROBABILITY`` the last place
   goes to a uniformly drawn candidate outside that list instead.
3. **Branches.** ``SeatRerunner.expand`` forces each candidate once, then all
   four seats play greedily with the models of the point's seats (the learner
   with its collection weights, snapshot seats with their own) to the end of
   the round. The label of each candidate is the mover's team net levels minus
   those of the highest-scored candidate (``greedy_diff_vs_top``).
4. **Learning.** The labels follow the buffer row
   (``SequenceRolloutBuffer.branch_labels``, carried with rounds still in
   progress). The ``branch`` head reads the scorer input of each labelled
   candidate; ``value(c) - value(top)`` is fitted to the label by mean squared
   error, weighted ``branch_coef`` (warmed up over ``branch_warmup_updates``).
   Branch results never enter the original rows' rewards, advantages, returns
   or PPO samples.

Information boundary: point and candidate selection read only the learner's
own probabilities. The branches replay the true hidden hands (they are the
environment, as in component 1); the labels reach the actor only through the
loss, never through its inputs.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import gd
import numpy as np
import torch
from torch import Tensor

HESITANT_MARGIN = 0.2       # top-two probability gap at or below which a row is hesitant
CONFIDENT_TOP = 0.9         # top probability at or above which a row is confident
RARE_PROBABILITY = 0.25     # chance that a point's last candidate is a low-probability one
SEED_TAG = 0x4252414E       # the sampler generator's tag ("BRAN")
KINDS = ("hesitant", "confident")
PLAY = int(gd.Phase.Play)


@dataclass
class BranchPoint:
    """One learner decision kept for branching."""
    row: int                    # buffer row of the decision
    env: int
    match: int
    prefix: int                 # public tokens the decision read
    seat: int
    chosen: int                 # executed candidate (engine order)
    state: Any                  # gd.MatchState before the decision
    seats: np.ndarray           # policy identity of each seat
    kind: str
    top_prob: float


@dataclass
class _Reservoir:
    capacity: int
    items: list[BranchPoint] = field(default_factory=list)
    seen: int = 0


def quotas(points: int, confident_share: float) -> dict[str, int]:
    """Points per kind (round half up)."""
    confident = min(int(points), int(np.floor(points * confident_share + 0.5)))
    return {"hesitant": int(points) - confident, "confident": confident}


def classify(top_log_probs: np.ndarray) -> np.ndarray:
    """Kind index per row from its two best log-probabilities: 0 hesitant,
    1 confident, -1 neither."""
    top = np.exp(top_log_probs[:, 0].astype(np.float64))
    second = np.exp(top_log_probs[:, 1].astype(np.float64))
    kind = np.full(len(top), -1, np.int64)
    kind[top - second <= HESITANT_MARGIN] = 0
    kind[top >= CONFIDENT_TOP] = 1
    return kind


class BranchSampler:
    """Reservoir samples of hesitant and confident learner Play rows per update."""

    def __init__(self, points: int, confident_share: float, seed: Sequence[int]) -> None:
        self.quota = quotas(points, confident_share)
        self.seed = [int(x) for x in seed]
        self.start(0)

    def start(self, update: int, rank: int = 0) -> None:
        """A fresh sample for ``update`` with its own generator (seed, rank, update)."""
        self.rng = np.random.default_rng([*self.seed, int(rank), int(update), SEED_TAG])
        self.reservoirs = {kind: _Reservoir(self.quota[kind]) for kind in KINDS}
        self.eligible = 0

    def observe(self, collector: Any, rows: Any, first_row: int) -> None:
        """One vector step: offer its eligible learner rows (``rows`` are the
        collector's step rows, ``first_row`` the buffer index of its first stored row)."""
        if rows.top_log_probs is None:
            return
        acting = rows.acting
        eligible = np.flatnonzero(acting & (rows.phase == PLAY) & (rows.counts >= 2))
        if not eligible.size:
            return
        self.eligible += int(eligible.size)
        stored = np.cumsum(acting) - 1          # buffer offset of each acting row
        kinds = classify(rows.top_log_probs[eligible])
        for i, kind in zip(eligible.tolist(), kinds.tolist()):
            if kind < 0:
                continue
            reservoir = self.reservoirs[KINDS[kind]]
            reservoir.seen += 1
            if reservoir.capacity == 0:
                continue
            if len(reservoir.items) < reservoir.capacity:
                slot = len(reservoir.items)
                reservoir.items.append(None)    # type: ignore[arg-type]
            else:
                slot = int(self.rng.integers(reservoir.seen))
                if slot >= reservoir.capacity:
                    continue
            env, match = int(rows.env_id[i]), int(rows.match_id[i])
            reservoir.items[slot] = BranchPoint(
                row=first_row + int(stored[i]), env=env, match=match,
                prefix=int(rows.prefix[i]), seat=int(rows.seat[i]), chosen=int(rows.choices[i]),
                state=collector.env.row_state(i),
                seats=np.array(collector.assignment(env, match), np.int64),
                kind=KINDS[kind], top_prob=float(np.exp(rows.top_log_probs[i, 0])))

    def points(self) -> list[BranchPoint]:
        """The kept points in buffer-row order."""
        kept = [p for kind in KINDS for p in self.reservoirs[kind].items]
        return sorted(kept, key=lambda p: p.row)


def pick_candidates(probs: np.ndarray, top: int, chosen: int, limit: int,
                    rng: np.random.Generator) -> list[int]:
    """Highest-scored, executed, then most probable; sometimes one rare last."""
    picked = list(dict.fromkeys([int(top), int(chosen)]))[:limit]
    rare = len(picked) < limit and rng.random() < RARE_PROBABILITY
    room = limit - len(picked) - int(rare)
    for c in np.argsort(-np.asarray(probs), kind="stable").tolist():
        if room <= 0:
            break
        if c not in picked:
            picked.append(int(c))
            room -= 1
    if rare:
        rest = [c for c in range(len(probs)) if c not in picked]
        if rest:
            picked.append(int(rest[int(rng.integers(len(rest)))]))
    return picked


def stream_prefix_record(stream: Any, prefix: int) -> dict[str, Any]:
    """``train.rerun.stream_record`` of the first ``prefix`` events (owned copies)."""
    tokens, rounds, phases = stream.arrays()
    if prefix > len(tokens):
        raise ValueError("a branch point cites more history than its match has")
    return {"tokens": np.array(tokens[:prefix]), "rounds": np.array(rounds[:prefix]),
            "phases": np.array(phases[:prefix]), "match_id": int(stream.match_id)}


def run_branches(points: Sequence[BranchPoint], actors: Mapping[int, Any], store: Any,
                 action_config: Any, *, candidates: int, rng: np.random.Generator,
                 seat_modes: Mapping[int, str] | None = None
                 ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], list, list[dict], dict]:
    """Play the points' branches; returns ``(labels by buffer row, RerunPoints,
    expand results, statistics)``. ``actors`` maps each policy identity at the
    points to its ``HistoryActor`` (used as is)."""
    from train.rerun import RerunBranch, RerunPoint, SeatRerunner, seat_specs, stream_from_record

    stats = {"points": len(points), "branches": 0, "steps": 0, "labels": 0}
    if not points:
        return {}, [], [], stats
    modes = seat_modes or {}
    # Offloaded snapshots inherit the learner's CUDA router flag. The branch
    # runs the module directly on CPU, outside the merged GPU forward. Share
    # weights but keep the backend override local to this rerun.
    branch_actors = {}
    for identity, actor in actors.items():
        if actor.candidate_router_triton and actor.bos.device.type == "cpu":
            actor = copy(actor)
            actor.candidate_router_triton = False
        branch_actors[str(identity)] = actor
    runner = SeatRerunner(branch_actors, action_config, prepare=False)
    records, branches = [], []
    for p in points:
        stream = stream_prefix_record(store.stream(p.env, p.match), p.prefix)
        specs = seat_specs([str(int(x)) for x in p.seats],
                           [modes.get(int(x), "greedy") for x in p.seats])
        records.append((stream, specs))
        branches.append(RerunBranch(gd.MatchState.deserialize(p.state.serialize()),
                                    stream_from_record(stream), specs))
    tables = runner.tables(branches)
    rerun_points, wanted = [], []
    for p, (stream, specs), table in zip(points, records, tables):
        actions = runner.engine.legal_actions(p.state)
        if not 0 <= p.chosen < len(actions) or len(actions) != len(table.probs):
            raise RuntimeError("a branch point's candidates differ from the collected row")
        rerun_points.append(RerunPoint(
            state=p.state.serialize(), stream=stream,
            seats=[{"model": s.model, "mode": s.mode} for s in specs], seat=p.seat,
            candidates=[a.as_tuple() for a in actions], probs=table.probs, top=table.top,
            chosen=p.chosen, round_index=int(p.state.round_index), decision_index=p.row,
            match=p.env))
        wanted.append(pick_candidates(table.probs, table.top, p.chosen, candidates, rng))
    results = runner.expand(rerun_points, candidates=wanted)
    labels = {}
    for p, result in zip(points, results):
        cands = np.asarray(result["greedy_candidates"], np.int64)
        diffs = np.asarray(result["greedy_diff_vs_top"], np.float32)
        labels[p.row] = (cands, diffs)
        stats["branches"] += len(cands)
        stats["steps"] += int(result["greedy_steps"])
        stats["labels"] += len(cands) - 1
    return labels, rerun_points, results, stats


def branch_batch(rows: np.ndarray, cand_count: np.ndarray,
                 labels: Mapping[int, tuple[np.ndarray, np.ndarray]]
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The labelled candidates of a minibatch: ``(value_rows, candidate,
    reference, target)``. ``value_rows`` are flat candidate indices into the
    minibatch's candidates (``cand_count`` per row, in ``rows`` order);
    ``candidate``/``reference`` index ``value_rows`` per pair; ``target`` is the
    pair's net-level difference."""
    offsets = np.concatenate(([0], np.cumsum(cand_count))).astype(np.int64)
    value_rows: list[np.ndarray] = []
    cand_pos: list[int] = []
    ref_pos: list[int] = []
    targets: list[float] = []
    base = 0
    for local, row in enumerate(np.asarray(rows).tolist()):
        label = labels.get(int(row))
        if label is None:
            continue
        cands, diffs = label
        if (cands < 0).any() or (cands >= cand_count[local]).any():
            raise ValueError("a branch label names a candidate outside its row")
        value_rows.append(offsets[local] + cands)
        for j in range(1, len(cands)):
            cand_pos.append(base + j)
            ref_pos.append(base)
            targets.append(float(diffs[j]))
        base += len(cands)
    flat = np.concatenate(value_rows) if value_rows else np.zeros(0, np.int64)
    return (flat, np.asarray(cand_pos, np.int64), np.asarray(ref_pos, np.int64),
            np.asarray(targets, np.float32))


def branch_loss(values: Tensor, candidate: Tensor, reference: Tensor, target: Tensor,
                rows: int, *, pairs_per_row: float | None = None) -> dict[str, Tensor]:
    """Mean squared error of ``values[candidate] - values[reference]`` against
    ``target``. ``branch_zero_loss`` is the error of predicting no difference.
    No pair: a zero loss that keeps the head in the graph."""
    if not len(target):
        zero = values.sum() * 0.0
        return {"branch_loss": zero, "branch_zero_loss": zero.detach(),
                "branch_pairs_per_row": zero.detach()}
    predicted = values[candidate] - values[reference]
    target = target.to(predicted.dtype)
    # The outer PPO reduction weights chunks by row count. Use the whole
    # optimizer step's pair density so each pair has the same final weight.
    divisor = len(target) if pairs_per_row is None else rows * pairs_per_row
    return {"branch_loss": (predicted - target).square().sum() / divisor,
            "branch_zero_loss": target.square().sum().detach() / divisor,
            "branch_pairs_per_row": predicted.new_tensor(len(target) / max(rows, 1))}
