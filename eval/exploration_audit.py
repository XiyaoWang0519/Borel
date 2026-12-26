"""Exploration audit of a checkpoint: probabilities, the cost of sampling, symmetry, critic.

Borel 2 component 2 (plan: docs/reports/borel2-components-brief-2026-12-16.md,
section 5). Built on ``eval.rerun`` (component 1). Each subcommand runs on
its own and writes JSON with the checkpoints' identities, the seed, the
command's arguments and the source identity.

* ``distribution``: play matches and describe the movers' probabilities,
  grouped by lead or follow, number of candidates, own cards left and whether
  another seat still playing holds ``--near-finish`` cards or fewer. Per group:
  the top probability, the mass outside the top three, and for sampling seats
  the rank of the drawn candidate (0 = the most probable). The same numbers
  are also given with suit variants merged: candidates of one type and key
  whose cards differ only in suit form one play (the round's wild heart card
  counts as its own rank, since spending it is not a suit change).
* ``cost``: from start points of sampling seats (``eval.rerun record``), play
  the drawn candidate and the highest-scored one, then every seat greedy to
  the round end (``SeatRerunner.expand``), and compare the mover's team
  returns. Three classes, reported separately: hesitant (top probability
  below ``--hesitant``), confident (at least ``--confident``) and a uniform
  sample of all sampling points.
* ``symmetry``: rotate the table by one to three seats and permute spades,
  clubs and diamonds (hearts stay: they carry the wild card). The deal and
  every action of a sampled round are transformed together and replayed; at
  each model decision the transformed probabilities, mapped back to the
  original candidates, are compared with the original ones (total variation,
  largest difference, whether the most probable candidate changes),
  separately for rotations, suit maps and both. The transform checks itself
  first: every transformed position is legal, the candidate lists correspond
  one to one at every step, and the inverse transform replays the original
  round to the same final state and public record.
* ``critic``: the critic's value from the mover's view against the mover's
  team's round return (the critic's training target, gamma 1), by own cards
  left: mean bias, mean squared error and calibration slope (the return
  regressed on the value; 1 is calibrated).

Intervals resample whole deals (one round of one match): decisions of one
deal are never treated as independent. ``cluster_interval`` does this for
decision-weighted means; per-deal values use
``eval.duplicate.bootstrap_interval``.

Examples::

    python -m eval.exploration_audit distribution --seat A.pt:sample --seat A.pt:greedy \\
        --seat A.pt:sample --seat A.pt:greedy --matches 16 --output dist.json
    python -m eval.rerun record ... --output points.npz
    python -m eval.exploration_audit cost --points points.npz --output cost.json
    python -m eval.exploration_audit symmetry --checkpoint A.pt --deals 16 --output sym.json
    python -m eval.exploration_audit critic --checkpoint A.pt --matches 16 --output critic.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Generator, Sequence

import gd
import numpy as np

from eval.duplicate import bootstrap_blocks, make_deal
from eval.history_events import apply_and_observe
from eval.q_offline import predict_v_round
from eval.rerun import SeatRerunner, _parse_seats, _runner_for, load_points
from train.public_history import PublicStream
from train.rerun import (MAX_STEPS, PLAY, ROUND_END, RerunBranch, _Listener, _Table,
                         inverse_cdf, seat_specs, stream_record)
from train.rollout_targets import hidden_counts, team_return

CANDIDATE_BUCKETS = ((2, 2), (3, 5), (6, 10), (11, 30), (31, 10_000))
CARD_BUCKETS = ((1, 5), (6, 10), (11, 18), (19, 27))
NON_HEART_SUITS = (0, 2, 3)      # spades, clubs, diamonds (cpp/include/gd/cards.h)
IDENTITY_SUITS = (0, 1, 2, 3)
IDENTITY_TOLERANCE = 1e-6        # identity replay against the original, probabilities


# ---- statistics ---------------------------------------------------------------------

def cluster_interval(values: Sequence[float], clusters: Sequence[Any], *, samples: int = 1000,
                     seed: int = 0, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean over all values, and its interval from resampling whole clusters (deals)."""
    values = np.asarray(values, np.float64)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    _, index = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)
    sums = np.bincount(index, weights=values)
    counts = np.bincount(index).astype(np.float64)
    point = float(sums.sum() / counts.sum())
    k = len(sums)
    if k < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for block in bootstrap_blocks(samples, k):
        picks = rng.integers(0, k, size=(len(means[block]), k))
        means[block] = sums[picks].sum(1) / counts[picks].sum(1)
    tail = (1 - confidence) / 2
    return point, float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def summary(values: Sequence[float], clusters: Sequence[Any], seed: int = 0) -> dict:
    point, low, high = cluster_interval(values, clusters, seed=seed)
    return {"n": int(len(values)), "deals": int(len(set(map(str, clusters)))),
            "mean": point, "ci95": [low, high]}


def calibration(values: Sequence[float], targets: Sequence[float]) -> dict:
    """Bias (value minus target), mean squared error and slope of target on value."""
    values = np.asarray(values, np.float64)
    targets = np.asarray(targets, np.float64)
    var = float(values.var(ddof=1)) if len(values) > 1 else 0.0
    slope = float(np.cov(values, targets)[0, 1] / var) if var > 0 else float("nan")
    return {"n": int(len(values)), "bias": float((values - targets).mean()),
            "mse": float(((values - targets) ** 2).mean()), "slope": slope}


def bucket(value: int, buckets: Sequence[tuple[int, int]]) -> str:
    for low, high in buckets:
        if low <= value <= high:
            return f"{low}-{high}" if high < 10_000 else f"{low}+"
    return "other"


# ---- probabilities ------------------------------------------------------------------

def variant_keys(candidates: Sequence[tuple], level: int) -> list[tuple]:
    """One key per candidate (``Action.as_tuple``); suit variants share a key.

    The key is the type, the reading key and the sorted ranks of the cards,
    with the round's wild heart card (``level * 4 + 1``) as its own rank (-1).
    """
    wild = level * 4 + 1
    out = []
    for kind, key, cards in candidates:
        ranks = tuple(sorted(-1 if c == wild else (c // 4 if c < 52 else c - 39) for c in cards))
        out.append((kind, str(key), ranks))
    return out


def probability_stats(probs: np.ndarray, chosen: int | None) -> dict:
    """Top probability, mass outside the top three and the rank of ``chosen``."""
    probs = np.asarray(probs, np.float64)
    order = np.argsort(-probs, kind="stable")
    out = {"top": float(probs[order[0]]), "outside_top3": float(probs[order[3:]].sum())}
    if chosen is not None:
        out["rank"] = int(np.flatnonzero(order == chosen)[0])
    return out


def merged_stats(probs: np.ndarray, keys: Sequence[tuple], chosen: int | None) -> dict:
    """``probability_stats`` after adding up the probabilities of suit variants."""
    groups: dict[tuple, int] = {}
    index = np.asarray([groups.setdefault(k, len(groups)) for k in keys])
    merged = np.bincount(index, weights=np.asarray(probs, np.float64), minlength=len(groups))
    return {**probability_stats(merged, None if chosen is None else int(index[chosen])),
            "plays": len(groups)}


@dataclass
class DecisionRow:
    deal: str
    lead: bool
    candidates: int
    cards_left: int
    near_finish: bool
    sampled: bool
    raw: dict
    merged: dict


def decision_row(state: gd.MatchState, candidates: Sequence[tuple], probs: np.ndarray,
                 choice: int, sampled: bool, deal: str, near: int) -> DecisionRow:
    """The grouping fields and statistics of one model decision."""
    mover = int(state.to_move)
    finished = {int(s) for s in state.order if s >= 0}
    others = [len(state.hand(s)) for s in range(4) if s != mover and s not in finished]
    keys = variant_keys(candidates, int(state.level))
    chosen = choice if sampled else None
    return DecisionRow(deal, bool(state.top_is_open), len(candidates), len(state.hand(mover)),
                       bool(others) and min(others) <= near, sampled,
                       probability_stats(probs, chosen), merged_stats(probs, keys, chosen))


GROUPINGS: dict[str, Callable[[DecisionRow], str]] = {
    "all": lambda r: "all",
    "lead": lambda r: "lead" if r.lead else "follow",
    "candidates": lambda r: bucket(r.candidates, CANDIDATE_BUCKETS),
    "cards_left": lambda r: bucket(r.cards_left, CARD_BUCKETS),
    "near_finish": lambda r: "someone_near_finish" if r.near_finish else "no",
}


def group_report(rows: Sequence[DecisionRow], seed: int = 0) -> dict:
    """Per grouping and group: means of the statistics with deal-resampled intervals."""
    out: dict[str, dict] = {}
    for name, key in GROUPINGS.items():
        parts: dict[str, list[DecisionRow]] = {}
        for r in rows:
            parts.setdefault(key(r), []).append(r)
        out[name] = {}
        for label, members in sorted(parts.items()):
            deals = [r.deal for r in members]
            entry = {}
            for view in ("raw", "merged"):
                stats = [getattr(r, view) for r in members]
                part = {"top": summary([s["top"] for s in stats], deals, seed),
                        "outside_top3": summary([s["outside_top3"] for s in stats], deals, seed)}
                if view == "merged":
                    part["plays"] = summary([s["plays"] for s in stats], deals, seed)
                drawn = [(s["rank"], r.deal) for s, r in zip(stats, members) if r.sampled]
                if drawn:
                    ranks = np.asarray([d[0] for d in drawn])
                    where = [d[1] for d in drawn]
                    part["sampled_rank"] = {
                        **{f"rank_{k}": summary((ranks == k).astype(float), where, seed)
                           for k in (0, 1, 2)},
                        "rank_3_or_more": summary((ranks >= 3).astype(float), where, seed)}
                entry[view] = part
            out[name][label] = entry
    return out


def play_observed(runner: SeatRerunner, seats, matches: int, seed: int, max_rounds: int,
                  observe: Callable[[RerunBranch, _Table, int, str], None]) -> list[RerunBranch]:
    """Play ``matches`` matches; ``observe(branch, table, choice, deal)`` sees each model
    decision before it is applied (``deal`` names the match and its round)."""
    def hook(branch: RerunBranch, table: _Table, choice: int) -> None:
        observe(branch, table, choice, f"{branch.match_seed}:{len(branch.rounds)}")

    runner.decision_hook = hook
    try:
        branches = [runner.new_match(seed + m, seats, rng=np.random.default_rng([seed, m]),
                                     max_rounds=max_rounds) for m in range(matches)]
        runner.run(branches)
    finally:
        runner.decision_hook = None
    return branches


def distribution(args: argparse.Namespace) -> dict:
    paths, seats = _parse_seats(args.seat)
    runner = SeatRerunner.from_checkpoints(paths, args.device, args.threads)
    rows: list[DecisionRow] = []

    def observe(branch, table, choice, deal):
        state = branch.state
        candidates = [a.as_tuple() for a in runner.engine.legal_actions(state)]
        sampled = not branch.seats[int(state.to_move)].greedy
        rows.append(decision_row(state, candidates, table.probs, choice, sampled, deal,
                                 args.near_finish))

    branches = play_observed(runner, seats, args.matches, args.seed, args.max_rounds, observe)
    return {"meta": meta(args, runner), "decisions": len(rows),
            "deals": int(sum(len(b.rounds) for b in branches)),
            "groups": group_report(rows, args.seed)}


# ---- cost of sampling ----------------------------------------------------------------

def classify_points(points: Sequence, hesitant: float, confident: float, per_class: int,
                    seed: int) -> dict[str, list]:
    """Start points of sampling seats in three classes; ``random`` draws from all of them,
    so one point can sit in ``random`` and one of the other two."""
    rng = random.Random(seed)
    sampling = [p for p in points if p.seats[p.seat]["mode"] == "sample"]
    classes = {"hesitant": [p for p in sampling if float(np.max(p.probs)) < hesitant],
               "confident": [p for p in sampling if float(np.max(p.probs)) >= confident],
               "random": list(sampling)}
    out = {}
    for name, members in classes.items():
        members = list(members)
        rng.shuffle(members)
        out[name] = members[:per_class] if per_class else members
    return out


def point_deal(point) -> str:
    return f"{point.match_seed}:{point.round_index}"


def cost_rows(runner: SeatRerunner, points: Sequence) -> list[dict]:
    """The drawn candidate against the highest-scored one, both continued greedily."""
    rows = runner.expand(points, candidates=[[p.chosen] for p in points])
    out = []
    for p, row in zip(points, rows):
        diff = row["greedy_diff_vs_top"][row["greedy_candidates"].index(p.chosen)]
        out.append({"point": p.key, "deal": point_deal(p), "top_prob": float(np.max(p.probs)),
                    "drawn_is_top": bool(p.chosen == p.top), "drawn_minus_top": float(diff),
                    "steps": int(row["greedy_steps"])})
    return out


def cost_report(rows_by_class: dict[str, list[dict]], seed: int = 0) -> dict:
    """Per class: the mean of drawn-minus-top over points (deal-resampled interval), the
    mean of per-deal means (``bootstrap_interval``), and the same over points whose draw
    was not the top candidate."""
    from eval.duplicate import bootstrap_interval

    out = {}
    for name, rows in rows_by_class.items():
        if not rows:
            out[name] = {"n": 0}
            continue
        deals = [r["deal"] for r in rows]
        per_deal: dict[str, list[float]] = {}
        for r in rows:
            per_deal.setdefault(r["deal"], []).append(r["drawn_minus_top"])
        deal_means = [float(np.mean(v)) for v in per_deal.values()]
        moved = [r for r in rows if not r["drawn_is_top"]]
        entry = {"n": len(rows), "deals": len(per_deal),
                 "drawn_minus_top": summary([r["drawn_minus_top"] for r in rows], deals, seed),
                 "drawn_not_top": summary([0.0 if r["drawn_is_top"] else 1.0 for r in rows],
                                          deals, seed),
                 "drawn_minus_top_when_not_top": summary(
                     [r["drawn_minus_top"] for r in moved], [r["deal"] for r in moved], seed),
                 "per_deal_mean": float(np.mean(deal_means)),
                 "steps": int(sum(r["steps"] for r in rows))}
        if len(deal_means) >= 2:
            entry["per_deal_mean_ci95"] = [float(x) for x in
                                           bootstrap_interval(deal_means, seed=seed)]
        out[name] = entry
    return out


def cost(args: argparse.Namespace) -> dict:
    points, point_meta = load_points(args.points)
    runner = _runner_for(points, args)
    classes = classify_points(points, args.hesitant, args.confident, args.per_class, args.seed)
    started = time.perf_counter()
    rows = {name: cost_rows(runner, members) if members else []
            for name, members in classes.items()}
    return {"meta": meta(args, runner), "points_meta": point_meta,
            "seconds": round(time.perf_counter() - started, 2),
            "classes": cost_report(rows, args.seed), "rows": rows}


# ---- symmetry ------------------------------------------------------------------------

@dataclass(frozen=True)
class Transform:
    """Seat ``s`` becomes ``s + shift``; suit ``u`` becomes ``suits[u]`` (hearts stay)."""
    shift: int
    suits: tuple[int, int, int, int] = IDENTITY_SUITS

    def __post_init__(self) -> None:
        if sorted(self.suits) != [0, 1, 2, 3] or self.suits[1] != 1 or not 0 <= self.shift < 4:
            raise ValueError("shift in 0..3; suits permute 0..3 and keep hearts (1)")

    @property
    def kind(self) -> str:
        if self.suits == IDENTITY_SUITS:
            return "identity" if self.shift == 0 else "rotation"
        return "suits" if self.shift == 0 else "both"

    def seat(self, s: int) -> int:
        return (s + self.shift) % 4

    def card(self, c: int) -> int:
        return c if c >= 52 else (c // 4) * 4 + self.suits[c % 4]

    def key(self, key: tuple) -> tuple:
        """An ``identity_key`` with its cards transformed."""
        return (*key[:5], tuple(sorted(self.card(c) for c in key[5])))

    def inverse(self) -> "Transform":
        inv = [0] * 4
        for s, t in enumerate(self.suits):
            inv[t] = s
        return Transform((-self.shift) % 4, tuple(inv))

    def deal(self, deal: gd.DealSpec) -> gd.DealSpec:
        out = gd.DealSpec()
        hands: list[list[int]] = [[], [], [], []]
        for s, hand in enumerate(deal.hands):
            hands[self.seat(s)] = sorted(self.card(c) for c in hand)
        out.hands = hands
        out.level = deal.level
        swap = self.shift % 2 == 1          # seats 0/2 become 1/3: the teams trade places
        out.team_levels = list(deal.team_levels)[::-1] if swap else list(deal.team_levels)
        out.fails = list(deal.fails)[::-1] if swap else list(deal.fails)
        out.owner = 1 - deal.owner if (swap and deal.owner >= 0) else deal.owner
        if deal.leader >= 0:
            out.leader = self.seat(deal.leader)
        prev = list(deal.prev_order)
        if sorted(prev) == [0, 1, 2, 3]:
            out.prev_order = [self.seat(p) for p in prev]
        return out

    def label(self) -> str:
        return f"shift{self.shift}-suits{''.join(map(str, self.suits))}"


def identity_key(action: gd.Action) -> tuple:
    """Everything that identifies an action, cards sorted."""
    return (action.type, int(action.key), int(action.bomb_size), int(action.wilds),
            int(action.fh_pair_rank), tuple(sorted(action.cards)))


def all_transforms() -> list[Transform]:
    """The 23 non-identity transforms: 3 rotations, 5 suit maps, 15 of both."""
    out = []
    for shift in range(4):
        for image in itertools.permutations(NON_HEART_SUITS):
            suits = list(IDENTITY_SUITS)
            for s, t in zip(NON_HEART_SUITS, image):
                suits[s] = t
            t = Transform(shift, tuple(suits))
            if t.kind != "identity":
                out.append(t)
    return out


def pick_transforms(rng: random.Random, per_kind: int) -> list[Transform]:
    """``per_kind`` transforms of each kind (all of a kind if it has fewer; 0: all 23)."""
    every = all_transforms()
    if per_kind <= 0:
        return every
    out = []
    for kind in ("rotation", "suits", "both"):
        members = [t for t in every if t.kind == kind]
        out.extend(rng.sample(members, min(per_kind, len(members))))
    return out


@dataclass
class Step:
    """One applied action of a round: who, in which phase, and the legal list then."""
    seat: int
    phase: int
    key: tuple
    legal: list[tuple]
    decision: bool = False      # a model decision (play, more than one candidate)


@dataclass
class Replay:
    steps: list[Step] = field(default_factory=list)
    probs: dict[int, np.ndarray] = field(default_factory=dict)   # step index -> probs
    problems: list[str] = field(default_factory=list)
    state: gd.MatchState | None = None
    stream: PublicStream | None = None


Driven = Generator[RerunBranch, _Table, Replay]


def _apply(engine: gd.Engine, b: RerunBranch, phase: int, actions: list, index: int) -> None:
    # A lone pass in play is a forced pass and is logged as one (eval.history_events).
    forced = phase == PLAY and len(actions) == 1 and actions[0].is_pass
    apply_and_observe(engine, b.state, actions[index], [_Listener(b.stream)], forced=forced)


def record_round(engine: gd.Engine, deal: gd.DealSpec, model: str, rng) -> Driven:
    """Play a round, the model sampling every seat (other phases: ``Engine.greedy``).
    Yields a branch when it needs the model's table; returns every step."""
    b = RerunBranch(gd.MatchState(), PublicStream(), seat_specs([model] * 4, ["sample"] * 4),
                    rng=rng)
    engine.set_deal(b.state, deal)
    out = Replay()
    for _ in range(MAX_STEPS):
        phase = int(b.state.phase)
        if phase == ROUND_END:
            break
        actions = engine.legal_actions(b.state)
        step = Step(int(b.state.to_move), phase, (), [identity_key(a) for a in actions])
        if phase == PLAY and len(actions) > 1:
            table = yield b
            choice = inverse_cdf(table.probs, b.uniform())
            step.decision = True
            out.probs[len(out.steps)] = table.probs
        elif phase == PLAY or len(actions) == 1:
            choice = 0
        else:
            choice = engine.greedy(b.state)
        step.key = step.legal[choice]
        out.steps.append(step)
        _apply(engine, b, phase, actions, choice)
    else:
        out.problems.append("the round did not end")
    out.state, out.stream = b.state, b.stream
    return out


def replay_round(engine: gd.Engine, deal: gd.DealSpec, steps: Sequence[Step],
                 transform: Transform, model: str, want_probs: bool = True) -> Driven:
    """Replay ``steps`` of ``deal`` under ``transform``, checking every step.

    At each step the transformed mover and phase must match, and the original
    legal list mapped by the transform must equal the transformed legal list
    one to one. Simultaneous exchange decisions (double tribute) may come in
    another seat order; they are matched by seat. With ``want_probs`` the
    model's probabilities at each model decision are returned in the original
    candidate order.
    """
    b = RerunBranch(gd.MatchState(), PublicStream(), seat_specs([model] * 4, ["greedy"] * 4))
    out = Replay()
    tdeal = transform.deal(deal)
    if sorted(c for h in tdeal.hands for c in h) != sorted(
            transform.card(c) for h in deal.hands for c in h):
        out.problems.append("the transformed deal is not the transformed deck")
    engine.set_deal(b.state, tdeal)
    back = transform.inverse()
    used = [False] * len(steps)
    cursor = 0
    for _ in range(MAX_STEPS):
        phase = int(b.state.phase)
        if phase == ROUND_END or cursor >= len(steps) or out.problems:
            break
        seat = back.seat(int(b.state.to_move))
        index = next((i for i in range(cursor, min(cursor + 4, len(steps)))
                      if not used[i] and steps[i].seat == seat and steps[i].phase == phase), None)
        if index is None:
            out.problems.append(f"step {cursor}: mover or phase differs")
            break
        step = steps[index]
        actions = engine.legal_actions(b.state)
        where = {identity_key(a): i for i, a in enumerate(actions)}
        mapping = [where.get(transform.key(k)) for k in step.legal]
        if (len(where) != len(actions) or len(mapping) != len(actions) or None in mapping
                or len(set(mapping)) != len(mapping)):
            out.problems.append(f"step {index}: candidate lists do not correspond one to one")
            break
        if want_probs and step.decision:
            table = yield b
            out.probs[index] = table.probs[np.asarray(mapping)]
        _apply(engine, b, phase, actions, mapping[step.legal.index(step.key)])
        out.steps.append(Step(transform.seat(step.seat), phase, transform.key(step.key),
                              [transform.key(k) for k in step.legal], step.decision))
        used[index] = True
        while cursor < len(steps) and used[cursor]:
            cursor += 1
    if not out.problems and (int(b.state.phase) != ROUND_END or not all(used)):
        out.problems.append("the transformed round and the original end differently")
    out.state, out.stream = b.state, b.stream
    return out


def drive(runner: SeatRerunner, generators: Sequence[Driven]) -> list[Replay]:
    """Run generators side by side; each model call serves every waiting generator."""
    results: list[Replay | None] = [None] * len(generators)
    waiting: dict[int, RerunBranch] = {}
    for i, g in enumerate(generators):
        try:
            waiting[i] = next(g)
        except StopIteration as stop:
            results[i] = stop.value
    while waiting:
        keys = list(waiting)
        tables = runner.tables([waiting[i] for i in keys])
        for i, table in zip(keys, tables):
            try:
                waiting[i] = generators[i].send(table)
            except StopIteration as stop:
                results[i] = stop.value
                del waiting[i]
    return results  # type: ignore[return-value]


def state_signature(state: gd.MatchState) -> tuple:
    """What a state holds, compared field by field (``serialize`` copies the struct,
    padding bytes included, so equal states can differ there)."""
    return (state.hash(), int(state.phase), int(state.round_index), int(state.to_move),
            list(state.levels), list(state.order), list(state.tribute_moves),
            [state.hand(s) for s in range(4)], [state.played(s) for s in range(4)])


def same_round(a: Replay, b: Replay) -> bool:
    """Same final state and same public record."""
    if a.state is None or b.state is None or state_signature(a.state) != state_signature(b.state):
        return False
    ra, rb = stream_record(a.stream), stream_record(b.stream)
    return all(np.array_equal(ra[k], rb[k]) for k in ra)


def compare(base: Replay, other: Replay) -> list[dict]:
    """Per model decision: total variation, largest difference, argmax change."""
    rows = []
    for step, p in sorted(base.probs.items()):
        q = other.probs[step]
        rows.append({"step": int(step), "candidates": int(len(p)),
                     "tv": float(0.5 * np.abs(p - q).sum()), "max_abs": float(np.abs(p - q).max()),
                     "argmax_changed": int(np.argmax(p) != np.argmax(q))})
    return rows


def symmetry_rows(runner: SeatRerunner, deals: Sequence[gd.DealSpec], seed: int,
                  per_kind: int, model: str = "M") -> tuple[list[dict], dict]:
    """Rows of ``compare`` per deal and transform, and the self-check counts."""
    engine = runner.engine
    originals = drive(runner, [record_round(engine, d, model, np.random.default_rng([seed, i]))
                               for i, d in enumerate(deals)])
    rng = random.Random(seed)
    plan = [(i, t) for i in range(len(deals)) for t in pick_transforms(rng, per_kind)]
    checks: dict[str, Any] = {"deals": len(deals), "transforms": len(plan), "steps": 0,
                              "decisions": 0, "identity_identical": 0, "identity_max_abs": 0.0,
                              "inverse_identical": 0, "problems": []}
    # The identity replay checks the replay path itself: same probabilities, same round.
    gens = [replay_round(engine, deals[i], originals[i].steps, Transform(0), model)
            for i in range(len(deals))]
    gens += [replay_round(engine, deals[i], originals[i].steps, t, model) for i, t in plan]
    replays = drive(runner, gens)
    identity, transformed = replays[:len(deals)], replays[len(deals):]
    for i, (orig, same) in enumerate(zip(originals, identity)):
        checks["steps"] += len(orig.steps)
        checks["decisions"] += len(orig.probs)
        problems = orig.problems + same.problems
        # Batches of other sizes may move float32 results in the last bits.
        gap = max((float(np.abs(orig.probs[k] - same.probs.get(k, np.inf)).max())
                   for k in orig.probs), default=0.0)
        checks["identity_max_abs"] = max(checks["identity_max_abs"], gap)
        if not problems and same_round(orig, same) and orig.probs.keys() == same.probs.keys() \
                and gap <= IDENTITY_TOLERANCE:
            checks["identity_identical"] += 1
        else:
            checks["problems"].append(f"deal {i} identity: {problems or 'replay differs'}")
    # The inverse transform of each transformed round must give the original back.
    backs = drive(runner, [replay_round(engine, t.deal(deals[i]), out.steps, t.inverse(), model,
                                        want_probs=False)
                           for (i, t), out in zip(plan, transformed)])
    rows = []
    for (i, t), out, back in zip(plan, transformed, backs):
        if out.problems:
            checks["problems"].extend(f"deal {i} {t.label()}: {p}" for p in out.problems)
            continue
        if not back.problems and same_round(back, originals[i]):
            checks["inverse_identical"] += 1
        else:
            checks["problems"].append(f"deal {i} {t.label()}: the inverse does not restore"
                                      f" the round {back.problems}")
        for row in compare(originals[i], out):
            rows.append({"deal": i, "kind": t.kind, "transform": t.label(), **row})
    return rows, checks


def symmetry_report(rows: Sequence[dict], seed: int = 0) -> dict:
    out = {}
    for kind in ("rotation", "suits", "both"):
        members = [r for r in rows if r["kind"] == kind]
        deals = [r["deal"] for r in members]
        out[kind] = {"decisions": len(members),
                     "tv": summary([r["tv"] for r in members], deals, seed),
                     "argmax_changed": summary([r["argmax_changed"] for r in members], deals, seed),
                     "max_abs_max": max((r["max_abs"] for r in members), default=None)}
    return out


def symmetry(args: argparse.Namespace) -> dict:
    runner = SeatRerunner.from_checkpoints({"M": args.checkpoint}, args.device, args.threads)
    rng = random.Random(args.seed)
    deals = [make_deal(rng, args.tribute_fraction) for _ in range(args.deals)]
    rows, checks = symmetry_rows(runner, deals, args.seed, args.per_kind)
    return {"meta": meta(args, runner), "checks": checks,
            "kinds": symmetry_report(rows, args.seed), "rows": rows}


# ---- critic --------------------------------------------------------------------------

def critic_rows(runner: SeatRerunner, critic, seats, matches: int, seed: int, max_rounds: int
                ) -> list[dict]:
    """Critic value at each model decision, from the mover's view, with the round return."""
    import torch

    pending: list[dict] = []
    scored = []

    def flush():
        if not pending:
            return
        batch = {key: np.stack([r[key] for r in pending]) for key in ("obs", "hidden")}
        if critic.config.vrpo:
            batch.update(counts=np.asarray([len(r["probs"]) for r in pending]),
                         cand=np.concatenate([r["cand"] for r in pending]),
                         probs=np.concatenate([r["probs"] for r in pending]))
        values = predict_v_round(critic, batch, torch)
        for r, v in zip(pending, values):
            scored.append((r["branch"], r["round"], r["deal"], r["seat"], r["cards_left"], float(v)))
        pending.clear()

    def observe(branch, table, choice, deal):
        state = branch.state
        seat = int(state.to_move)
        row = {"branch": branch, "round": len(branch.rounds), "deal": deal,
               "seat": seat, "cards_left": len(state.hand(seat)),
               "obs": np.asarray(state.observation(seat), np.uint8),
               "hidden": hidden_counts(state, seat).reshape(-1)}
        if critic.config.vrpo:
            row["cand"] = np.asarray([runner.engine.encode_action(a, state, seat)
                                      for a in runner.engine.legal_actions(state)], np.uint8)
            probs = table.probs
            if branch.seats[seat].greedy:
                probs = np.zeros_like(probs)
                probs[choice] = 1.
            row["probs"] = probs
        pending.append(row)
        if len(pending) == 4096:
            flush()

    play_observed(runner, seats, matches, seed, max_rounds, observe)
    flush()
    return [{"deal": deal, "cards_left": size, "value": v,
             "return": team_return(branch.rounds[index]["seat_return"], seat)}
            for branch, index, deal, seat, size, v in scored]


def critic_report(rows: Sequence[dict], seed: int = 0, samples: int = 500) -> dict:
    """Bias, MSE and slope per cards-left bucket, intervals from resampling deals."""
    out = {}
    buckets = [("all", (0, 27)), *[(f"{a}-{b}", (a, b)) for a, b in CARD_BUCKETS]]
    for label, (low, high) in buckets:
        members = [r for r in rows if low <= r["cards_left"] <= high]
        if len(members) < 3:
            out[label] = {"n": len(members)}
            continue
        values = np.asarray([r["value"] for r in members])
        targets = np.asarray([r["return"] for r in members])
        entry = calibration(values, targets)
        unique, index = np.unique(np.asarray([str(r["deal"]) for r in members]),
                                  return_inverse=True)
        entry["deals"] = int(len(unique))
        if len(unique) > 1:
            by_deal = [np.flatnonzero(index == k) for k in range(len(unique))]
            rng = np.random.default_rng(seed)
            draws: dict[str, list[float]] = {"bias": [], "mse": [], "slope": []}
            for _ in range(samples):
                picked = np.concatenate([by_deal[k] for k in
                                         rng.integers(0, len(unique), len(unique))])
                stats = calibration(values[picked], targets[picked])
                for key in draws:
                    draws[key].append(stats[key])
            for key, got in draws.items():
                finite = np.asarray(got)[np.isfinite(got)]
                if len(finite):
                    entry[f"{key}_ci95"] = [float(np.quantile(finite, 0.025)),
                                            float(np.quantile(finite, 0.975))]
        out[label] = entry
    return out


def critic(args: argparse.Namespace) -> dict:
    from train.history_model import load_history_checkpoint

    _, value_net, _ = load_history_checkpoint(args.checkpoint, args.device)
    value_net.eval()
    runner = SeatRerunner.from_checkpoints({"M": args.checkpoint}, args.device, args.threads)
    rows = critic_rows(runner, value_net, seat_specs(["M"] * 4, ["sample"] * 4), args.matches,
                       args.seed, args.max_rounds)
    return {"meta": meta(args, runner), "decisions": len(rows),
            "by_cards_left": critic_report(rows, args.seed)}


# ---- CLI -----------------------------------------------------------------------------

def meta(args: argparse.Namespace, runner: SeatRerunner) -> dict:
    from infra.history_artifacts import source_identity

    source = source_identity()
    return {"command": args.command, "args": vars(args), "seed": args.seed,
            "models": runner.identities,
            "source": {k: source.get(k) for k in ("revision", "dirty", "source_sha256")}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--seed", type=int, default=20261216)
        p.add_argument("--output", required=True)

    d = sub.add_parser("distribution", help="probabilities by situation")
    common(d)
    d.add_argument("--seat", action="append", default=[], required=True,
                   help="CHECKPOINT:sample or CHECKPOINT:greedy, once per seat (0..3)")
    d.add_argument("--matches", type=int, default=8)
    d.add_argument("--max-rounds", type=int, default=3)
    d.add_argument("--near-finish", type=int, default=6,
                   help="another seat still playing holds at most this many cards")
    c = sub.add_parser("cost", help="drawn candidate against the top one")
    common(c)
    c.add_argument("--points", required=True, help="output of eval.rerun record")
    c.add_argument("--hesitant", type=float, default=0.6, help="top probability below this")
    c.add_argument("--confident", type=float, default=0.9, help="top probability at least this")
    c.add_argument("--per-class", type=int, default=200, help="points per class (0: all)")
    s = sub.add_parser("symmetry", help="seat rotations and suit permutations")
    common(s)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--deals", type=int, default=8)
    s.add_argument("--per-kind", type=int, default=2,
                   help="transforms per kind and deal (rotation, suits, both); 0: all 23")
    s.add_argument("--tribute-fraction", type=float, default=0.5)
    k = sub.add_parser("critic", help="critic value against the round return")
    common(k)
    k.add_argument("--checkpoint", required=True)
    k.add_argument("--matches", type=int, default=8)
    k.add_argument("--max-rounds", type=int, default=3)
    args = parser.parse_args(argv)
    report = {"distribution": distribution, "cost": cost, "symmetry": symmetry,
              "critic": critic}[args.command](args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({"command": args.command, "output": args.output}))
    if args.command == "symmetry" and report["checks"]["problems"]:
        print(json.dumps({"symmetry_check_problems": report["checks"]["problems"][:10]}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
