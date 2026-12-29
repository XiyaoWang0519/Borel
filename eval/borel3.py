"""Fixed-depth Borel 3 evaluation and independent review of changed choices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import gd
import numpy as np
import torch

from eval.duplicate import (DuplicateScore, RoundScore, bootstrap_interval, deal_set_sha256,
                            generate_deals, play_duplicate_teams)
from eval.history_policy import HistoryPolicy
from infra.history_artifacts import engine_digest, source_identity
from infra.model_identity import model_digest
from train.borel3 import DEPTHS
from train.borel3.branch_history import BranchHistory
from train.borel3.history import PublicCache
from train.borel3.model import Borel3Actor
from train.borel3.play import Table, continuation, decision_inputs, depth_choices, make_engine
from train.borel3.ppo import load_actor
from train.borel3.rollout import greedy_play
from train.common.inputs import DecisionInputs
from train.history_events import resolve_forced_passes
from train.public_history import PublicStream


class Borel3Policy(HistoryPolicy):
    """Scalar evaluator. One isolated stream per policy per match."""

    def __init__(self, actor: Borel3Actor, depth: int) -> None:
        if depth not in DEPTHS:
            raise ValueError("use depth 1, 2 or 4")
        super().__init__(actor, name=f"Borel 3 k={depth}", device=str(actor.history.bos.device))
        self.depth = depth
        self.cache = PublicCache()

    def start_match(self, match_id: int = -1) -> None:
        super().start_match(match_id)
        self.cache = PublicCache()

    @torch.no_grad()
    def act(self, inputs: DecisionInputs, generator: torch.Generator | None = None,
            encoded: torch.Tensor | None = None) -> np.ndarray:
        choice, _ = self.actor.act(inputs, generator, depth=self.depth, caches=[self.cache],
                                   encoded=encoded)
        return choice.cpu().numpy()


@torch.no_grad()
def review(table: Table, actor: Borel3Actor, shallow: int = 1, deep: int = 4,
           continuation_depth: int = 1) -> dict:
    """Lock both choices before replaying the actual deal under a common policy."""
    if continuation_depth not in DEPTHS:
        raise ValueError("invalid continuation depth")
    engine = make_engine()
    legal, a, b = depth_choices(engine, actor, table, shallow, deep)
    record = dict(seat=table.state.to_move, prefix=table.stream.prefix, shallow=a, deep=b,
                  shallow_move=legal[a].as_tuple(), deep_move=legal[b].as_tuple(), difference=0)
    if a != b:
        root = table.record()
        first, second = [continuation(engine, actor, root, i, depth=continuation_depth, to_end=True)
                         for i in (a, b)]
        record.update(difference=second.gain - first.gain, shallow_future=asdict(first),
                      deep_future=asdict(second))
    return record


@torch.no_grad()
def _single_choice(engine: gd.Engine, actor: Borel3Actor, table: Table, legal: list[gd.Action],
                   depth: int, prefixes: list[int]) -> int:
    """Rebuild only this observer's scalar public cache at its original query boundaries."""
    x = decision_inputs(engine, [table], [legal], actor.history.bos.device)
    cache = PublicCache()
    for prefix in prefixes:
        actor.history(x.streams, x.match_index, torch.full_like(x.prefix, prefix),
                      x.seat, x.round_index, [cache])
    choice, _ = actor.act(x, depth=depth, caches=[cache])
    return int(choice.item())


@torch.no_grad()
def _batch(actor: Borel3Actor, hands: list[gd.DealSpec], shallow: int, deep: int
           ) -> tuple[list[tuple[DuplicateScore, DuplicateScore]], int]:
    """One all-shallow round and two deep-seat assignments per independent deal."""
    engine = make_engine()
    tables = []
    for deal in hands:
        for _ in range(3):
            state = gd.MatchState()
            engine.set_deal(state, deal)
            tables.append(Table(state, PublicStream(len(tables))))
    cache = BranchHistory([t.stream for t in tables])
    decisions = [0] * len(tables)
    scores = [None] * len(tables)
    prefixes = [[[] for _ in range(4)] for _ in tables]
    rescored = 0
    active = list(range(len(tables)))
    while active:
        ready, actions, depths = [], [], []
        for i in active:
            t = tables[i]
            resolve_forced_passes(engine, t.state, [t])
            if t.state.phase == gd.Phase.RoundEnd:
                r = engine.end_round(t.state)
                scores[i] = RoundScore(tuple(r.order), r.winning_team, r.gain,
                                       tuple(r.seat_return), decisions[i])
                continue
            if t.state.phase != gd.Phase.Play or decisions[i] >= 2000:
                raise RuntimeError("expected an independent Borel 3 play round")
            ready.append(i)
            actions.append(engine.legal_actions(t.state))
            # Slot zero is the control. The focal seat is 0 in the first
            # assignment, 1 in the second. Everyone else stays shallow.
            depths.append(deep if t.state.to_move == i % 3 - 1 else shallow)
        if not ready:
            break
        picks = greedy_play(engine, actor, [tables[i] for i in ready], actions, depths, cache)
        active = []
        for i, legal, depth, k in zip(ready, actions, depths, picks, strict=True):
            t = tables[i]
            prior = prefixes[i][t.state.to_move]
            if k is None:
                k = _single_choice(engine, actor, t, legal, depth, prior)
                rescored += 1
            prior.append(t.stream.prefix)
            t.play(engine, legal[k])
            decisions[i] += 1
            active.append(i)
    result = []
    for i in range(len(hands)):
        base, first, swapped = scores[3 * i:3 * i + 3]
        # Under greedy all-shallow play swapping identical policies preserves
        # every seat's choices. Keep both returns for the duplicate scorer.
        result.append((DuplicateScore(base, base), DuplicateScore(first, swapped)))
    return result, rescored


def compare(actor: Borel3Actor, shallow: int, deep: int, deals: int, seed: int, *,
            batch_size: int | None = None) -> dict:
    """Change one seat only. Use the same two seat assignments on each deal."""
    if shallow >= deep:
        raise ValueError("deep must exceed shallow")
    if batch_size is not None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch size must be a positive number of deals")
        if actor.config.slots != 64:
            raise ValueError("batched depth evaluation requires 64 slots")
    reference, candidate = Borel3Policy(actor, shallow), Borel3Policy(actor, deep)
    hands = generate_deals(deals, seed)
    records, rescored = [], 0
    step = batch_size or 1
    for start in range(0, deals, step):
        if batch_size:
            results, count = _batch(actor, hands[start:start + step], shallow, deep)
            rescored += count
        else:
            base, extra = [play_duplicate_teams(hands[start], (focal, reference), (reference, reference),
                                                seed + start) for focal in (reference, candidate)]
            results = [(base, extra)]
        for base, extra in results:
            records.append(dict(shallow=asdict(base), deep=asdict(extra),
                                difference=extra.levels_per_round - base.levels_per_round))
    diffs = [r["difference"] for r in records]
    return dict(shallow=shallow, deep=deep, fixed_depth=shallow, seed=seed,
                model=model_digest(actor.state_dict()), config=asdict(actor.config),
                source=source_identity()["source_sha256"], engine=engine_digest(),
                deals=deal_set_sha256(hands), mean_gain=float(np.mean(diffs)),
                bootstrap_95_ci=bootstrap_interval(diffs, seed) if deals > 1 else None,
                evaluator=dict(batch_size=batch_size, rescored_decisions=rescored,
                               device=str(reference.device), dtype=str(actor.history.bos.dtype),
                               precision=torch.get_float32_matmul_precision(), torch=str(torch.__version__)),
                records=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--shallow", type=int, choices=DEPTHS, default=1)
    parser.add_argument("--deep", type=int, choices=DEPTHS, default=4)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--batch-size", type=int, help="evaluate N deals (3N rounds) together, 64 slots")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        parser.error("choose a new output file")
    report = compare(load_actor(args.checkpoint, device=args.device), args.shallow, args.deep,
                     args.deals, args.seed, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
