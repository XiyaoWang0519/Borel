"""Fixed-depth Borel 3 evaluation and independent review of changed choices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from eval.duplicate import (bootstrap_interval, deal_set_sha256, generate_deals,
                            play_duplicate_teams)
from eval.history_policy import HistoryPolicy
from infra.history_artifacts import engine_digest, source_identity
from infra.model_identity import model_digest
from train.borel3 import DEPTHS
from train.borel3.history import PublicCache
from train.borel3.model import Borel3Actor
from train.borel3.play import Table, continuation, decision_inputs, make_engine
from train.borel3.ppo import load_actor
from train.history_model import DecisionInputs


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
    engine = make_engine()
    legal = engine.legal_actions(table.state)
    inputs = decision_inputs(engine, [table], [legal], actor.history.bos.device)
    exits = actor.exits(inputs, (shallow, deep))
    a, b = (int(exits[k].logits.argmax()) for k in (shallow, deep))
    record = dict(seat=table.state.to_move, prefix=table.stream.prefix, shallow=a, deep=b,
                  shallow_move=legal[a].as_tuple(), deep_move=legal[b].as_tuple(), difference=0)
    if a != b:
        root = table.record()
        first, second = [continuation(engine, actor, root, i, depth=continuation_depth, to_end=True)
                         for i in (a, b)]
        record.update(difference=second.gain - first.gain, shallow_future=asdict(first),
                      deep_future=asdict(second))
    return record


def compare(actor: Borel3Actor, shallow: int, deep: int, deals: int, seed: int) -> dict:
    """Change one seat only. Use the same two seat assignments on each deal."""
    if shallow >= deep:
        raise ValueError("deep must exceed shallow")
    reference, candidate = Borel3Policy(actor, shallow), Borel3Policy(actor, deep)
    hands = generate_deals(deals, seed)
    records = []
    for i, deal in enumerate(hands):
        def play(focal: Borel3Policy):
            return play_duplicate_teams(deal, (focal, reference), (reference, reference), seed + i)

        base, extra = play(reference), play(candidate)
        records.append(dict(shallow=asdict(base), deep=asdict(extra),
                            difference=extra.levels_per_round - base.levels_per_round))
    diffs = [r["difference"] for r in records]
    return dict(shallow=shallow, deep=deep, fixed_depth=shallow, seed=seed,
                model=model_digest(actor.state_dict()), config=asdict(actor.config),
                source=source_identity()["source_sha256"], engine=engine_digest(),
                deals=deal_set_sha256(hands), mean_gain=float(np.mean(diffs)),
                bootstrap_95_ci=bootstrap_interval(diffs, seed) if deals > 1 else None,
                records=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--shallow", type=int, choices=DEPTHS, default=1)
    parser.add_argument("--deep", type=int, choices=DEPTHS, default=4)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        parser.error("choose a new output file")
    report = compare(load_actor(args.checkpoint), args.shallow, args.deep, args.deals, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
