"""Local Botzone-style pairs at level 2. No network access or ladder submissions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import gd
import numpy as np
import torch

from eval.danlm.arena import deal_from_json, deal_to_json
from eval.duplicate import (DuplicateScore, bootstrap_interval, deal_set_sha256,
                            generate_deals, play_duplicate_teams, summarize_duplicates)
from eval.inputs import EvaluationFile
from eval.policies import Policy, load_policy
from infra.history_artifacts import engine_digest, source_identity


def pair_stats(levels: list[float], seed: int) -> dict:
    """Count one win, draw or loss per deal, regardless of the winning margin."""
    points = (np.sign(levels) + 1) / 2
    return dict(wins=int(sum(points == 1)), draws=int(sum(points == 0.5)),
                losses=int(sum(points == 0)), score=float(points.mean()),
                bootstrap_95_ci=list(bootstrap_interval(points, seed)) if len(points) > 1 else None)


def _input(spec: str) -> EvaluationFile | None:
    if spec in ("random", "greedy"):
        return None
    if spec == "danlm":
        from eval.danlm.pure import default_weights_path
        return EvaluationFile(default_weights_path())
    if spec == "guandan-rl":
        from eval.guandan_rl import weights_path
        return EvaluationFile(weights_path())
    return EvaluationFile(Path(spec))


def _load(spec: str) -> Policy:
    if spec == "danlm":
        from eval.danlm.pure import DanLMPlayer
        player = DanLMPlayer()
        # All legs share this public round context. start_match clears plays.
        player.begin_round(gd.DealSpec(), gd.MatchState())
        return player
    if spec == "guandan-rl":
        from eval.guandan_rl import GuandanRL
        return GuandanRL()
    return load_policy(spec)


_lineup: tuple[Policy, ...]


def _init(specs: tuple[str, ...]) -> None:
    global _lineup
    torch.set_num_threads(1)
    players = {spec: _load(spec) for spec in dict.fromkeys(specs)}
    _lineup = tuple(players[spec] for spec in specs)


def _play(job: tuple[int, dict]) -> tuple[DuplicateScore, int]:
    seed, deal = job
    a, partner, left, right = _lineup
    opponent = next((p for p in _lineup if p.name == "guandan-rl"), None)
    before = getattr(opponent, "masked_straights", 0)
    score = play_duplicate_teams(deal_from_json(deal), (a, partner), (left, right),
                                 seed, gd.RuleConfig.botzone())
    return score, getattr(opponent, "masked_straights", 0) - before


def evaluate(candidate: str, partner: str | None, opponents: tuple[str, str],
             deals: int, seed: int, workers: int = 1) -> dict[str, Any]:
    """Keep all other seats fixed. Omit partner to measure two copies together."""
    specs = (candidate, partner or candidate, *opponents)
    files = {spec: _input(spec) for spec in dict.fromkeys(specs)}
    source = source_identity()["source_sha256"]
    if len(opponents) != 2 or workers < 1:
        raise ValueError("expected two opponents and at least one worker")
    hands = generate_deals(deals, seed, level=0)
    jobs = [(seed + i, deal_to_json(deal)) for i, deal in enumerate(hands)]
    if workers == 1:
        _init(specs)
        results = list(map(_play, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(specs,)) as pool:
            results = list(pool.map(_play, jobs, chunksize=4))
    scores, masked = zip(*results)
    summary = summarize_duplicates(scores, seed)
    identities = {s: {"name": Path(s).name, "sha256": f.digest() if f else None}
                  for s, f in files.items()}
    return dict(mode="ladder", rules="botzone", level=0, tribute=False, seed=seed, deals=deals,
                candidate=identities[candidate], partner=identities[partner] if partner else "copy",
                opponents=[identities[s] for s in opponents], engine_digest=engine_digest(),
                source_sha256=source, deal_set_sha256=deal_set_sha256(hands),
                masked_straights={str(i): n for i, n in enumerate(masked) if n},
                duplicates=summary, pairs=pair_stats(summary["pair_scores"], seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--partner", help="default: a second copy of the candidate")
    parser.add_argument("--opponents", nargs=2, required=True, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2026121301)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    result = evaluate(args.candidate, args.partner, tuple(args.opponents),
                      args.deals, args.seed, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False)
    print(args.deals, "pairs", result["pairs"])


if __name__ == "__main__":
    main()
