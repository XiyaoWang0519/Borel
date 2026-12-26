"""Local Botzone-style pairs at level 2. No network access or ladder submissions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import gd

from eval.danlm.arena import deal_from_json, deal_to_json
from eval.duplicate import (DuplicateScore, RoundScore, bootstrap_interval, deal_set_sha256,
                            generate_deals, ladder_points, play_duplicate_teams, play_round_seats,
                            summarize_duplicates)
from eval.history_events import history_listeners
from eval.inputs import EvaluationFile
from eval.policies import Policy, load_policy
from infra.history_artifacts import engine_digest, source_identity


def pair_stats(levels: list[float], seed: int, *, by_seat: bool = False) -> dict:
    """Count one win, draw or loss per deal, regardless of the winning margin."""
    points = ladder_points(levels)
    return dict(wins=int(sum(points == 1)), draws=int(sum(points == 0.5)),
                losses=int(sum(points == 0)), score=float(points.mean()),
                bootstrap_95_ci=list(bootstrap_interval(points, seed, by_seat=by_seat))
                if len(points) > 1 else None)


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
    if any(spec not in ("greedy", "random") for spec in specs):
        import torch
        torch.set_num_threads(1)
    players = {spec: _load(spec) for spec in dict.fromkeys(specs)}
    _lineup = tuple(players[spec] for spec in specs)


def deal_pairs(count: int, seed: int, same_hands: bool = False) -> list[tuple[gd.DealSpec, gd.DealSpec]]:
    """Seat zero opens each new deal. The duplicate control keeps its sampled leader."""
    hands = generate_deals(count if same_hands else 2 * count, seed, level=0)
    if same_hands:
        return [(hand, hand) for hand in hands]
    for hand in hands:
        hand.leader = 0
    return list(zip(hands[::2], hands[1::2]))


def _round(deal: gd.DealSpec, seats: tuple[Policy, ...], seed: int, offset: int) -> RoundScore:
    engine = gd.Engine(gd.RuleConfig.botzone())
    state = gd.MatchState()
    engine.set_deal(state, deal)
    for player in history_listeners(seats):
        player.start_match()
    score = play_round_seats(engine, state, seats, seed)
    # Only rotate the finished score for the shared paired report. Players
    # can use absolute seats, so rotating inputs before playing is unsafe.
    order = tuple((i - offset) % 4 for i in score.order)
    returns = tuple(score.seat_return[(i + offset) % 4] for i in range(4))
    return RoundScore(order, order[0] % 2, score.gain, returns, score.decisions)


def _play(job: tuple[int, dict, dict | None]) -> tuple[DuplicateScore, int]:
    seed, first, second = job
    a, partner, left, right = _lineup
    opponent = next((p for p in _lineup if p.name == "guandan-rl"), None)
    before = getattr(opponent, "masked_straights", 0)
    if second is None:
        score = play_duplicate_teams(deal_from_json(first), (a, partner), (left, right),
                                     seed, gd.RuleConfig.botzone())
    else:
        seat = seed % 4
        order = (a, left, partner, right)
        seats = order[-seat:] + order[:-seat]
        score = DuplicateScore(
            _round(deal_from_json(first), seats, seed, seat),
            _round(deal_from_json(second), seats[::-1], seed, (3 - seat) - 1),
        )
    return score, getattr(opponent, "masked_straights", 0) - before


def evaluate(candidate: str, partner: str | None, opponents: tuple[str, str],
             deals: int, seed: int, workers: int = 1, *, same_hands: bool = False) -> dict[str, Any]:
    """Keep all other seats fixed. Omit partner to measure two copies together."""
    specs = (candidate, partner or candidate, *opponents)
    files = {spec: _input(spec) for spec in dict.fromkeys(specs)}
    source = source_identity()["source_sha256"]
    if len(opponents) != 2 or workers < 1:
        raise ValueError("expected two opponents and at least one worker")
    pairs = deal_pairs(deals, seed, same_hands)
    jobs = [(seed + i, deal_to_json(a), None if same_hands else deal_to_json(b))
            for i, (a, b) in enumerate(pairs)]
    hands = [a for a, _ in pairs] if same_hands else [hand for pair in pairs for hand in pair]
    if workers == 1:
        _init(specs)
        results = list(map(_play, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(specs,)) as pool:
            results = list(pool.map(_play, jobs, chunksize=4))
    scores, masked = zip(*results)
    summary = summarize_duplicates(scores, seed, by_seat=not same_hands)
    identities = {s: {"name": Path(s).name, "sha256": f.digest() if f else None}
                  for s, f in files.items()}
    return dict(mode="ladder", rules="botzone", level=0, tribute=False, seed=seed, deals=deals,
                pairing="same_hands" if same_hands else "reverse_redeal",
                candidate=identities[candidate], partner=identities[partner] if partner else "copy",
                opponents=[identities[s] for s in opponents], engine_digest=engine_digest(),
                source_sha256=source, deal_set_sha256=deal_set_sha256(hands),
                masked_straights={str(i): n for i, n in enumerate(masked) if n},
                duplicates=summary, pairs=pair_stats(summary["pair_scores"], seed, by_seat=not same_hands))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--partner", help="default: a second copy of the candidate")
    parser.add_argument("--opponents", nargs=2, required=True, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--deals", type=int, required=True, help="number of two-round pairs")
    parser.add_argument("--same-hands", action="store_true",
                        help="repeat the hands and leader as a control instead of redealing")
    parser.add_argument("--seed", type=int, default=2026121301)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    result = evaluate(args.candidate, args.partner, tuple(args.opponents),
                      args.deals, args.seed, args.workers, same_hands=args.same_hands)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False)
    print(args.deals, "pairs", result["pairs"])


if __name__ == "__main__":
    main()
