"""Local Botzone-style pairs at level 2. No network access or ladder submissions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import gd

from eval.batched import EvalConfig, play_round_pairs_batch
from eval.danlm.arena import deal_from_json, deal_to_json
from eval.duplicate import (DuplicateScore, RoundScore, bootstrap_interval, deal_set_sha256,
                            generate_deals, ladder_points, play_round_seats, summarize_duplicates)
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


def _seating(lineup: tuple[Policy, ...], seed: int, same_hands: bool) -> tuple:
    a, partner, left, right = lineup
    order = (a, left, partner, right)
    if same_hands:
        return order, (left, a, right, partner), 0, 0
    seat = seed % 4
    seats = order[-seat:] + order[:-seat]
    # The candidate sits at seat in leg one and 3-seat in leg two. Move
    # those seats to 0 and 1 only when scoring the two finished rounds.
    return seats, seats[::-1], seat, (3 - seat) - 1


def _round(deal: gd.DealSpec, seats: tuple[Policy, ...], seed: int) -> RoundScore:
    engine = gd.Engine(gd.RuleConfig.botzone())
    state = gd.MatchState()
    engine.set_deal(state, deal)
    for player in history_listeners(seats):
        player.start_match()
    return play_round_seats(engine, state, seats, seed)


def _rotate(score: RoundScore, offset: int) -> RoundScore:
    # Only rotate the finished score for the shared paired report. Players
    # can use absolute seats, so rotating inputs before playing is unsafe.
    if not offset:
        return score
    order = tuple((i - offset) % 4 for i in score.order)
    returns = tuple(score.seat_return[(i + offset) % 4] for i in range(4))
    return RoundScore(order, order[0] % 2, score.gain, returns, score.decisions)


def _play(job: tuple[int, dict, dict | None]) -> tuple[DuplicateScore, int]:
    seed, first, second = job
    opponent = next((p for p in _lineup if p.name == "guandan-rl"), None)
    before = getattr(opponent, "masked_straights", 0)
    a, b, x, y = _seating(_lineup, seed, second is None)
    score = DuplicateScore(
        _rotate(_round(deal_from_json(first), a, seed), x),
        _rotate(_round(deal_from_json(first if second is None else second), b, seed), y),
    )
    return score, getattr(opponent, "masked_straights", 0) - before


def _batched(specs: tuple[str, ...], pairs: list, seed: int, same_hands: bool,
             batch_size: int, device: str) -> list[DuplicateScore]:
    config = EvalConfig(batch_size=batch_size, kv_cache=True)
    if any(s != "greedy" for s in specs):
        import torch
        torch.set_num_threads(1)
    players = {s: load_policy(s, device) for s in dict.fromkeys(specs)}
    lineup = tuple(players[s] for s in specs)
    seated, offsets = [], []
    for i, (first, second) in enumerate(pairs):
        a, b, x, y = _seating(lineup, seed + i, same_hands)
        seated.append(((first, a), (second, b)))
        offsets.append((x, y))
    scores = play_round_pairs_batch(seated, gd.RuleConfig.botzone(), seed, config)
    return [DuplicateScore(_rotate(s.first, x), _rotate(s.swapped, y))
            for s, (x, y) in zip(scores, offsets, strict=True)]


def evaluate(candidate: str, partner: str | None, opponents: tuple[str, str],
             deals: int, seed: int, workers: int = 1, *, same_hands: bool = False,
             batch_size: int | None = None, device: str = "cpu") -> dict[str, Any]:
    """Keep all other seats fixed. Omit partner to measure two copies together."""
    specs = (candidate, partner or candidate, *opponents)
    if len(opponents) != 2 or workers < 1:
        raise ValueError("expected two opponents and at least one worker")
    if batch_size is None and device != "cpu":
        raise ValueError("a non-CPU device requires --batch-size")
    if batch_size is not None:
        if workers != 1 or batch_size < 1:
            raise ValueError("use one worker and a positive batch size")
        if any(s in ("random", "danlm", "guandan-rl") for s in specs):
            raise ValueError("batched ladder supports greedy Borel checkpoints and greedy only")
        if device != "cpu" and all(s == "greedy" for s in specs):
            raise ValueError("a non-CPU device requires a model")
    files = {spec: _input(spec) for spec in dict.fromkeys(specs)}
    source = source_identity()["source_sha256"]
    pairs = deal_pairs(deals, seed, same_hands)
    if batch_size is not None:
        scores = _batched(specs, pairs, seed, same_hands, batch_size, device)
        masked = ()
    else:
        jobs = [(seed + i, deal_to_json(a), None if same_hands else deal_to_json(b))
                for i, (a, b) in enumerate(pairs)]
        if workers == 1:
            _init(specs)
            results = list(map(_play, jobs))
        else:
            with ProcessPoolExecutor(workers, initializer=_init, initargs=(specs,)) as pool:
                results = list(pool.map(_play, jobs, chunksize=4))
        scores, masked = zip(*results)
    hands = [a for a, _ in pairs] if same_hands else [hand for pair in pairs for hand in pair]
    summary = summarize_duplicates(scores, seed, by_seat=not same_hands)
    identities = {s: {"name": Path(s).name, "sha256": f.digest() if f else None}
                  for s, f in files.items()}
    return dict(mode="ladder", rules="botzone", level=0, tribute=False, seed=seed, deals=deals,
                pairing="same_hands" if same_hands else "reverse_redeal",
                evaluator=dict(backend="batched" if batch_size is not None else "scalar",
                               device=device, batch_size=batch_size, workers=workers,
                               kv_cache=batch_size is not None and any(s != "greedy" for s in specs)),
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
    parser.add_argument("--batch-size", type=int, help="opt into batched play, in two-leg pairs per wave")
    parser.add_argument("--device", default="cpu", help="model device for batched play")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    result = evaluate(args.candidate, args.partner, tuple(args.opponents),
                      args.deals, args.seed, args.workers, same_hands=args.same_hands,
                      batch_size=args.batch_size, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False)
    print(args.deals, "pairs", result["pairs"])


if __name__ == "__main__":
    main()
