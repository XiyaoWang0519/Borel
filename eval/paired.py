"""Paired difference between checkpoints on the same deals or full-match seeds.

    python -m eval.paired A.json B.json [--also A2.json B2.json] [--output diff.json]
    python -m eval.paired A.json B.json --matches [--output diff.json]

Both inputs come from the same evaluator: ``eval.danlm.arena duplicate``
(with ``per_deal``), ``eval.lineage_eval`` or ``eval.ladder``. The deal
set, opponent and seed must match. Each score averages the two legs of a
pair. A ladder pair can contain two fresh deals. Subtract the scores pair
by pair, then resample whole pairs for the interval.
Deals excluded by either run (DanLM mirror failures) are reported
with their reasons, and a worst-case bound shows how far they could move the
difference had they been scored.

With --matches, compare lineage win rates from 2 through A, pairing both
team assignments by engine seed. This is independent of the duplicate rounds.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path

import numpy as np

from eval.danlm.results import checked_rows, danlm_cache_enabled
from eval.pair_stats import bootstrap_interval, duplicate_return, ladder_points, match_pair_score

# A leg's net level gain is within [-3, 3], so a deal score is too and a
# difference of two deal scores is within [-6, 6].
DEAL_SCORE_BOUND = 3.0
NORMAL_95 = 1.959963984540054


@dataclass(frozen=True)
class DealScores:
    kind: str                        # "danlm_duplicate", "lineage_eval" or "ladder"
    name: str
    identity: dict                   # must match between the two runs
    deals: int
    scores: dict[int, float]         # deal -> net levels per round, scored deals only
    round_wins: Mapping[int, float]  # winning legs (0..2), averaged over lineups
    excluded: dict[int, list[str]]   # deal -> failure kinds of its failed legs
    pair_points: dict[int, float] = field(default_factory=dict)  # scored before averaging


def _recorded(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _team_zero_return(leg: dict) -> int:
    """Both evaluators use ownerless rounds, including lineage deals at A."""
    order = leg.get("order") if isinstance(leg, dict) else None
    net = duplicate_return(order)
    team, gain = int(net < 0), abs(net)
    returns = leg.get("seat_return")
    if (type(leg.get("winning_team")) is not int or leg["winning_team"] != team
            or type(leg.get("gain")) is not int or leg["gain"] != gain
            or not isinstance(returns, (list, tuple)) or tuple(returns) != (net, -net) * 2
            or any(type(r) is not int for r in returns)):
        raise ValueError("duplicate payoff disagrees with finishing order")
    return net


def _danlm_scores(report: dict) -> DealScores:
    if "per_deal" not in report:
        raise ValueError("arena output has no per_deal records; rerun with the current "
                         "eval.danlm.arena")
    identity: dict = {key: report.get(key) for key in
                      ("danlm", "danlm_weights_sha256", "engine_digest", "seed", "deals",
                       "tribute_fraction", "deal_set_sha256")}
    identity.update(referee=report.get("referee", "DanLM"),
                    wild_usage=report.get("wild_usage", "all"))
    # A different floating-point path for the opponent can change a close play.
    if danlm_cache_enabled(report):
        identity["danlm_cache"] = True
    if type(identity["seed"]) is not int or not _recorded(identity["danlm"]):
        raise ValueError("missing DanLM opponent or seed")
    if identity["referee"] == "gd (house rules)" and not _recorded(identity["danlm_weights_sha256"]):
        raise ValueError("missing pure DanLM weight digest")
    # Older gd reports identified the entire evaluator but not the engine
    # separately. Two missing digests do not establish a shared referee.
    if identity["referee"] == "gd (house rules)" and not _recorded(identity["engine_digest"]):
        if not _recorded(report.get("source_sha256")):
            raise ValueError("cannot verify gd referee without an engine or source digest")
        identity["referee_source_sha256"] = report["source_sha256"]
    scores, wins, excluded = {}, {}, {}
    for row in checked_rows(report):
        if row["scored"]:
            scores[row["deal"]] = float(row["score"])
            wins[row["deal"]] = int(row["round_wins"])
        else:
            excluded[row["deal"]] = [(leg.get("failure") or {}).get("kind", "unrecorded")
                                     for leg in row["legs"] if leg["status"] != "ok"]
    return DealScores("danlm_duplicate", report.get("checkpoint_name") or report["checkpoint"],
                      identity, int(report["deals"]), scores, wins, excluded)


def _duplicate_identity(report: dict, kind: str) -> tuple[str, dict]:
    """Identify the fixed lineup and referee separately from the changing candidate."""
    common = ("engine_digest", "seed")
    # The single-round deal list and its hash don't describe the engine's match shuffles.
    if kind != "lineage_matches":
        common += ("deals", "deal_set_sha256")
    if type(report.get("seed")) is not int:
        raise ValueError(f"missing or invalid {kind} seed")
    if kind == "ladder":
        identity = {key: report.get(key) for key in
                    (*common, "partner", "opponents", "rules", "level", "tribute")}
        identity["pairing"] = report.get("pairing", "same_hands")
        if identity["pairing"] not in ("same_hands", "reverse_redeal"):
            raise ValueError("unknown ladder pairing")
        if (identity["rules"] != "botzone" or type(identity["level"]) is not int
                or identity["level"] != 0 or identity["tribute"] is not False):
            raise ValueError("expected Botzone ladder rounds at level 2 without tribute")
        opponents = identity["opponents"]
        if (not isinstance(opponents, (list, tuple)) or len(opponents) != 2
                or not _recorded(identity["engine_digest"])):
            raise ValueError("incomplete ladder opponent or referee identity")
        players = [report.get("candidate"), *opponents]
        if identity["partner"] != "copy":
            players.append(identity["partner"])
        for player in players:
            if (not isinstance(player, dict) or not _recorded(player.get("name"))
                    or (player["name"] not in ("random", "greedy")
                        and not _recorded(player.get("sha256")))):
                raise ValueError("missing ladder player name or weight digest")
        name = report["candidate"]["name"]
    else:
        identity = {key: report.get(key) for key in
                    (*common, "baseline_sha256", "baseline_policy_id")}
        if not _recorded(identity["baseline_sha256"]):
            raise ValueError("missing lineage baseline weight digest")
        if not any(k in report for k in ("engine_digest", "baseline_policy_id", "candidate_policy_id")):
            # Older lineage reports recorded only the evaluator source and file digests.
            evaluator = report.get("evaluator")
            source = evaluator.get("source_sha256") if isinstance(evaluator, dict) else None
            if not _recorded(source):
                raise ValueError("cannot verify the legacy lineage referee without an evaluator source")
            identity["referee_source_sha256"] = source
        elif not _recorded(identity["baseline_policy_id"]) or not _recorded(identity["engine_digest"]):
            raise ValueError("incomplete lineage baseline policy or referee identity")
        name = report.get("candidate")
        if not _recorded(name):
            raise ValueError("missing lineage candidate name")
    return name, identity


def deal_scores(report: dict) -> DealScores:
    """Per-deal scores of one evaluation report."""
    if report.get("mode") == "duplicate":
        return _danlm_scores(report)
    ladder = report.get("mode") == "ladder"
    if "duplicates" not in report or not (ladder or "baseline_sha256" in report):
        raise ValueError("expected a duplicate, lineage_eval or ladder report")
    kind = "ladder" if ladder else "lineage_eval"
    name, identity = _duplicate_identity(report, kind)
    summary = report["duplicates"]
    if not isinstance(summary, dict):
        raise ValueError(f"missing {kind} duplicate results")
    pairs, results = summary.get("pair_scores"), summary.get("results")
    count = report.get("deals")
    if (type(count) is not int or count < 1 or not isinstance(pairs, (list, tuple))
            or not isinstance(results, (list, tuple)) or len(pairs) != count or len(results) != count
            or summary.get("deals", count) != count or summary.get("rounds", 2 * count) != 2 * count
            or report.get("excluded_deals", 0) != 0):
        raise ValueError(f"{kind} output does not hold one score per deal")
    wins = {}
    for i, (value, result) in enumerate(zip(pairs, results)):
        if not isinstance(result, dict) or "first" not in result or "swapped" not in result:
            raise ValueError(f"{kind} deal {i} needs both legs")
        first = _team_zero_return(result["first"])
        swapped = _team_zero_return(result["swapped"])
        if type(value) not in (int, float) or value != (first - swapped) / 2:
            raise ValueError(f"{kind} score disagrees with its legs")
        # Team A sits at seats 0/2 in the first leg and 1/3 in the swapped one.
        wins[i] = int(first > 0) + int(swapped < 0)
    mean = sum(pairs) / count
    win_rate = sum(wins.values()) / (2 * count)
    if (summary.get("mean_net_levels_per_round", mean) != mean
            or report.get("mean_net_levels_per_round", mean) != mean
            or summary.get("banker_rate", win_rate) != win_rate):
        raise ValueError(f"{kind} summary disagrees with its legs")
    scores = {i: float(v) for i, v in enumerate(pairs)}
    points = dict(enumerate(ladder_points(pairs).tolist())) if ladder else {}
    if ladder and "pairs" in report:
        stats = report["pairs"]
        if not isinstance(stats, dict) or stats.get("score") != sum(points.values()) / count:
            raise ValueError("ladder pair score disagrees with its legs")
    return DealScores(kind, name, identity, count, scores, wins, {}, points)


def lineup_scores(reports: list[dict]) -> DealScores:
    """Average fixed lineups on each original pair before estimating uncertainty."""
    if len(reports) == 1:
        return deal_scores(reports[0])
    if not reports or any(r.get("mode") != "ladder" for r in reports):
        raise ValueError("--also requires ladder reports")
    lineups = []
    runs = [deal_scores(r) for r in reports]
    player = reports[0]["candidate"]
    first = runs[0]
    shared = {k: v for k, v in first.identity.items() if k not in ("partner", "opponents")}
    for report, run in zip(reports, runs):
        if report["candidate"] != player or any(run.identity[k] != v for k, v in shared.items()):
            raise ValueError("all lineups must use the same candidate, deals and referee")
        seats = [run.identity["partner"], *run.identity["opponents"]]
        if seats[0] == "copy" or seats in lineups:
            raise ValueError("expected distinct lineups of three fixed players")
        lineups.append(seats)

    def average(columns: list[Mapping[int, float]]) -> dict[int, float]:
        return {i: sum(c[i] for c in columns) / len(columns) for i in range(first.deals)}

    return DealScores("ladder", first.name, dict(shared, lineups=lineups), first.deals,
                      average([r.scores for r in runs]), average([r.round_wins for r in runs]),
                      {}, average([r.pair_points for r in runs]))


def _interval(values: np.ndarray, seed: int, samples: int, by_seat: bool) -> dict:
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else math.nan
    return {"mean": mean, "standard_error": se,
            "normal_95_ci": [mean - NORMAL_95 * se, mean + NORMAL_95 * se],
            "bootstrap_95_ci": list(bootstrap_interval(values, seed, samples, by_seat=by_seat))}


def _correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _match_rates(report: dict) -> tuple[str, dict, np.ndarray]:
    """Rebuild the full-match seed schedule used by lineage_eval."""
    full = report.get("full_matches")
    pairs = full.get("pairs") if isinstance(full, dict) else None
    if not isinstance(pairs, list) or not pairs or report.get("mode") is not None:
        raise ValueError("expected a lineage_eval report with --match-pairs")
    name, identity = _duplicate_identity(report, "lineage_matches")
    count = report.get("match_pairs", len(pairs))  # older reports have no declared count
    if type(count) is not int or count != len(pairs):
        raise ValueError("full match count disagrees with requested pairs")
    identity["match_pairs"] = count
    rates = {}
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("invalid full match pair")
        key, rate = match_pair_score(pair.get("first"), pair.get("swapped"))
        if key in rates or not 0 <= key - identity["seed"] < count:
            raise ValueError("duplicate or unexpected full match seed")
        if type(pair.get("win_rate")) not in (float, int) or pair["win_rate"] != rate:
            raise ValueError("pair win rate disagrees with full matches")
        rates[key] = rate
    values = np.array([rates[k] for k in sorted(rates)])
    if type(full.get("win_rate")) not in (float, int) or full["win_rate"] != values.mean():
        raise ValueError("overall win rate disagrees with full matches")
    return name, identity, values


def compare_matches(a: dict, b: dict, seed: int = 0, samples: int = 5000) -> dict:
    """A - B in match win probability, keeping all four results of each seed together."""
    name_a, identity, x = _match_rates(a)
    name_b, other, y = _match_rates(b)
    if identity != other:
        raise ValueError("expected the same full match seeds, baseline and engine")
    if len(x) < 2:
        raise ValueError("at least two full match seeds are required for an interval")
    return dict(a=name_a, b=name_b, kind="lineage_matches", identity=identity,
                seed=seed, bootstrap_samples=samples, match_pairs=len(x),
                a_win_rate=float(x.mean()), b_win_rate=float(y.mean()),
                difference=_interval(x - y, seed, samples, by_seat=False),
                seeds_with_different_score=int(np.count_nonzero(x != y)),
                reading="A - B in full match win rate, resampling whole seeds with both team assignments")


def compare(a: DealScores, b: DealScores, seed: int = 0, samples: int = 5000) -> dict:
    """A - B on the deals both scored, resampling whole deals."""
    if a.kind != b.kind:
        raise ValueError(f"cannot pair a {a.kind} report with a {b.kind} report")
    if not all(_recorded(run.identity.get("deal_set_sha256")) for run in (a, b)):
        raise ValueError("cannot verify the same deals without both deal set hashes")
    mismatched = {key: [a.identity.get(key), b.identity.get(key)] for key in sorted(a.identity.keys() | b.identity.keys())
                  if a.identity.get(key) != b.identity.get(key)}
    if mismatched:
        raise ValueError(f"the two runs are not on the same deals/opponent: {mismatched}")
    common = sorted(set(a.scores) & set(b.scores))
    if len(common) < 2:
        raise ValueError("fewer than two deals scored by both runs")
    score_a = np.array([a.scores[i] for i in common])
    score_b = np.array([b.scores[i] for i in common])
    diff = score_a - score_b
    by_seat = a.identity.get("pairing") == "reverse_redeal"
    win_diff = np.array([a.round_wins[i] - b.round_wins[i] for i in common]) / 2
    union = sorted(set(a.excluded) | set(b.excluded))
    # Had the excluded deals been scored, the all-deal difference would lie in this range.
    total = a.deals
    bound = [(diff.sum() - 2 * DEAL_SCORE_BOUND * len(union)) / total,
             (diff.sum() + 2 * DEAL_SCORE_BOUND * len(union)) / total]
    result = {"a": a.name, "b": b.name, "kind": a.kind, "identity": a.identity,
            "deal_set_verified": True,
            "deals": total, "common_deals": len(common), "seed": seed, "bootstrap_samples": samples,
            "a_levels_per_round": float(score_a.mean()), "b_levels_per_round": float(score_b.mean()),
            "difference": _interval(diff, seed, samples, by_seat),
            # What pairing buys: the standard error two independent samples of
            # these deals would give, and the per-deal score correlation.
            "unpaired_standard_error": float(math.sqrt(
                (score_a.var(ddof=1) + score_b.var(ddof=1)) / len(common))),
            "score_correlation": _correlation(score_a, score_b),
            "round_win_rate_difference": _interval(win_diff, seed, samples, by_seat),
            "deals_with_different_score": int(np.count_nonzero(diff)),
            "excluded": {"a_only": sorted(set(a.excluded) - set(b.excluded)),
                         "b_only": sorted(set(b.excluded) - set(a.excluded)),
                         "both": sorted(set(a.excluded) & set(b.excluded)),
                         "reasons": {str(i): {"a": a.excluded.get(i), "b": b.excluded.get(i)}
                                     for i in union}},
            "difference_bound_if_excluded_scored": [float(bound[0]), float(bound[1])],
            "reading": "difference is A - B in net levels per round on deals both runs scored; "
                       "the bootstrap resamples whole deals, the normal interval uses the "
                       "per-deal standard error of the paired differences"}
    if a.kind == "ladder":
        points = np.array([a.pair_points[i] - b.pair_points[i] for i in common])
        result["pair_score_difference"] = _interval(points, seed, samples, by_seat)
        result["bootstrap_by_seat"] = by_seat and len(common) >= 8
    return result


def _read_report(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return json.load(file)
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--also", nargs=2, type=Path, action="append", default=[], metavar=("A", "B"),
                      help="equally weight another fixed ladder lineup on the same pairs")
    mode.add_argument("--matches", action="store_true",
                      help="compare full match win rates by seed in two lineage_eval reports")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.matches:
        result = compare_matches(_read_report(args.a), _read_report(args.b), args.seed, args.samples)
    else:
        left, right = zip((args.a, args.b), *args.also)
        result = compare(lineup_scores([_read_report(p) for p in left]),
                         lineup_scores([_read_report(p) for p in right]), args.seed, args.samples)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    d = result["difference"]
    if args.matches:
        low, high = d["bootstrap_95_ci"]
        print(f"full match win rate A - B: {d['mean']:+.2%} [{low:+.2%}, {high:+.2%}] "
              f"over {result['match_pairs']} paired seeds")
        return 0
    if "pair_score_difference" in result:
        points = result["pair_score_difference"]
        low, high = points["bootstrap_95_ci"]
        print(f"paired points A - B: {points['mean']:+.3f} [{low:+.3f}, {high:+.3f}]")
    lo, hi = d["bootstrap_95_ci"]
    print(f"{result['a']} - {result['b']}: {d['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] "
          f"(normal [{d['normal_95_ci'][0]:+.3f}, {d['normal_95_ci'][1]:+.3f}]; se "
          f"{d['standard_error']:.3f} paired vs {result['unpaired_standard_error']:.3f} "
          f"unpaired) over "
          f"{result['common_deals']}/{result['deals']} common deals; excluded "
          f"{len(result['excluded']['reasons'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
