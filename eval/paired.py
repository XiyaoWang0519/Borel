"""Paired difference between two checkpoints scored on the same deal set.

    python -m eval.paired A.json B.json [--also A2.json B2.json] [--output diff.json]

Both inputs come from the same evaluator: ``eval.danlm.arena duplicate``
(with ``per_deal``), ``eval.lineage_eval`` or ``eval.ladder``. The deal
set, opponent and seed must match. Each score averages the two legs of a
pair. A ladder pair can contain two fresh deals. Subtract the scores pair
by pair, then resample whole pairs for the interval.
Deals excluded by either run (DanLM mirror failures) are reported
with their reasons, and a worst-case bound shows how far they could move the
difference had they been scored.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

from eval.danlm.results import checked_rows
from eval.pair_stats import bootstrap_interval, ladder_points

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


def deal_scores(report: dict) -> DealScores:
    """Per-deal scores of one evaluation report."""
    if report.get("mode") == "duplicate":
        if "per_deal" not in report:
            raise ValueError("arena output has no per_deal records; rerun with the current "
                             "eval.danlm.arena")
        identity: dict = {key: report.get(key) for key in
                          ("danlm", "danlm_weights_sha256", "engine_digest", "seed", "deals",
                           "tribute_fraction", "deal_set_sha256")}
        identity.update(referee=report.get("referee", "DanLM"),
                        wild_usage=report.get("wild_usage", "all"))
        # Older gd reports identified the entire evaluator but not the engine
        # separately. Two missing digests do not establish a shared referee.
        if identity["referee"] == "gd (house rules)" and not identity["engine_digest"]:
            if not report.get("source_sha256"):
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
    ladder = report.get("mode") == "ladder"
    if "duplicates" in report and (ladder or "baseline_sha256" in report):
        kind = "ladder" if ladder else "lineage_eval"
        common = ("engine_digest", "seed", "deals", "deal_set_sha256")
        if ladder:
            identity = {key: report[key] for key in
                        (*common, "partner", "opponents", "rules", "level", "tribute")}
            identity["pairing"] = report.get("pairing", "same_hands")
            if identity["pairing"] not in ("same_hands", "reverse_redeal"):
                raise ValueError("unknown ladder pairing")
            name = report["candidate"]["name"]
            fixed = list(identity["opponents"])
            if len(fixed) != 2 or not identity["engine_digest"]:
                raise ValueError("incomplete ladder opponent or referee identity")
            if identity["partner"] != "copy":
                fixed.append(identity["partner"])
            if any(not p["sha256"] and p["name"] not in ("random", "greedy") for p in fixed):
                raise ValueError("missing ladder partner or opponent weight digest")
        else:
            identity = {key: report.get(key) for key in
                        (*common, "baseline_sha256", "baseline_policy_id")}
            name = report["candidate"]
        pairs = report["duplicates"]["pair_scores"]
        results = report["duplicates"]["results"]
        if len(pairs) != report["deals"] or len(results) != report["deals"]:
            raise ValueError(f"{kind} output does not hold one score per deal")
        for value, result in zip(pairs, results):
            if ladder:
                for leg in (result["first"], result["swapped"]):
                    order = leg["order"]
                    team = order[0] % 2
                    gain = 4 - order.index((order[0] + 2) % 4)
                    net = gain if team == 0 else -gain
                    if (sorted(order) != [0, 1, 2, 3] or leg["winning_team"] != team
                            or leg["gain"] != gain or list(leg["seat_return"]) != [net, -net] * 2):
                        raise ValueError("ladder payoff disagrees with finishing order")
            first = result["first"]["seat_return"][0]
            swapped = result["swapped"]["seat_return"][0]
            if first not in range(-3, 4) or swapped not in range(-3, 4) or value != (first - swapped) / 2:
                raise ValueError(f"{kind} score disagrees with its legs")
        # Team A sits at seats 0/2 in the first leg and 1/3 in the swapped one.
        wins = {i: int(r["first"]["winning_team"] == 0) + int(r["swapped"]["winning_team"] == 1)
                for i, r in enumerate(results)}
        scores = {i: float(v) for i, v in enumerate(pairs)}
        points = dict(enumerate(ladder_points(pairs).tolist())) if ladder else {}
        return DealScores(kind, name, identity, int(report["deals"]), scores, wins, {}, points)
    raise ValueError("expected a duplicate, lineage_eval or ladder report")


def lineup_scores(reports: list[dict]) -> DealScores:
    """Average fixed lineups on each original pair before estimating uncertainty."""
    if len(reports) == 1:
        return deal_scores(reports[0])
    if not reports or any(r.get("mode") != "ladder" for r in reports):
        raise ValueError("--also requires ladder reports")
    player = reports[0]["candidate"]
    if not player["sha256"] and player["name"] not in ("random", "greedy"):
        raise ValueError("missing candidate weight digest")
    lineups = []
    runs = [deal_scores(r) for r in reports]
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


def compare(a: DealScores, b: DealScores, seed: int = 0, samples: int = 5000) -> dict:
    """A - B on the deals both scored, resampling whole deals."""
    if a.kind != b.kind:
        raise ValueError(f"cannot pair a {a.kind} report with a {b.kind} report")
    if not a.identity.get("deal_set_sha256") or not b.identity.get("deal_set_sha256"):
        raise ValueError("cannot verify the same deals without both deal set hashes")
    mismatched = {key: [a.identity.get(key), b.identity.get(key)] for key in a.identity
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--also", nargs=2, type=Path, action="append", default=[], metavar=("A", "B"),
                        help="equally weight another fixed ladder lineup on the same pairs")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=5000)
    args = parser.parse_args(argv)
    left, right = zip((args.a, args.b), *args.also)
    result = compare(lineup_scores([json.loads(p.read_text()) for p in left]),
                     lineup_scores([json.loads(p.read_text()) for p in right]), args.seed, args.samples)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    d = result["difference"]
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
