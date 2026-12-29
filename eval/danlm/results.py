"""Duplicate round evidence shared by both referees, shards and paired comparisons."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from eval.pair_stats import bootstrap_interval, duplicate_return


def collect_chunks(chunks: Iterable[tuple[dict, list[dict]]]) -> tuple[dict, list[dict]]:
    """Use the identity of the policy that played each chunk, without loading it again."""
    identity = None
    records = []
    for policy, rows in chunks:
        if identity is not None and policy != identity:
            raise ValueError("evaluation workers used different policies or runtimes")
        identity = policy
        records.extend(rows)
    if identity is None:
        raise ValueError("no evaluation chunks")
    return identity, records


def danlm_cache_enabled(report: dict) -> bool:
    """Earlier reports always evaluated the complete opponent prefix."""
    evaluator = report.get("evaluator")
    cache = evaluator.get("danlm_cache", False) if isinstance(evaluator, dict) else False
    if type(cache) is not bool:
        raise ValueError("invalid DanLM cache setting")
    return cache


def checked_rows(report: dict) -> list[dict]:
    """Require a complete local deal index. Cross-check scores with both recorded legs."""
    rows, count = report["per_deal"], report["deals"]
    if type(count) is not int or count < 1 or len(rows) != count:
        raise ValueError("expected one row per deal")
    ordered = sorted(rows, key=lambda row: row["deal"])
    has_order = None
    evaluator = report.get("evaluator")
    recorded = evaluator.get("record_actions", False) if isinstance(evaluator, dict) else False
    if type(recorded) is not bool:
        raise ValueError("invalid action recording setting")
    for i, row in enumerate(ordered):
        if type(row["deal"]) is not int or row["deal"] != i:
            raise ValueError("missing, duplicate or out-of-range deal index")
        legs = row["legs"]
        if len(legs) != 2:
            raise ValueError(f"deal {i} needs two legs")
        ok = all(leg["status"] == "ok" for leg in legs)
        for seat, leg in enumerate(legs):
            if recorded != ("action_indices" in leg):
                raise ValueError(f"inconsistent action recording for deal {i}")
            if recorded:
                indices = leg["action_indices"]
                if (not isinstance(indices, list) or not indices or type(leg.get("decisions")) is not int
                        or len(indices) != leg["decisions"]
                        or any(type(index) is not int or index < 0 for index in indices)):
                    raise ValueError(f"invalid action indices for deal {i}")
            if leg["status"] == "ok":
                # Independent deals have no owner, so even at A a win is worth 1 to 3 levels.
                reward = leg["reward"]
                if (type(reward) is not int or not 1 <= abs(reward) <= 3
                        or leg["round_win"] is not (reward > 0)):
                    raise ValueError(f"invalid leg result for deal {i}")
                if has_order is None:
                    has_order = "finish_order" in leg
                if has_order != ("finish_order" in leg):
                    raise ValueError("mixed duplicate finishing order records")
                if has_order:
                    _check_order(leg, seat)
            elif leg["status"] != "mirror_failed" or leg["reward"] is not None or leg["round_win"] is not None:
                raise ValueError(f"invalid failed leg for deal {i}")
        score = sum(leg["reward"] for leg in legs) / 2 if ok else None
        wins = sum(leg["round_win"] for leg in legs) if ok else None
        if row["scored"] is not ok or row["score"] != score or row["round_wins"] != wins:
            raise ValueError(f"deal {i} score disagrees with its legs")
    return ordered


def _check_order(leg: dict, team_seat: int) -> None:
    net = duplicate_return(leg["finish_order"])
    if leg["reward"] != (net if team_seat == 0 else -net):
        raise ValueError("duplicate reward disagrees with finishing order")


def _leg_record(record: dict, team_seat: int, include_order: bool) -> dict:
    ok = record["status"] == "ok"
    leg = {"status": record["status"],
           "reward": record["rewards"][team_seat] if ok else None,
           "round_win": record["finish_order"][0] % 2 == team_seat if ok else None,
           "decisions": record["decisions"], "failure": record.get("failure"),
           "divergences": dict(sorted(record["divergences"]["counts"].items()))}
    if ok and include_order:
        leg["finish_order"] = list(record["finish_order"])
        _check_order(leg, team_seat)
    for key in ("danlm_declared_wild", "action_indices"):
        if key in record:
            leg[key] = record[key]
    return leg


def score_duplicate(records: list[dict], deals: int, seed: int,
                    bootstrap_samples: int = 2000, *, include_order: bool = False) -> dict:
    """Scores and per-deal records of ``deals`` duplicate deals from their leg records.

    Leg ``a`` seats our team at 0/2 and leg ``b`` at 1/3. A deal is scored only
    when both legs completed; an excluded deal keeps its legs and failures.
    Only gd supplies a complete order with ownerless level scoring for every win.
    """
    by_id = {r["id"]: r for r in records}
    if deals < 1 or len(by_id) != len(records) or set(by_id) != {
            f"deal-{i}/{leg}" for i in range(deals) for leg in ("a", "b")}:
        raise ValueError("expected exactly two distinct legs per deal")
    per_deal = []
    for i in range(deals):
        a, b = by_id[f"deal-{i}/a"], by_id[f"deal-{i}/b"]
        legs = [_leg_record(a, 0, include_order), _leg_record(b, 1, include_order)]
        ok = all(leg["status"] == "ok" for leg in legs)
        score = (legs[0]["reward"] + legs[1]["reward"]) / 2 if ok else None
        per_deal.append({"deal": i, "tribute": a["tribute"], "scored": ok, "score": score,
                         "round_wins": sum(leg["round_win"] for leg in legs) if ok else None,
                         "legs": legs})
    return summarize(per_deal, seed, bootstrap_samples)


def summarize(per_deal: list[dict], seed: int, bootstrap_samples: int) -> dict:
    """One scoring path for newly played rounds and validated shard rows."""
    deals = len(per_deal)
    scored, wins = [], 0
    per_deal_tribute: dict[str, list[float]] = {}
    reasons: dict[str, int] = {}
    for row in per_deal:
        if not row["scored"]:
            for leg in row["legs"]:
                if leg["status"] != "ok":
                    kind = (leg["failure"] or {}).get("kind", "unrecorded")
                    reasons[kind] = reasons.get(kind, 0) + 1
            continue
        score = row["score"]
        scored.append(score)
        per_deal_tribute.setdefault(row["tribute"], []).append(score)
        wins += row["round_wins"]
    legs_scored = 2 * len(scored)
    return {"scored_deals": len(scored),
            "excluded_deals_mirror_failed": deals - len(scored),
            "excluded_deal_ids": [d["deal"] for d in per_deal if not d["scored"]],
            "failed_legs_by_kind": dict(sorted(reasons.items())),
            "levels_per_round": float(np.mean(scored)) if scored else None,
            "levels_per_round_ci95": list(bootstrap_interval(scored, seed, bootstrap_samples))
            if len(scored) > 1 else None,
            "round_win_rate": wins / legs_scored if legs_scored else None,
            "round_legs": legs_scored,
            "by_tribute": {k: {"deals": len(v), "levels_per_round": float(np.mean(v))}
                           for k, v in per_deal_tribute.items()},
            "per_deal": per_deal}
