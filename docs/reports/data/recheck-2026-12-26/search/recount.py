"""Recount pilot JSONL and published 055 numbers with NumPy alone.

For new games run prior.py and round_only.py separately with --root pointing
at the archived .work directory, saving stdout as prior.jsonl and round.jsonl.
Pass --inputs to read those files from a separate directory.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re

import numpy as np

HERE = Path(__file__).resolve().parent


def delta(values, limit, stratify=False):
    """Paired resampling within sign if balanced. Never report a zero-width CI."""
    x = np.asarray(values, float)
    assert len(x) and abs(x).max() <= limit
    rng = np.random.default_rng(20261226)
    groups = [x[::2], x[1::2]] if stratify else [x]
    assert len({len(g) for g in groups}) == 1
    means = sum(rng.choice(g, (50000, len(g))).mean(1) for g in groups) / len(groups)
    lo, hi = np.quantile(means, [.025, .975])
    # A second, conservative bound for sparse effects, conditional on calibration.
    h = limit * math.sqrt(2 * math.log(40) / len(x))
    pos, neg = int(sum(x > 0)), int(sum(x < 0))
    tails = sum(math.comb(pos + neg, j) for j in range(min(pos, neg) + 1))
    return dict(mean=float(x.mean()), positive=pos, negative=neg,
                two_sided_sign_p=None if stratify else min(1., 2 * tails / 2**(pos + neg)),
                bootstrap95=[float(lo), float(hi)] if lo < hi else None,
                hoeffding95=[round(max(-limit, float(x.mean()) - h), 5),
                             round(min(limit, float(x.mean()) + h), 5)])


def prior(data):
    meta, *rows = data
    assert [r["index"] for r in rows] == list(range(len(rows)))
    common = {k: sum(r["common"][k] for r in rows) for k in rows[0]["common"]}
    assert common["prior_05"] <= common["mean_05"] <= common["mean_0"] <= common["roots"]
    scores, tracks = {}, {}
    for arm in rows[0]["team0_by_leg"]:
        scores[arm] = np.array([(r["team0_by_leg"][arm][0] - r["team0_by_leg"][arm][1]) / 2
                                for r in rows])
        tracks[arm] = np.sum([r["triggers_overrides"][arm] for r in rows], axis=0).tolist()
    contrasts = {k + "_minus_plain": delta(v, 3) for k, v in scores.items()}
    for first, second in [("mean_05", "prior_05"), ("mean_0", "mean_05")]:
        contrasts[first + "_minus_" + second] = delta(scores[first] - scores[second], 6)
    p = meta["config"]["prior_blueprint"]
    return dict(new_duplicate_deals=len(rows), seed=meta["seed"],
                design="Rebuilt avg4 vs plain avg4, both seats. All roots completed 32 worlds. "
                       "Batch 128 with a 120 s cap replaces batch 8 and 10 s. No DanLM games.",
                distinction="prior_05 and prior_0 agree by construction and were checked per root. "
                            "mean_05 removes the prior, mean_0 also removes the 0.5 margin.",
                caveat="New games. Historical summary reported no negative prior_05 results. "
                       "Old search traces unavailable.",
                archived_spot_check="prior.py --check-deal 11 reproduced both leg scores and "
                                    "trigger/override counts in all three standard duplicate runs.",
                negative_prior_deal_indices=np.flatnonzero(scores["prior_05"] < 0).tolist(),
                prior_gap_must_exceed_by_candidate_count={
                    k: math.log((k - 1) * p / (1 - p)) * meta["config"]["kl_temperature"]
                    for k in range(2, meta["config"]["max_actions"] + 1)},
                same_plain_roots_and_overrides=common, on_policy_triggers_overrides=tracks,
                levels_per_round=contrasts)


def habit(data):
    meta, *rows = data
    out = dict(design="Two prefix rounds, then third-round play by u2623. Only one search per arm "
                      "at the first nontrivial team turn with min hand <= 10. Top 4, "
                      f"{meta['worlds']} worlds, "
                      "both style signs, margin 0.02. No posterior-gap filter or seat swap.",
               visibility="Both arms keep public match state and their own hand. The current arm "
                          "resets all public events and style counts before third-round exchanges. "
                          "Candidates, rollouts and decisions use only that arm's stream.",
               weights="Separate 4 calibration games per style, two rounds each. Laplace-smoothed "
                       "frequencies for all public opponent plays including forced passes. "
                       "Independence approximation, no use of actual opponent legal sets or true "
                       "sign at decision time. No validation of posterior accuracy.",
               scope="New, reduced pilot. Each pair starts at the same third-round state. "
                     "Differences include greedy decisions before and after the search. "
                     "The two styles share seeds. No claim about the value of full-round search.")
    for axis in meta["styles"]:
        group = [r for r in rows if r["axis"] == axis and "index" in r]
        assert [(r["index"], r["sign"]) for r in group] == [
            (i, (-1, 1)[i % 2]) for i in range(len(group))]
        changes = {k: [r["full"][k] - r["current"][k] for r in group] for k in ("win", "ret")}
        out[axis] = dict(new_pairs=len(group), divergent=sum(r["diverged"] for r in group),
                         searched={k: sum(r[k]["root"] is not None for r in group)
                                   for k in ("full", "current")},
                         full_minus_current_win_pp=delta(np.array(changes["win"]) * 100, 100, True),
                         full_minus_current_return=delta(changes["ret"], 6, True))
    return out


def historical_deals(count):
    """Deal identity tuple in the generation order of 9d231ce eval/danlm/arena.py:454."""
    rng = random.Random(20260929)
    for _ in range(count):
        deck = [card for card in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = tuple(tuple(sorted(deck[i:i+27])) for i in range(0, 108, 27))
        level = rng.randrange(13)
        if rng.random() < .5:
            order = list(range(4))
            rng.shuffle(order)
            yield hands, level, tuple(order), None
        else:
            yield hands, level, (), rng.randrange(4)


def published():
    report = HERE.parents[2] / "strength-summary-2026-10-04.md"
    lines = report.read_text().splitlines()
    select = [line.split("|") for line in lines if line.startswith("| ") and " | +" in line
              and re.search(r"\| (199|200|300|799) \|", line) and "M |" in line]
    select = [cols for cols in select if cols[3].strip() != "200" or "u43276" not in cols[1]]
    assert len(select) == 9
    steps = np.array([int(re.search(r"u(\d+)", cols[1])[1]) for cols in select]) * 65536 / 1e9
    gain, lo, hi = np.array([[float(x) for x in re.findall(r"\+([\d.]+)", cols[6])]
                             for cols in select]).T
    se = (hi - lo) / 3.92
    w = 1 / se**2
    pooled = float(np.average(gain, weights=w))
    center = steps - np.average(steps, weights=w)
    slope_weights = w * center / (w @ center**2)
    a, b = list(historical_deals(200)), list(historical_deals(800))
    assert a == b[:200]
    old, new = (next(line for line in lines if line.startswith(f"| u{step} "))
                for step in (2623, 73780))
    rate = (float(new.split("|")[3]) - float(old.split("|")[3])) / ((73780 - 2623) * 65536 / 1e8)
    return dict(new_games=0, reported_budget_fraction=157 / 12003,
                reported_first_to_last_levels_per_100M=rate, documented_seed=20260929,
                generated_common_deals=len(set(a) & set(b)), actual_overlap=None,
                caution="The common-deal count assumes the documented seed. "
                        "The nine-point fit uses rounded marginal intervals. The correlation "
                        "bound is a sensitivity calculation, not a measured interval.",
                marginal_95_normal_approx_independent_errors=dict(
                    n=len(select), mean=pooled, half_width=1.96 / math.sqrt(w.sum()),
                    chi_squared=float(w @ (gain - pooled)**2), slope_per_billion=float(slope_weights @ gain),
                    slope_half_width=1.96 * float(np.linalg.norm(slope_weights * se))),
                slope_half_width_upper_bound_arbitrary_correlation_given_same_SEs=(
                    1.96 * float(np.abs(slope_weights) @ se)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE)
    args = parser.parse_args()
    result = dict(archived_pilot_source="db24f42 evaluation modules, CPU, prebuilt extension SHA256 "
                         "af419ba4e64d567aedb0edd67d9054a3ba00acbef7f02bcde1748c22f3299a99",
                  intervals="Paired percentile bootstrap, 50000 draws, by deal for 174 and by match "
                            "within sign for 123. Null for degenerate intervals. Sparse nonzero "
                            "effects can make bootstrap intervals optimistic. Hoeffding intervals "
                            "use bounded independent units, conditional on fixed calibration. "
                            "Sign tests omit ties. All intervals are marginal.",
                  missing="No per-action logs for 174, original 700 pairs per style for 123, "
                          "or paired search outcomes for the 055 checkpoints available here.")
    result["055_published_arithmetic_and_deal_generator_only"] = published()
    # search-avg4-residual-2026-10-20.md lists every nonzero paired difference.
    nonzero = [.5, .5, 1., 1.5]
    result["174_published_arithmetic_only"] = dict(
        deals=200, nonzero=nonzero, mean=sum(nonzero) / 200, two_sided_sign_p=2 / 2**len(nonzero))
    for key, file, fn in [("174_035", "prior.jsonl", prior), ("123", "round.jsonl", habit)]:
        rows = [json.loads(line) for line in (args.inputs / file).read_text().splitlines()]
        result[key] = fn(rows)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
