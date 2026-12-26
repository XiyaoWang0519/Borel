"""Replay the Dec 6 stage-0 gates using only the versioned validation summaries."""
import hashlib
from itertools import product
import json
from pathlib import Path


STAGE = "bb5b74be2285dccc848bb2f24221230823694ac5047cbdee7e1d7bb685de6850"
SUMMARY = (Path(__file__).resolve().parents[2] /
           "counterfactual-rollout-plan-2026-12-06/stage0-u6448-35k.json")
PLANNED = {
    "pg": set(product((3e-5, 1e-4), (0.05, 0.2))),
    "neurd": set(product((1e-5, 3e-5), (0.1, 0.5))),
}


def replay(arms: list, max_kl: float, min_entropy: float) -> dict:
    # stage0_cf.run_arm falls back to the base with score 0 for an empty arm.
    # Among arms it keeps the first maximum, including those fallbacks.
    winners = []
    passed = []
    for arm in arms:
        rows = [e for e in arm["epochs"] if e["val"]["kl"] < max_kl
                and e["val"]["entropy"] > min_entropy]
        passed.append([e["epoch"] for e in rows])
        best = max(rows, key=lambda e: e["val"]["dv_cf"][0], default=None)
        selected = dict(lr=arm["lr"], beta=arm["beta"], best_epoch=0, val_dv_cf=0.0)
        if best:
            selected.update(best_epoch=best["epoch"], val_dv_cf=best["val"]["dv_cf"][0])
        winners.append((selected, best))
    selected, best = max(winners, key=lambda x: x[0]["val_dv_cf"])
    result = {"kl_lt": max_kl, "passing_epochs_by_arm": passed,
              "passed": sum(map(len, passed)), "selected": selected, "fallback": best is None}
    if best:
        val = best["val"]
        result["validation"] = {k: val[k] for k in (
            "n", "kl", "entropy", "dv_cf", "dv_greedy", "top4_mass", "flip_rate")}
        result["validation"]["confidence_ge_0.9"] = val["by_conf"][">=0.90"]
    return result


def main() -> None:
    data = json.loads(SUMMARY.read_bytes())
    floor = 0.30 * data["base_val"]["entropy"]
    c = data["collection"]
    result = {
        "summary_sha256": hashlib.sha256(SUMMARY.read_bytes()).hexdigest(),
        "actual_deals_positions_per_deal": [c["num_deals"], c["positions_per_deal"]],
        "planned_deals_positions_per_deal": [6000, 6],
        "first_branch_return_matches": round(c["total_positions"] * c["parity_rate"]),
        "total_positions": c["total_positions"], "entropy_gt": floor,
    }
    for mode, planned in PLANNED.items():
        arms = [a for a in data["arms"] if a["mode"] == mode]
        actual = [(a["lr"], a["beta"]) for a in arms]
        overlap = [a for a, pair in zip(arms, actual) if pair in planned]
        wide = replay(arms, 0.25, floor)
        # Check every recorded arm winner before reading the held-out results.
        for a in arms:
            selected = replay([a], 0.25, floor)["selected"]
            assert a["best_epoch"] == selected["best_epoch"]
            assert a["best_val_dv_cf"] == selected["val_dv_cf"]
        assert wide["selected"] == data["heldout_test"][mode]["selected"]
        strict = replay(arms, 0.15, floor)
        if mode == "pg":
            eligible = [
                e["val"]["dv_greedy"]
                for a, passed in zip(arms, strict["passing_epochs_by_arm"], strict=True)
                for e in a["epochs"] if e["epoch"] in passed
            ]
            strict["eligible_greedy_ci95"] = eligible
        result[mode] = {
            "actual_lr_beta": actual, "planned_but_missing": sorted(planned.difference(actual)),
            "intersection": sorted(planned.intersection(actual)),
            "as_run": wide, "change_kl_only": strict,
            "intersection_only_kl_0.15": replay(overlap, 0.15, floor),
        }
    # The summary has no per-deal scores. These intervals are original, not resampled here.
    t = data["heldout_test"]["pg"]["test"]
    result["archived_pg_as_run_only"] = {
        "heldout": {k: t[k] for k in ("n", "dv_cf", "dv_greedy", "top4_mass", "flip_rate")},
        "confidence_ge_0.9": t["by_conf"][">=0.90"],
        "duplicate": {k: data["h2h"][0][k] for k in ("matchup", "deals", "levels_per_round")},
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
