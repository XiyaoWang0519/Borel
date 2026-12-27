"""From the repository root, run history.py --root .work on trusted local receipts.

No training or rollout. The historical JSONs have no individual deal scores:
check their arithmetic and gate logic, preserve their reported bootstrap limits.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import NormalDist
import subprocess

DATA = Path(__file__).resolve().parents[2]
SOURCE = "33c51c8aef0355451db36087dadc04cdca93536f"


def read(path: Path) -> dict | list:
    return json.loads(path.read_text())


def counters(run: Path) -> tuple:
    cfg = read(run / "config.json")
    first, last, available = {}, {}, set()
    with (run / "metrics.jsonl").open() as lines:
        for update, row in enumerate(map(json.loads, lines), 1):
            assert row["updates"] == update and row["resumes"] == 0
            for key, value in row.items():
                if not key.startswith("league/") or not key.endswith("/games"):
                    continue
                entry = key[7:-6]
                if entry.startswith("snapshot@"):
                    available.add(entry)
                if not value:
                    continue
                wins = value * row[key[:-6] + "/learner_win_rate"]
                assert abs(wins - round(wins)) < 1e-6
                point = [update, int(value), round(wins)]
                first.setdefault(entry, point)
                if entry in last:
                    assert point[1] >= last[entry][1] and point[2] >= last[entry][2]
                last[entry] = point
    fields = ("actor_processes", "fast_rollout", "num_threads", "torch_threads")
    summary = {k: cfg[k] for k in fields}
    summary.update({k: row[k] for k in ("matches", "updates", "decisions")})
    summary["elapsed_seconds"] = round(row["elapsed_seconds"], 3)
    if available:
        summary["snapshot_temperature_pairs"] = len(available)
        summary["pairs_with_games_visible"] = len(available.intersection(last))
    return summary, first, last


def g3(work: Path, counts: dict) -> dict:
    historical = read(DATA / "stage-b-league-2026-09-23/stage-b-league.json")
    suite = read(DATA / "stage-b-league-2026-09-23/stage-b-g3-suite.json")
    assert historical == read(work / "evaluation.json") and suite == read(work / "g3_suite.json")
    h = historical["headline"]
    direct = h["league_vs_frozen"]
    assert direct == historical["round_robin"]["league|frozen"]
    m = direct["match"]
    n, p = m["matches"], m["wins"] / m["matches"]
    z = NormalDist().inv_cdf(.975)
    center = (n * p + z**2 / 2) / (n + z**2)
    half = z * math.sqrt(n * p * (1 - p) + z**2 / 4) / (n + z**2)
    assert all(math.isclose(a, b) for a, b in zip(m["wilson_95_ci"], (center-half, center+half)))
    # An integer net gain in each leg fixes each unrounded mean uniquely at n=4000.
    denominator = 2 * suite["deals"]
    assert denominator < 10000
    rows = {}
    for bot, item in suite["suite"].items():
        sums = [round(item[k] * denominator) for k in ("league", "frozen")]
        diff = (sums[0] - sums[1]) / denominator
        for key, x in zip(("league", "frozen", "diff"), (sums[0]/denominator, sums[1]/denominator, diff)):
            assert abs(item[key] - x) <= .000050001
        assert item["not_worse"] == (item["ci"][1] >= 0)
        rows[bot] = dict(training_matches=counts[bot], inferred_leg_totals=sums,
                         difference=diff, reported_ci95=item["ci"])
    numerical = all(row["reported_ci95"][1] >= 0 for row in rows.values())
    assert numerical == suite["pass_suite"]
    cross = read(DATA / "stage-b-league-2026-09-23/stage-b-crossplay-b8-league.json")
    mean = "mean_net_levels_per_round"
    synergy = {}
    for name, partner in cross["partners"].items():
        label = {"latest.pt": "frozen", "ppo-a.pt": "ppo-a"}.get(Path(name).name, name)
        synergy[label] = round(partner["X+P"][mean] -
                               (partner["P+P"][mean] + cross["self_pair"][mean]) / 2, 6)
    return dict(original_m1_difference=round(h["league_vs_m1"]["mean"] - h["frozen_vs_m1"]["mean"], 6),
                direct=dict(seed=historical["seed"], **{k: direct[k] for k in ("mean", "ci", "deals", "match")}),
                suite_seed=suite["seed"], deals_per_opponent=suite["deals"], suite=rows,
                training_matches=sum(x["training_matches"] for x in rows.values()),
                numerical_clauses=direct["ci"][0] > 0 and numerical,
                valid_holdout=all(x["training_matches"] == 0 for x in rows.values()),
                partner_minus_midpoint_descriptive_only=synergy)


def gain_difference(report: dict) -> dict:
    gains = {}
    for arm, pair in report["arms"].items():
        gains[arm] = pair["exploiter_vs_target"]["mean"] - pair["start_vs_target"]["mean"]
        assert math.isclose(gains[arm], pair["gain"]["mean"])
    diff = report["g4"]["comparisons"]["main"]["gain_difference"]
    assert math.isclose(gains["main"] - gains["control"], diff["mean"])
    return dict(seed=report["seed"], deals=report["deals"], **diff)


def main(root: Path) -> dict:
    b8, b11 = root / "runpod-b8", root / "runpod-b11"
    runs = b8 / "results/runs"
    league, _, last = counters(runs / "league/run")
    frozen, _, _ = counters(runs / "frozen/run")
    config = json.loads(subprocess.check_output(
        ["git", "show", f"{SOURCE}:train/configs/league-b8.json"]))
    base = {e.get("name", e["spec"]) for e in config["entries"]}
    fixed = {k: v[1] for k, v in last.items() if not k.startswith("snapshot@")}
    assert fixed.keys() == base
    assert read(runs / "league/run/config.json")["opponent"] == "league:train/configs/league-b8.json"
    assert read(runs / "frozen/run/config.json")["opponent"] == "frozen"
    versions = Counter()
    for name, (_, games, _) in last.items():
        if name.startswith("snapshot@"):
            versions[int(name.split("@")[1].split("/")[0])] += games
    # In-process PPO credits every completed match to one entry. Retired entries
    # disappear from stats, but the fixed entries and overall count persist.
    assert league["actor_processes"] == 0
    residual = league["matches"] - sum(fixed.values())
    assert residual >= sum(versions.values())
    snapshots = dict(versions_visible=len(versions), max_version=max(versions),
                     visible_matches_min=sum(versions.values()),
                     from_u3000_min=sum(v for u, v in versions.items() if u >= 3000),
                     inferred_matches_by_subtraction=residual)
    bench = {}
    for rec in read(runs / "bench.json"):
        speed = rec["num_envs"] * rec["rollout_steps"] * rec["updates"] / rec["wall_seconds"]
        assert math.isclose(speed, rec["decisions_per_second"])
        bench[rec["actor_processes"]] = dict(
            updates=rec["updates"], snapshots=rec["league"]["snapshots"], fast_rollout=rec["fast_rollout"],
            wall_seconds=round(rec["wall_seconds"], 6), decisions_per_second=round(speed, 3))
    jobs, imports = {}, {}
    for name in ("main", "control", "exploiter", "eval-main", "eval-control"):
        jobs[name], first, last = counters(b11 / "results/runs" / name / "run")
        for key, point in last.items():
            if key.startswith("import:"):
                assert name == "main"
                imports[key] = dict(first=first[key], last=point, last_win_rate=round(point[2]/point[1], 8))
    curve = {u: gain_difference(read(b11 / f"curve/update-{u}.json")) for u in (500, 1000)}
    curve[1500] = gain_difference(read(DATA / "stage-b-live-exploiter-2026-09-23/stage-b-live-exploiter-g5.json"))
    duel = read(DATA / "stage-b-live-exploiter-2026-09-23/stage-b-live-exploiter-h2h.json")
    guard = duel["pairs"]["main vs control"]
    return dict(bootstrap_intervals="reported, no per-deal archive in these files",
                b8=dict(source=SOURCE, league=league, frozen=frozen, fixed_entries=fixed,
                        snapshots=snapshots, g3=g3(b8, fixed), bench_actor_processes=bench),
                b11=dict(source=(b11 / "source-commit.txt").read_text().strip(), jobs=jobs,
                         import_columns=["update", "completed_matches", "learner_wins"],
                         imports=imports, gain_difference=curve,
                         guard=dict(seed=duel["seed"], deals=guard["deals"], **guard["duplicate"]),
                         primary_met=curve[1500]["ci95"][1] < 0,
                         guard_met=guard["duplicate"]["ci95"][1] >= 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2, allow_nan=False))
