"""Build anonymous paired counts and level sums from read-only historical receipts."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from holdout import CUTS, NEW, OLD, cuts

TAGS = ("old-u195450", "large-u35588", "new-u7316")
PREFIXES = ("large-selfplay", "large-vsdanlm", "old-selfplay")
CONTRASTS = ("B-A", "B-M", "M-A")


def theorem(root: Path) -> np.ndarray:
    kit = root / "theorem-progress-2026-12-16"
    with gzip.open(kit / "theorem-55428.json.gz") as f:
        ref = json.load(f)["per_deal"]
    rows = np.zeros((1008, 2 * len(CUTS)), dtype=int)
    for part, ids in (("attr", range(432)), ("conf", range(432, 1008))):
        for path in sorted(kit.glob(part + "-*.jsonl.gz")):
            base, branches = {}, {}
            with gzip.open(path) as f:
                for r in map(json.loads, f):
                    key = (r["deal"], r["leg"])
                    if r["kind"] == "base":
                        assert (*key, r["actor"]) not in base
                        base[*key, r["actor"]] = r
                    else:
                        assert (*key, r["k"], r.get("side")) not in branches
                        branches[*key, r["k"], r.get("side")] = r["reward"]
            start = int(path.name[5:9])
            assert start in ids and start % 24 == 0
            for i in range(start, start + 24):
                for leg in (0, 1):
                    g = base.pop((i, leg, NEW))
                    assert g["reward"] == ref[i]["legs"][leg]["reward"]
                    flags = {d["k"]: np.array(cuts(d, g["level"]), int) for d in g["decisions"]}
                    if part == "attr":
                        # Successive branch scores telescope from old to new.
                        ks = g["diverge"][OLD]
                        y = [base.pop((i, leg, OLD))["reward"]]
                        y.extend(branches.pop((i, leg, k, None)) for k in ks[:-1])
                        delta = np.diff(y + [g["reward"]]) if ks else []
                    else:
                        ks = g["sel"]
                        assert ks == [k for k, mask in flags.items() if mask.any()]
                        delta = [branches.pop((i, leg, k, 1)) - branches.pop((i, leg, k, 0)) for k in ks]
                    for k, diff in zip(ks, delta, strict=True):
                        rows[i, :3] += flags[k]
                        rows[i, 3:] += flags[k] * diff
            assert not base and not branches
        assert len(list(kit.glob(part + "-*.jsonl.gz"))) * 24 == len(ids)
    return rows


def replay(root: Path) -> dict:
    kit = root / "game-reading-2026-11-29"
    result = defaultdict(lambda: np.zeros((1000, 2), dtype=int))
    for group, files in (("main", TAGS), ("mirror", ("rev-" + t for t in TAGS[::2])),
                         ("target", ("custom",))):
        audit = Counter()
        for name in files:
            jobs = json.loads((kit / f"replay-{name}.json").read_text())
            for r in jobs:
                if r["kind"] is None:
                    assert r["reward"] == r["base"] and r["status"] == "ok"
                    continue
                audit[r["status"], r["applied"]] += 1
                if r["status"] != "ok" or r["applied"] not in ("exact", "suits"):
                    continue
                gain = r["reward"] - r["base"]
                names = ["all"]
                if group == "target":
                    names.append(r["test"])
                else:
                    if group == "mirror":
                        a, b = r["danlm"], r["ours"]
                        gain = -gain
                    else:
                        a, b = r["mine"], r["theirs"]
                        if r["gap"] >= 0.8:
                            names.append("gap08")
                    if r["sit"] == "lead":
                        names.append("lead_late" if r["n"] > 50 else "lead_early")
                    elif r["sit"] == "follow-opp":
                        names.append(a + "_" + b)
                        if group == "main" and (a, b) == ("pass", "play") and r["hand"] <= 10:
                            names.append("pass_play_short")
                    elif a == "pass":
                        names.append("partner_over")
                    elif b == "pass":
                        names.append("partner_pass")
                for key in names:
                    result[f"{group}_{key}"][r["deal"]] += (gain, 1)
        result[group + "_audit"] = np.array([audit.total(), audit["ok", "missing"],
                                              audit["mirror_failed", "exact"]])
    return result


def finish(root: Path) -> np.ndarray:
    values = np.full((384, 3, 2), np.nan)
    with gzip.open(root / "checkpoint-game-review-2026-11-29/independent.jsonl.gz") as f:
        for r in map(json.loads, f):
            t = r["test"]
            if r["status"] == "ok" and (not t or t["status"] == "ok"):
                m = ("old", "large", "new").index(r["model"])
                values[r["deal"], m, r["side"]] = t["score"] - r["score"] if t else 0
    assert np.array_equal(np.isfinite(values).all(2).sum(0), [382, 384, 383])
    return values.mean(axis=2)


def relay(root: Path) -> np.ndarray:
    modes = ("OO", "DD", "OD_ten", "DO_ten", "OD_half", "DO_half")
    paired, seen = {}, set()
    for path in sorted((root / "relay-eval-2026-11-27").glob("raw-*.jsonl")):
        with path.open() as f:
            for r in map(json.loads, f):
                assert r["deal_sha"] not in seen
                seen.add(r["deal_sha"])
                legs = [[x["modes"][m]["leg"] for m in modes] for x in r["legs"]]
                if all(v["status"] == "ok" for leg in legs for v in leg):
                    paired[r["deal"]] = np.mean([[v["reward"] for v in leg] for leg in legs], 0)
    assert len(seen) == 4064 and len(paired) == 3981
    return np.array([paired[i] for i in sorted(paired)])


def history(root: Path, name: str) -> np.ndarray:
    """Match-cluster totals. Different contrasts have different complete deals."""
    groups = defaultdict(lambda: defaultdict(dict))
    path = root / "eval-history-prefix-2026-11-27/results" / (name + ".jsonl")
    with path.open() as f:
        for r in map(json.loads, f):
            key, arm, seat = r["id"].split("/")
            if r["status"] == "ok":
                groups[key][arm][seat] = r["reward"]
    n = 1 if name.endswith("vsdanlm") else 2
    matches = defaultdict(lambda: np.zeros((3, 2)))
    for key, arms in groups.items():
        for i, (a, _, b) in enumerate(CONTRASTS):
            if len(arms[a]) == n and arms[a].keys() == arms[b].keys():
                diff = sum(arms[a][s] - arms[b][s] for s in arms[a]) / n
                matches[key.split("-r")[0]][i] += (diff, 1)
    return np.array([matches[k] for k in sorted(matches)])


def compare(root: Path, first: str, second: str) -> np.ndarray:
    a, b = (json.loads((root / path).read_text()) for path in (first, second))
    for key in ("deal_set_sha256", "danlm", "source_sha256", "seed", "tribute_fraction"):
        assert a[key] == b[key]
    diffs = []
    for i, (x, y) in enumerate(zip(a["per_deal"], b["per_deal"], strict=True)):
        assert i == x["deal"] == y["deal"]
        if x["scored"] and y["scored"]:
            for leg in (x, y):
                assert leg["score"] == sum(z["reward"] for z in leg["legs"]) / 2
            diffs.append(x["score"] - y["score"])
    return np.array(diffs)


def endgame(root: Path) -> np.ndarray:
    def scores(mode):
        path = root / f"endgame-exact-2026-11-30/loop-new-u7316-{mode}.json"
        pairs = {(r["deal"], r["seating"]): r["reward"]
                 for r in json.loads(path.read_text()) if r["status"] == "ok"}
        return np.array([(pairs[i, "a"] + pairs[i, "b"]) / 2 for i in range(1000)])
    return scores("both") - 2 * scores("two") + scores("plain")


def recipe(root: Path) -> np.ndarray:
    kit = root / "history-recipe-kits"
    seeds = {}
    for spec in ("r1", "r2", "r3c", "r4"):
        r = json.loads((kit / f"spec-{spec}.json").read_text())
        for arm in r["arms"]:
            seeds[r["id"] + ":" + arm["name"]] = arm.get("seed", r["seed"])
    late = json.loads((kit / "pooled-after-r4.json").read_text())["windows"]["650-900"]["vs_b11"]
    a, b = (late[arm]["runs"] for arm in ("epochs2", "control"))
    shared = {seeds[k] for k in a}
    assert shared == {seeds[k] for k in b} and len(shared) == 3
    return np.array([[np.mean([v for k, v in arm.items() if seeds[k] == s])
                      for arm in (a, b)] for s in sorted(shared)])


def prediction(root: Path) -> np.ndarray:
    kit = root / "history-next-prediction-2026-11-14"
    # The collector sorts opponent, replicate, team, then threshold.
    for folder, start, end in (("filtered-history-2026-11-12", 0, 20), (kit.name, 40, 48)):
        rows = [r for f in (root / folder / "collection").glob("*/complete.json")
                for r in json.loads(f.read_text())["cells"] if start <= r["replicate"] < end]
        pairs = {(r["opponent"], r["replicate"], r["seed"]) for r in rows}
        assert len(rows) == len({(r["seed"], r["team"]) for r in rows}) == 2 * len(pairs)
        assert len(pairs) == len({r["seed"] for r in rows}) == (end - start) * 20
    missing = Counter((r["opponent"], r["replicate"], r["team"])
                      for r in json.loads((kit / "coverage.json").read_text())["missing_captures"])
    widths = [3 - missing[i, j, t] for i in range(20) for j in range(40, 48) for t in range(2)]
    with np.load(kit / "predictions.npz") as z:
        target = np.eye(11)[z["y"]]
        assert len(target) == sum(widths) == 957
        base, trial = (((z[k] - target) ** 2).sum(2) for k in ("base", "improved_large"))
    losses = np.add.reduceat(trial - base, np.cumsum([0] + widths[:-1]), axis=1) / widths
    return losses.reshape(3, 20, 8, 2).mean(3)


def habit(root: Path) -> np.ndarray:
    runs = []
    for name in ("oracle_u304", "round_u304"):
        batches = {}
        for path in (root / "habit-phase1-eval/out").glob(name + "_*.npz"):
            with np.load(path) as z:
                seed = json.loads(str(z["meta"]))["seed"]
                assert seed not in batches
                batches[seed] = [len(z["ret"]), z["ret"].sum(), z["gain"].sum()]
        assert set(batches) == {s + i for s in (600000, 700000) for i in range(10)}
        runs.append([batches[s] for s in sorted(batches)])
    return np.array(runs)


def levels(root: Path) -> np.ndarray:
    kit = root / "v1t-level2-2026-12-02"
    results = []
    for arm in ("level2", "randomlevel"):
        r = json.loads((kit / f"u8809-{arm}-2000.json").read_text())
        assert (r["seed"], r["deals"]) == (2026120201, 2000)
        assert (r["level"], r["tribute_fraction"]) == ((0, 0) if arm == "level2" else (None, .5))
        results.append(r["pair_scores"])
    assert np.array_equal(np.mean(results, 1), [.254, .23375])
    return np.array(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    pairs = dict(theorem=theorem(root), **replay(root), finish=finish(root), relay=relay(root),
                 endgame=endgame(root), **{name: history(root, name) for name in PREFIXES})
    for pool in ("filtered", "near"):
        pairs[pool] = compare(root, "main-curve-2026-11-08/u130076.json",
                              f"danlm-main-league-2026-11-04/league-{pool}.json")
    for step in (1984, 2994):
        pairs[f"summary_{step}"] = compare(
            root, "velocity-bplus-2026-12-07/eval/u1984/danlm-bplus-u1984-4000.json",
            f"velocity-routea-2026-12-06/eval/danlm-routea-u{step}-4000.json")
    pairs["main_late"] = compare(root, "danlm-u234993-2026-11-17/u234993.json",
                                "danlm-u195450-2026-11-12/u195450.json")
    np.savez_compressed(args.output, **pairs, recipe=recipe(root), prediction=prediction(root),
                        habit=habit(root), levels=levels(root))


if __name__ == "__main__":
    main()
