"""Offline recheck. Run with Python 3.12 and NumPy, no checkpoints or engine."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from extract import CONTRASTS, PREFIXES, TAGS
from holdout import CUTS, SEED

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
RNG_SEED = 20261226


def interval(point: float, draws: np.ndarray, tail: float = 0.025) -> list[float]:
    return np.round([point, *np.quantile(draws, [tail, 1 - tail])], 6).tolist()


def bootstrap(sums: np.ndarray, counts: np.ndarray | None = None,
              draws: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Each row is one independent unit, shared across all columns and both legs."""
    n = len(sums)
    assert n > 1 and draws % 200 == 0
    values = np.asarray(sums, float).reshape(n, -1)
    weights = np.ones((n, 1)) if counts is None else np.asarray(counts, float).reshape(n, -1)
    rng = np.random.default_rng(RNG_SEED)
    if values.shape[1] == 1 and counts is None:
        levels, times = np.unique(values, return_counts=True)
        if len(levels) < 64:
            freq = rng.multinomial(n, times / n, size=draws)
            return values.mean(0), (freq @ levels[:, None]) / n
    trials = []
    for _ in range(draws // 200):
        ids = rng.integers(n, size=(200, n))
        freq = np.bincount((ids + n * np.arange(200)[:, None]).ravel(),
                           minlength=200 * n).reshape(200, n).astype(float)
        trials.append((freq @ values) / (freq @ weights))
    return values.sum(0) / weights.sum(0), np.vstack(trials)


def table(names: list | tuple, values: np.ndarray, counts: np.ndarray | None = None,
          tail: float = 0.025) -> dict:
    means, draws = bootstrap(values, counts)
    return {k: interval(m, b, tail) for k, m, b in zip(names, means, draws.T, strict=True)}


def paired(diffs: np.ndarray) -> dict:
    diffs = diffs[np.isfinite(diffs)]
    return {"deals": len(diffs), **table(["levels"], diffs)}


def panels(rows: np.ndarray) -> dict:
    assert np.all(rows[:, :3] >= 0)
    return dict(deals=len(rows), changes=rows[:, :3].sum(0).tolist(),
                **table(CUTS, rows[:, 3:] / 2))


def replay(data: dict, group: str) -> dict:
    keys = sorted(k for k in data if k.startswith(group + "_") and data[k].ndim == 2
                  and data[k][:, 1].sum() >= 30)
    sums, counts = np.stack([data[k] for k in keys], axis=1).transpose(2, 0, 1)
    means, draws = bootstrap(sums, counts, draws=100000)
    attempted, missing, failed = data[group + "_audit"].tolist()
    assert attempted == missing + failed + data[group + "_all"][:, 1].sum()
    out = dict(attempted=attempted, missing=missing, exact_then_failed=failed)
    for i, k in enumerate(keys):
        out[k.removeprefix(group + "_")] = [
            int(counts[:, i].sum()), *interval(means[i], draws[:, i]),
            *interval(means[i], draws[:, i], 0.025 / len(keys))[1:]]
    if group != "target":
        a, b = [keys.index(group + "_lead_" + suffix) for suffix in ("late", "early")]
        out["late_minus_early"] = interval(means[a] - means[b], draws[:, a] - draws[:, b])
    return out


def deals(seed: int, n: int, tribute: float | None = None, level: int | None = None):
    """Archived order in eval.duplicate. The level override comes after the draw."""
    rng = random.Random(seed)
    for _ in range(n):
        deck = [i // 2 for i in range(108)]
        rng.shuffle(deck)
        hands = [sorted(deck[j:j + 27]) for j in range(0, 108, 27)]
        rank = rng.randrange(13)
        if level is not None:
            rank = level
        if tribute is not None and rng.random() < tribute:
            order, leader = list(range(4)), -1
            rng.shuffle(order)
        else:
            order, leader = [-1] * 4, rng.randrange(4)
        yield [hands, rank, [rank, rank], -1, leader, order]


def digest(cards: list) -> str:
    return sha256(json.dumps(cards, separators=(",", ":")).encode()).hexdigest()


def sketch() -> dict:
    cards = list(deals(2026111001, 20000, 0.5))
    scores = {}
    for step in (16740, 25792, 33728, 36000):
        n = 4000 if step == 16740 else 20000
        path, = DATA.glob(f"greedy-fresh-u*/danlm-u{step}-{n}.json.gz")
        with gzip.open(path) as f:
            report = json.load(f)
        assert report["deal_set_sha256"] == digest(cards[:n])
        rows = report["per_deal"]
        assert len(rows) == n and all(r["scored"] and i == r["deal"] for i, r in enumerate(rows))
        scores[step] = np.array([sum(x["reward"] for x in r["legs"]) / 2 for r in rows])
        assert np.array_equal(scores[step], [r["score"] for r in rows])
    a, b, c = (scores[u][:4000] for u in (16740, 25792, 36000))
    early = (b - a) * 1e8 / (65536 * (25792 - 16740))
    late = (c - b) * 1e8 / (65536 * (36000 - 25792))
    return dict(common_4000_per_100M=table(
        ("u16740_to_u25792", "u25792_to_u36000", "late_minus_early", "late_minus_half_early"),
        np.column_stack([early, late, late - early, late - early / 2])),
        u36000_minus_u33728=paired(scores[36000] - scores[33728]))


def swap() -> dict:
    base = DATA / "speed-training-2026-12-12"
    scores = json.loads((base / "strength.json").read_text())
    cards = list(deals(2026121231, 2048))
    assert scores["cs3-0"]["baseline_sha256"] == scores["cs4-0"]["baseline_sha256"]
    with (base / "per-deal.csv").open() as f:
        raw = list(csv.DictReader(f))

    def arm(group):
        ref = scores[group + "-0"]
        assert digest(cards[:ref["n"]]) == ref["digest"]
        vals = {int(r["pair"]): float(r["levels"]) for r in raw
                if r["group"] == group and r["arm"] == "0" and r["withdrawn"] == "0"}
        return np.array([vals[i] for i in range(1536)])

    return paired(arm("cs3") - arm("cs4"))


def returns() -> dict:
    with gzip.open(DATA / "back-return-2026-11-29/raw-rounds.jsonl.gz") as f:
        raw = [r for r in map(json.loads, f) if r["split"] == "confirm"
               and r["name"].startswith("opponent-")]
    good = [r for r in raw if not any(x[0] == 2 for x in r["public"]["prefix"])]
    assert (len(raw), len(good)) == (64, 48)
    gains = np.array([np.mean(r["result"]["deltas"]["large"]) for r in good])
    return dict(kept=48, excluded=16, **table(["large_97.5"], gains, tail=0.0125))


def predictions(z: np.ndarray) -> dict:
    # Within each of 20 fixed opponents, keep both orientations of a seed.
    cells = z.mean(0)
    prior = np.array([1 / 32] * 16 + [1 / 8] * 4)
    draw = np.random.default_rng(RNG_SEED).integers(8, size=(20000, 20, 8))
    trials = cells[np.arange(20)[None, :, None], draw].mean(2) @ prior
    return dict(training_matches=800, training_seeds=400, test_seeds=160, decisions=957,
                brier_increase=interval(cells.mean(1) @ prior, trials))


def habits(z: np.ndarray) -> dict:
    # Match indices drift between runs. Resample evaluation seeds within batches.
    rng = np.random.default_rng(RNG_SEED)
    sums = sum(z[:, start + rng.integers(10, size=(20000, 10))].sum(2) for start in (0, 10))

    def effects(x):
        return x[0, ..., 1:] / x[0, ..., :1] - x[1, ..., 1:] / x[1, ..., :1]

    return {name: interval(m, b) for name, m, b in
            zip(("return", "gain"), effects(z.sum(1)), effects(sums).T)}


def levels(z: np.ndarray) -> dict:
    # V1T receipts lack deal hashes. Verify generation against the fixed DanLM arm.
    a, b = list(deals(2026120201, 2000, 0, 0)), list(deals(2026120201, 2000, .5))
    assert digest(a) == "9f8f02f64a1a3823a6ec3c3865461eb84e49f12fae00bae96027c093cd7698e4"
    none = [i for i, r in enumerate(b) if r[-1][0] == -1]
    assert len(none) == 933 and np.isclose(z[1, none].mean(), .2095391211146838)
    x, y = ({digest(d[0]): i for i, d in enumerate(ds)} for ds in (a, b))
    common = sorted(x.keys() & y.keys())
    return dict(same_index=sum(x[k] == y[k] for k in common), common_hands=len(common),
                fixed_mean=z[0].mean(), random_mean=z[1].mean(),
                fixed_minus_random_common_hands_only=paired(
                    np.array([z[0, x[k]] - z[1, y[k]] for k in common])))


def calculate(z: dict) -> dict:
    a = z["theorem"]
    epoch_delta = z["recipe"][:, 0] - z["recipe"][:, 1]
    result = {
        "seed": RNG_SEED,
        "008": {"exploratory": panels(a[:432]), "held_out": panels(a[432:]),
                "pooled_descriptive_only": panels(a)},
        "025": sketch(),
        "033": {group: replay(z, group) for group in ("main", "mirror", "target")},
        "034": {t: paired(col) for t, col in zip(TAGS, z["finish"].T)},
        "035_history": {},
        "046_main_u130076_minus": {k: paired(z[k]) for k in ("near", "filtered")},
        "071_lemma_u1984_minus": {k: paired(z[k]) for k in ("summary_1984", "summary_2994")},
        "081_u234993_minus_u195450": paired(z["main_late"]),
        "100_two_epochs_minus_control_late": dict(
            by_seed=epoch_delta.round(6).tolist(), equal_seed_mean=round(epoch_delta.mean(), 6)),
        "115_improved_large_minus_base": predictions(z["prediction"]),
        "150_oracle_minus_round_u304": habits(z["habit"]),
        "165": returns(),
        # Report 174 lists four nonzero deals, all positive, and 196 ties.
        "174": dict(mean=(.5 + .5 + 1 + 1.5) / 200, exact_sign_p_two_sided=2 / 2**4,
                    minimum_prior_gap_two_actions=round(np.log(.7 / .3), 6)),
        "231_v1t": levels(z["levels"]),
        "173_u7316_three_player_increment_minus_two": paired(z["endgame"]),
        "184_swap_on_minus_off": swap(),
    }
    complete = z["finish"]
    result["034"]["equal_weight_common"] = paired(complete.mean(1))
    oo, dd, od10, do10, od54, do54 = z["relay"].T
    ten, half = od10 - do10, od54 - do54
    result["035_relay"] = dict(deals=len(ten), **table(
        ["late_minus_early_10", "late_minus_early_54", "10_minus_54",
         "interaction_10", "interaction_54"],
        np.column_stack([ten, half, ten - half, dd + oo - od10 - do10, dd + oo - od54 - do54])))
    for name in PREFIXES:
        sums, counts = z[name].transpose(2, 0, 1)
        result["035_history"][name] = dict(matches=len(sums), deals=counts.sum(0).astype(int).tolist(),
                                           **table(CONTRASTS, sums, counts))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=HERE / "pairs.npz")
    parser.add_argument("--fresh", type=Path, default=HERE / "fresh.json")
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    with np.load(args.pairs, allow_pickle=False) as arrays:
        results = calculate(dict(arrays))
    if not args.historical_only:
        fresh = json.loads(args.fresh.read_text())
        assert len(fresh["rows"]) == 64 and tuple(fresh["counts_then_level_sums"]) == CUTS
        assert fresh["seed"] == SEED and fresh["deals_sha256"] == digest(list(deals(SEED, 64, .5)))
        results["008"]["fresh"] = panels(np.array(fresh["rows"]))
    print(json.dumps(results, indent=2, allow_nan=False))
