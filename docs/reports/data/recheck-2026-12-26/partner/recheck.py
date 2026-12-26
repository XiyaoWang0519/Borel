"""Refit the Lemma u5456 partner readout on archived decisions. See README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

FILES = ("lemma-u5456-160x560.npz", "lemma-u5456-160x560-b.npz")
FIELDS = ("env", "match", "round", "prefix", "novice", "counts", "pass", "holder",
          "partner_played", "partner_left", "top_type", "top_key", "decoder")
DRAWS = 10000


def read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in (*FIELDS, "partner_update", "own_level", "other_level")
                if k in src}
        start = np.cumsum(data["counts"]) - data["counts"]
        data["p_pass"] = np.exp(src["logp_true"][start + data["pass"].clip(min=0)].astype(float))
    assert np.array_equal(data["novice"], (data["env"] + data["match"]) % 2 == 0)
    assert np.array_equal(~data["novice"], data["partner_update"] == 5456)
    assert np.isfinite(data["decoder"]).all()
    return data


def fit(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Original analyze.py readout. Arrays of row indices may include repeats."""
    a = torch.as_tensor(x[train], dtype=torch.float64)
    b = torch.as_tensor(x[test], dtype=torch.float64)
    labels = torch.as_tensor(y[train], dtype=torch.float64)
    mu, sd = a.mean(0), a.std(0).clamp_min(1e-6)
    a, b = (a - mu) / sd, (b - mu) / sd
    w = torch.zeros(a.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + bias, labels)
        loss = loss + .01 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    score = (b @ w + bias).detach().numpy()
    assert np.isfinite(score).all()
    return score > 0


def subsets(d: dict) -> dict:
    r, played = d["round"], d["partner_played"]
    return {"all": r >= 0, "first": r == 0, "first_no_partner_action": (r == 0) & (d["prefix"] <= 1),
            "first_zero_cards": (r == 0) & (played == 0),
            "first_17_plus_cards": (r == 0) & (played >= 17),
            "fourth_to_seventh": (r >= 3) & (r <= 6)}


def interval(point: float, draws: np.ndarray) -> list:
    assert np.isfinite(draws).all()
    return [round(float(v), 7) for v in (point, *np.quantile(draws, [.025, .975]))]


def multiplicities(n: int) -> np.ndarray:
    return np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=DRAWS)


def replay(d: dict, groups: np.ndarray, keep: np.ndarray,
           published: dict | None = None) -> tuple[dict, np.ndarray]:
    """Historical five folds or a table-disjoint reanalysis. Intervals condition on predictions."""
    ids = np.random.default_rng(1).permutation(np.unique(groups[keep]))
    fold = np.full(len(groups), -1)
    y = d["novice"]
    pred = np.zeros_like(y)
    for f, part in enumerate(np.array_split(ids, 5)):
        test = np.isin(groups, part) & keep
        fold[test] = f
        pred[test] = fit(d["decoder"], y, keep & ~test, test)
    assert (fold[keep] >= 0).all()
    if published is not None:
        for label, r in published.items():
            mask = np.ones(len(y), bool) if label == "all" else d["round"] == int(label.split()[1].rstrip(","))
            if "cards" in label:
                lo, hi = map(int, label.split()[-2].split("-"))
                mask &= (d["partner_played"] >= lo) & (d["partner_played"] <= hi)
            assert mask.sum() == r["n"] and abs((pred[mask] == y[mask]).mean() - r["value"]) < 1e-12
    result = {}
    for label, mask in subsets(d).items():
        idx = mask & keep
        ids, g = np.unique(groups[idx], return_inverse=True)
        w = multiplicities(len(ids))
        hit = pred[idx] == y[idx]
        accuracy = (w @ np.bincount(g, weights=hit)) / (w @ np.bincount(g))
        result[label] = dict(rows=int(idx.sum()), groups=len(ids), early=int(y[idx].sum()),
                             accuracy=interval(hit.mean(), accuracy))
    return result, fold


def split(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The second run alone has levels. Keep only the first match per table.
    first, y, env, update = d["match"] == 0, d["novice"], d["env"], d["partner_update"]
    early = np.unique(update[first & y])
    strong = np.unique(env[first & ~y])
    held = early[1::2]
    pick = np.random.default_rng(1).permutation(strong)[:round(len(strong) * len(held) / len(early))]
    test = first & (np.isin(update, held) | np.isin(env, pick))
    train = first & ~test
    assert not set(env[train]) & set(env[test])
    assert not set(update[train & y]) & set(update[test & y])
    assert len(set(map(bytes, d["decoder"][first]))) == first.sum()
    assert not d["partner_played"][d["prefix"] <= 1].any()
    assert (d["holder"][d["prefix"] == 1] == 3).all()
    return train, test, held


def refit_bootstrap(d: dict, repeats: int = 499) -> dict:
    """Resample whole tables within each split and class, then refit the decoder readout."""
    train, test, _ = split(d)
    env, y = d["env"], d["novice"]
    rng = np.random.default_rng(20261226)
    tables = {e: np.flatnonzero((env == e) & (train | test)) for e in np.unique(env[train | test])}

    def resample(mask: np.ndarray) -> np.ndarray:
        ids = [np.unique(env[mask & (y == label)]) for label in (False, True)]
        return np.concatenate([tables[e] for group in ids for e in rng.choice(group, len(group))])

    masks = {k: v for k, v in subsets(d).items() if k in ("first", "fourth_to_seventh", "all")}
    values = {k: [] for k in masks}
    for _ in range(repeats):
        a, b = resample(train), resample(test)
        hit = fit(d["decoder"], y, a, b) == y[b]
        for name, mask in masks.items():
            values[name].append(hit[mask[b]].mean())
    bounds = {k: np.quantile(v, [.025, .975]).round(7).tolist() for k, v in values.items()}
    return {"draws": repeats, "accuracy_percentiles_2.5_97.5": bounds}


def holdout(d: dict, reverse: bool = False) -> dict:
    train, test, held = split(d)
    env, y = d["env"], d["novice"]
    if reverse:
        train, test = test, train
        held = np.unique(d["partner_update"][test & y])
    level = np.column_stack([d["own_level"], d["other_level"]])
    decoder = d["decoder"]
    features = {"decoder": decoder, "levels": level, "both": np.column_stack([decoder, level])}
    predictions = {k: fit(x, y, train, test) for k, x in features.items()}
    result = dict(train_tables=len(np.unique(env[train])), test_tables=len(np.unique(env[test])),
                  train_rows=int(train.sum()), early_updates_held_out=held.tolist())
    rng = np.random.default_rng(0)
    for label, mask in subsets(d).items():
        ids, g = np.unique(env[mask & test], return_inverse=True)
        truth = y[mask & test]
        n = np.bincount(g)
        early = np.bincount(g, weights=truth) > 0
        assert np.array_equal(early[g], truth)
        guess = y[train & mask].mean() > .5
        p = {k: v[mask[test]] for k, v in predictions.items()}
        p["train_majority"] = np.full(len(truth), guess)
        w = np.empty((DRAWS, len(ids)))
        for group in (early, ~early):
            size = int(group.sum())
            w[:, group] = rng.multinomial(size, np.full(size, 1 / size), size=DRAWS)

        def stat(hits: np.ndarray) -> list:
            return interval(hits.sum() / n.sum(), (w @ hits) / (w @ n))

        hits = {k: np.bincount(g, weights=v == truth) for k, v in p.items()}
        metrics = {k: stat(v) for k, v in hits.items()}
        for a, b in (("decoder", "train_majority"), ("decoder", "levels"), ("both", "levels")):
            metrics[f"{a}_minus_{b}"] = stat(hits[a] - hits[b])

        # Average within a table and then weight each class equally. Under shuffled
        # table labels this compares the same predictions to an unrelated target.
        rates = np.bincount(g, weights=p["decoder"]) / n
        balanced = .5 * ((w[:, early] @ rates[early]) / early.sum()
                         + (w[:, ~early] @ (1 - rates[~early])) / (~early).sum())
        point = .5 * (rates[early].mean() + 1 - rates[~early].mean())
        shuffled = rng.permuted(np.tile(early, (DRAWS, 1)), axis=1)
        null = .5 * ((shuffled @ rates) / early.sum() + (~shuffled @ (1 - rates)) / (~early).sum())
        # Count all tables with the same early partner as a single sampled group.
        # The sole latest snapshot stays fixed. Its tables are resampled as before.
        updates = d["partner_update"][mask & test]
        versions, index = np.unique(updates[truth], return_inverse=True)
        m = len(versions)
        count = np.bincount(index)
        hit = np.bincount(index, weights=p["decoder"][truth])
        draws = rng.multinomial(m, np.full(m, 1 / m), size=DRAWS)
        across = ((draws @ hit + w[:, ~early] @ hits["decoder"][~early])
                  / (draws @ count + w[:, ~early] @ n[~early]))
        result[label] = dict(rows=len(truth), early_rows=int(truth.sum()), tables=len(ids),
                             early_tables=int(early.sum()), train_majority_is_early=bool(guess),
                             accuracy=metrics, equal_class_and_table_accuracy=interval(point, balanced),
                             early_versions=m, decoder_clustered_by_early_version=interval(
                                 hits["decoder"].sum() / n.sum(), across),
                             shuffled_test_labels_mean_and_central_95=interval(null.mean(), null))
    return result


def pass_gap(d: dict, keep: np.ndarray) -> dict:
    """Same cell definition and minimum cell counts as the historical report."""
    use = keep & (d["pass"] >= 0) & (d["counts"] > 1) & (d["holder"] == 2)
    tables, g = np.unique(d["env"][use], return_inverse=True)
    cell = (d["top_type"] * 3 + np.minimum(d["top_key"] // 5, 2))[use]
    cols = 1 + int(cell.max())
    index = (g * 2 + d["novice"][use]) * cols + cell
    w = np.vstack([np.ones(len(tables)), multiplicities(len(tables))])

    def aggregate(values: np.ndarray) -> np.ndarray:
        total = np.bincount(index, weights=values, minlength=len(tables) * 2 * cols)
        return (w @ total.reshape(len(tables), -1)).reshape(-1, 2, cols)

    n, total = aggregate(np.ones(len(g))), aggregate(d["p_pass"][use])
    raw = total.sum(2) / n.sum(2)
    rates = total / n.clip(min=1)
    weight = n.min(1)
    weight[weight < 3] = 0
    delta = raw[:, 1] - raw[:, 0]
    adjusted = ((rates[:, 1] - rates[:, 0]) * weight).sum(1) / weight.sum(1)
    return dict(rows=len(g), tables=len(tables), unadjusted=interval(delta[0], delta[1:]),
                same_top_play=interval(adjusted[0], adjusted[1:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory holding the two NPZ files")
    parser.add_argument("--refit-only", action="store_true", help="Run the slower two-sample bootstrap")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.refit_only:
        print(json.dumps(refit_bootstrap(read(args.root / FILES[1]))))
        return
    a, b = [read(args.root / f) for f in FILES]
    d = {k: np.concatenate([a[k], b[k]]) for k in (*FIELDS, "p_pass")}
    env, match = d["env"], d["match"]
    assert match.min() == 0 and match.max() == 1
    run_b = np.arange(len(env)) >= len(a["env"])
    old = (env + 10000 * run_b) * 100 + match
    path = Path(__file__).resolve().parents[2] / "partner-level-probe-2026-12-09" / "pooled.json"
    published = json.loads(path.read_text())
    original, fold = replay(d, old, np.ones(len(env), bool), published["decode"])
    check = pass_gap(d, np.ones(len(env), bool))
    reference = published["behaviour"]["partner holds | all"]
    for key, field in (("unadjusted", "difference"), ("same_top_play", "same_top_play")):
        assert abs(check[key][0] - reference[field]["value"]) < 1e-7
    # Match by the entire decoder vector globally. Check every other diagnostic
    # coordinate and label before keeping the earlier copy.
    first = {}
    pairs = []
    for i, row in enumerate(d["decoder"]):
        j = first.setdefault(row.tobytes(), i)
        if j != i:
            pairs.append((j, i))
    left, right = np.array(pairs).T
    assert (~run_b[left] & run_b[right]).all()
    assert all(np.array_equal(d[k][left], d[k][right]) for k in FIELDS)
    update = np.concatenate([a["partner_update"], b["partner_update"]])
    keep = np.ones(len(env), bool)
    keep[right] = False
    grouped, new_fold = replay(d, env, keep)
    assert all(len(np.unique(new_fold[keep & (env == e)])) == 1 for e in np.unique(env))
    results = dict(
        numpy=np.__version__, torch=torch.__version__,
        sha256={f: hashlib.sha256((args.root / f).read_bytes()).hexdigest() for f in FILES},
        rows=len(env), duplicate_pairs=len(pairs),
        duplicate_pairs_with_different_early_update=int((update[left] != update[right]).sum()),
        original_cross_fold_pairs=int((fold[left] != fold[right]).sum()),
        distinct_env_match=len(set(zip(env, match))), published_decode_points_verified=len(published["decode"]),
        original_leaky_replay=original, deduplicated_by_table_cv=grouped,
        deduplicated_pass_early_minus_latest=pass_gap(d, keep), run_b_holdout=holdout(b),
        run_b_reverse_sensitivity=holdout(b, reverse=True))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
