"""Tables for partner_probe.py output. Intervals: 95% bootstrap over whole matches."""
from __future__ import annotations

import json
import sys

import numpy as np

paths = [a for a in sys.argv[1:] if a.endswith(".npz")]
parts = [dict(np.load(p)) for p in paths]
for run, part in enumerate(parts):
    part["env"] = part["env"] + 10000 * run
d = {k: np.concatenate([part[k] for part in parts]) for k in parts[0] if all(k in q for q in parts)}
counts = d["counts"]
offsets = np.concatenate([[0], np.cumsum(counts)])
n = len(counts)
cluster = d["env"] * 100 + d["match"]
novice = d["novice"].astype(bool)
rnd = d["round"]
rng = np.random.default_rng(0)
out: dict = {}


def probs(name: str) -> list[np.ndarray]:
    flat = np.exp(d[f"logp_{name}"].astype(np.float64))
    return [flat[offsets[i]:offsets[i + 1]] for i in range(n)]


P = {name: probs(name) for name in ("true", "strong", "novice")}
has_pass = (d["pass"] >= 0) & (counts > 1)
p_pass = {name: np.asarray([P[name][i][d["pass"][i]] if has_pass[i] else np.nan for i in range(n)])
          for name in P}
first = {name: np.asarray([int(np.argmax(p)) for p in P[name]]) for name in P}


def boot(stat, mask: np.ndarray, reps: int = 2000):
    """Point estimate and 95% interval of ``stat(index)`` resampling whole matches."""
    index = np.flatnonzero(mask)
    if len(index) == 0:
        return None
    ids = np.unique(cluster[index])
    members = {c: index[cluster[index] == c] for c in ids}
    values = []
    for _ in range(reps):
        pick = rng.choice(ids, len(ids))
        value = stat(np.concatenate([members[c] for c in pick]))
        if value is not None and np.isfinite(value):
            values.append(value)
    point = stat(index)
    if point is None or len(values) < reps // 2:
        return None
    lo, hi = np.quantile(values, [0.025, 0.975])
    return dict(value=float(point), lo=float(lo), hi=float(hi), n=int(len(index)),
                matches=int(len(ids)))


def fmt(r) -> str:
    if r is None:
        return "—"
    return f"{r['value']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (n={r['n']}, {r['matches']} matches)"


print(f"decisions {n}; matches {len(np.unique(cluster))} "
      f"(novice partner {len(np.unique(cluster[novice]))}, strong {len(np.unique(cluster[~novice]))})")
print("decisions by round:", np.bincount(rnd).tolist())

# ---- A. real play: pass probability by who holds the trick ----------------------------------
print("\nA. Real play, the subject's probability of passing when it could beat the top play")
round_groups = {"round 0": rnd == 0, "rounds 1-2": (rnd >= 1) & (rnd <= 2), "rounds 3+": rnd >= 3,
                "all": rnd >= 0}
out["behaviour"] = {}
for holder_name, holder_mask in (("partner holds", d["holder"] == 2),
                                 ("opponent holds", (d["holder"] == 1) | (d["holder"] == 3))):
    for group, gmask in round_groups.items():
        base = has_pass & holder_mask & gmask
        mean = lambda idx: float(np.mean(p_pass["true"][idx]))
        a, b = boot(mean, base & novice), boot(mean, base & ~novice)

        def diff(idx):
            x, y = idx[novice[idx]], idx[~novice[idx]]
            return float(p_pass["true"][x].mean() - p_pass["true"][y].mean()) if len(x) and len(y) else None

        # The same difference inside cells of (top play type, strength third), weighted by cell size.
        key3 = np.minimum(d["top_key"] // 5, 2)
        cell = d["top_type"] * 3 + key3

        def diff_cells(idx):
            total, weight = 0.0, 0.0
            for c in np.unique(cell[idx]):
                sub = idx[cell[idx] == c]
                x, y = sub[novice[sub]], sub[~novice[sub]]
                if len(x) >= 3 and len(y) >= 3:
                    w = min(len(x), len(y))
                    total += w * (p_pass["true"][x].mean() - p_pass["true"][y].mean())
                    weight += w
            return total / weight if weight else None

        r = dict(novice=a, strong=b, difference=boot(diff, base), same_top_play=boot(diff_cells, base))
        out["behaviour"][f"{holder_name} | {group}"] = r
        print(f"  {holder_name:14s} {group:10s} novice partner {a and round(a['value'], 3)} "
              f"strong {b and round(b['value'], 3)}  diff {fmt(r['difference'])}  "
              f"same top play {fmt(r['same_top_play'])}")

# ---- B. summaries swapped for a strong-partner or novice-partner match's ---------------------
print("\nB. Same decision, finished rounds' summaries from another match (rounds >= 1)")
ok = (rnd >= 1) & d["covered_strong"].astype(bool) & d["covered_novice"].astype(bool) & (counts > 1)
tv = {name: np.asarray([0.5 * np.abs(P["true"][i] - P[name][i]).sum() for i in range(n)])
      for name in ("strong", "novice")}
tv_between = np.asarray([0.5 * np.abs(P["strong"][i] - P["novice"][i]).sum() for i in range(n)])
flip_between = first["strong"] != first["novice"]
out["swap"] = {}
for label, mask in (("recipient novice partner", ok & novice), ("recipient strong partner", ok & ~novice),
                    ("all", ok)):
    r = dict(
        tv_to_strong=boot(lambda i: float(tv["strong"][i].mean()), mask),
        tv_to_novice=boot(lambda i: float(tv["novice"][i].mean()), mask),
        tv_novice_minus_strong=boot(lambda i: float((tv["novice"][i] - tv["strong"][i]).mean()), mask),
        tv_between=boot(lambda i: float(tv_between[i].mean()), mask),
        flip_between=boot(lambda i: float(flip_between[i].mean()), mask))
    out["swap"][label] = r
    print(f"  {label}")
    for name, value in r.items():
        print(f"    {name:24s} {fmt(value)}")
print("  pass probability with a novice-partner history minus with a strong-partner history")
out["swap_pass"] = {}
for holder_name, holder_mask in (("partner holds", d["holder"] == 2),
                                 ("opponent holds", (d["holder"] == 1) | (d["holder"] == 3))):
    for label, mask in (("recipient novice", novice), ("recipient strong", ~novice), ("all", novice | True)):
        m = ok & has_pass & holder_mask & mask
        r = boot(lambda i: float((p_pass["novice"][i] - p_pass["strong"][i]).mean()), m)
        level = boot(lambda i: float(p_pass["true"][i].mean()), m)
        out["swap_pass"][f"{holder_name} | {label}"] = dict(difference=r, true_level=level)
        print(f"    {holder_name:14s} {label:17s} {fmt(r)}   true level {level and round(level['value'], 3)}")

# ---- C. linear read-out of the partner's type from the decoder state -------------------------
print("\nC. Partner type read from the private decoder's state (held-out matches)")
import torch

X = torch.as_tensor(d["decoder"], dtype=torch.float64)
y = torch.as_tensor(novice, dtype=torch.float64)
ids = np.unique(cluster)
perm = np.random.default_rng(1).permutation(ids)
folds = np.array_split(perm, 5)
scores = np.zeros(n)
for fold in folds:
    test = np.isin(cluster, fold)
    train = ~test
    mu, sd = X[train].mean(0), X[train].std(0).clamp_min(1e-6)
    A, B = (X[train] - mu) / sd, (X[test] - mu) / sd
    w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, y[train]) \
            + 1e-2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    scores[test] = (B @ w + b).detach().numpy()
correct = (scores > 0) == novice
acc = lambda i: float(correct[i].mean())
out["decode"] = {}
played = d["partner_played"].astype(np.int64)
rows = [("all", np.ones(n, bool))]
rows += [(f"round 0, partner has played {a}-{b} cards", (rnd == 0) & (played >= a) & (played <= b))
         for a, b in ((0, 0), (1, 5), (6, 10), (11, 16), (17, 27))]
rows += [(f"round {r}", rnd == r) for r in range(0, min(int(rnd.max()) + 1, 7))]
for label, mask in rows:
    r = boot(acc, mask, reps=1000)
    out["decode"][label] = r
    print(f"  {label:42s} accuracy {r and round(r['value'], 3)} "
          f"[{r and round(r['lo'], 3)}, {r and round(r['hi'], 3)}] n={r and r['n']}")

outputs = [a for a in sys.argv[1:] if a.endswith(".json")]
if outputs:
    with open(outputs[0], "w") as stream:
        json.dump(out, stream, indent=1)
