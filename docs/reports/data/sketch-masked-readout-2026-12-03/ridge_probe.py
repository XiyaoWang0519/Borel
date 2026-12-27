"""Linear (ridge) readout of masked facts, lambda chosen on held-out training matches."""
import sys, json, numpy as np, torch
import masked_probe as m

def ridge(xtr, ytr, xva, lam):
    xtx = xtr.T @ xtr
    return np.linalg.solve(xtx + lam * np.eye(len(xtx)), xtr.T @ ytr)

def prep(x, tr):
    live = x[tr].std(0) > 1e-3
    x = x[:, live]; mu, sd = x[tr].mean(0), x[tr].std(0)
    x = (x - mu) / sd
    return np.concatenate([x, np.ones((len(x), 1))], 1)

def run(path):
    d = torch.load(path); obs = d["obs"].numpy().astype(np.float64)
    st = d["state"].numpy().astype(np.float64); match = d["match"].numpy()
    y = m.rank_counts(obs).reshape(len(obs), 45).astype(np.float64)
    test = match % 5 == 4; val = match % 5 == 3; fit_rows = ~test & ~val; tr = ~test
    kept = m.kept(obs)
    feats = {"kept_obs_only": kept, "decision_state": st, "decision_state+kept_obs": np.concatenate([st, kept], 1)}
    out = {}
    others = y[test].reshape(-1, 3, 15).sum(1)
    for name, x in feats.items():
        x = prep(x, tr)
        best = min((np.mean((x[val] @ ridge(x[fit_rows], y[fit_rows], None, lam) - y[val]) ** 2), lam)
                   for lam in (1, 10, 100, 1000, 10000))[1]
        w = ridge(x[tr], y[tr], None, best); p = x[test] @ w; t = y[test]
        r2 = 1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum()
        ex = (np.clip(np.round(p), 0, 8) == t).reshape(-1, 3, 15)
        cont = np.broadcast_to((others > 0)[:, None, :], ex.shape)
        out[name] = {"lambda": best, "r2": float(r2), "rmse": float(np.sqrt(((p - t) ** 2).mean())),
                     "exact_cells_where_others_played_rank": float(ex[cont].mean())}
        print(path, name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
    return out

res = {p: run(p) for p in sys.argv[1:]}
json.dump(res, open("ridge-results.json", "w"), indent=1)
