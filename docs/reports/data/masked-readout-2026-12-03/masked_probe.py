"""Can a masked-observation checkpoint read "who played what" from its history?

collect: self-play matches of one checkpoint; at every model decision keep the
decision state, the full observation and the match index.
probe: small MLPs on frozen features predict the masked facts
(per other seat, per rank, cards played this round; each seat's last action type),
trained on 80% of matches, scored on the other 20%.
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np
import torch

PLAYED, LAST, ACT, TYPE_OFF, NTYPE = 216, 968, 154, 108, 13
KEEP = ((0, 216), (648, 968), (1430, 1849))


def rank_counts(obs: np.ndarray) -> np.ndarray:
    """[n, 3, 15] cards played this round by LHO, partner, RHO per rank."""
    out = np.zeros((len(obs), 3, 15), np.float32)
    for rel in range(3):
        block = obs[:, PLAYED + rel * 108: PLAYED + (rel + 1) * 108]
        per_id = block[:, :54] + block[:, 54:]
        out[:, rel, :13] = per_id[:, :52].reshape(-1, 13, 4).sum(-1)
        out[:, rel, 13] = per_id[:, 52]
        out[:, rel, 14] = per_id[:, 53]
    return out


def last_types(obs: np.ndarray) -> np.ndarray:
    """[n, 3] last action type per other seat, 13 = no action yet this round."""
    out = np.full((len(obs), 3), NTYPE, np.int64)
    for rel in range(3):
        t = obs[:, LAST + rel * ACT + TYPE_OFF: LAST + rel * ACT + TYPE_OFF + NTYPE]
        has = t.sum(1) > 0
        out[has, rel] = t[has].argmax(1)
    return out


def kept(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs[:, a:b] for a, b in KEEP], 1)


def collect(args):
    from eval.arena import play_matches
    from eval.policies import load_policy
    policy = load_policy(args.checkpoint)
    actor = policy.actor
    rows = {"state": [], "obs": [], "match": []}
    current = {"m": -1}
    original = actor.decision_states

    def hook(encoded, inputs, collect=None):
        state = original(encoded, inputs, collect)
        rows["state"].append(state.detach().float().cpu())
        rows["obs"].append(inputs.obs.detach().to(torch.uint8).cpu())
        rows["match"].append(torch.full((len(state),), current["m"]))
        return state

    actor.decision_states = hook
    t0 = time.time()
    for m in range(args.matches):
        current["m"] = m
        play_matches(policy, policy, [m], args.seed)
        if m % 5 == 0:
            print(f"match {m} rows {sum(len(x) for x in rows['state'])} {time.time()-t0:.0f}s", flush=True)
    torch.save({k: torch.cat(v) for k, v in rows.items()} | {"checkpoint": args.checkpoint,
               "seed": args.seed, "matches": args.matches}, args.output)
    print("saved", args.output, sum(len(x) for x in rows["state"]), f"{time.time()-t0:.0f}s")


def fit(xtr, ytr, xte, kind, seed=0, steps=6000, width=256):
    torch.manual_seed(seed)
    live = xtr.std(0) > 1e-3
    xtr, xte = xtr[:, live], xte[:, live]
    mu, sd = xtr.mean(0), xtr.std(0)
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    out_dim = ytr.shape[1] if kind == "reg" else 3 * (NTYPE + 1)
    net = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], width), torch.nn.ReLU(),
                              torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, out_dim))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(xtr), (512,), generator=g)
        p = net(xtr[idx])
        if kind == "reg":
            loss = torch.nn.functional.mse_loss(p, ytr[idx])
        else:
            loss = torch.nn.functional.cross_entropy(p.view(-1, NTYPE + 1), ytr[idx].view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(xte)


def probe(args):
    d = torch.load(args.data)
    obs = d["obs"].numpy().astype(np.float32)
    state = d["state"]
    match = d["match"].numpy()
    counts = torch.tensor(rank_counts(obs).reshape(len(obs), 45))
    types = torch.tensor(last_types(obs))
    kept_x = torch.tensor(kept(obs))
    test = match % 5 == 4
    tr, te = torch.tensor(~test), torch.tensor(test)
    feats = {"full_obs_ceiling": torch.tensor(obs), "kept_obs_only": kept_x, "decision_state": state,
             "decision_state+kept_obs": torch.cat([state, kept_x], 1)}
    y = counts[te]
    others_total = y.view(-1, 3, 15).sum(1)  # cards of this rank played by the three others
    contested = (others_total > 0).repeat_interleave(1, 0)
    report = {"rows": len(obs), "test_rows": int(test.sum()), "train_rows": int((~test).sum()),
              "matches": int(match.max() + 1)}
    for name, x in feats.items():
        res = {}
        for seed in range(args.seeds):
            pc = fit(x[tr], counts[tr], x[te], "reg", seed)
            pt = fit(x[tr], types[tr], x[te], "cls", seed).view(-1, 3, NTYPE + 1)
            r2 = 1 - ((pc - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0).clamp(min=1e-9)
            var_w = ((y - y.mean(0)) ** 2).sum(0)
            exact = (pc.round().clamp(min=0) == y).float().view(-1, 3, 15)
            cont = contested[:, None, :].expand(-1, 3, -1)
            res.setdefault("count_r2_variance_weighted", []).append(float((r2 * var_w).sum() / var_w.sum()))
            res.setdefault("count_exact_all_cells", []).append(float(exact.mean()))
            res.setdefault("count_exact_cells_where_others_played_rank", []).append(float(exact[cont].mean()))
            res.setdefault("count_exact_whole_row", []).append(float(exact.view(len(y), -1).all(1).float().mean()))
            res.setdefault("last_type_accuracy", []).append(float((pt.argmax(-1) == types[te]).float().mean()))
        report[name] = {k: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for k, v in res.items()}
        print(args.data, name, {k: round(v[0], 4) for k, v in report[name].items()}, flush=True)
    json.dump(report, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("checkpoint"); c.add_argument("output")
    c.add_argument("--matches", type=int, default=40); c.add_argument("--seed", type=int, default=2026120401)
    p = sub.add_parser("probe"); p.add_argument("data"); p.add_argument("output")
    p.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else probe(a)
