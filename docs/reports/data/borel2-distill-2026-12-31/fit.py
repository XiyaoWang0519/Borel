"""Fit three copies of the final scorer with identical optimizer and example order."""

import copy
import gzip
import json
import sys

import numpy as np
import torch
from extract import D, load
from torch.nn import functional as F

SEEDS = (3101, 3102, 3103)
METHODS = ("hard", "soft", "pair")


def training(parts):
    rows = []
    for part in parts:
        truth = json.loads(gzip.decompress((D / f"labels-{part}.json.gz").read_bytes()))
        for (i, z, l, original), t in zip(
            torch.load(D / f"train-{part}.pt", weights_only=True), truth, strict=True
        ):
            assert i == t["i"] and int(l.argmax()) == original
            q = np.array(t["p"]) @ np.array(t["r"]).reshape(-1, len(l))
            assert np.isclose(sum(t["p"]), 1) and min(t["p"]) >= 0
            np.testing.assert_allclose(q, t["v"], atol=1e-10)
            target = max(
                (k for k, v in enumerate(q) if q.max() - v <= 1e-8),
                key=lambda k: l[k].item(),
            )
            rows.append((i, z, l, q, target))
    pad = torch.nn.utils.rnn.pad_sequence
    x = pad([r[1] for r in rows], batch_first=True)
    base = pad([r[2] for r in rows], batch_first=True, padding_value=-1e5)
    q = pad([torch.as_tensor(r[3]) for r in rows], batch_first=True, padding_value=-1e5)
    return x, base, q, torch.tensor([r[4] for r in rows])


def fit(head, method, data, seed):
    x, base, q, target = data
    net = copy.deepcopy(head).requires_grad_(True)
    torch.testing.assert_close(
        net(x).squeeze(-1).masked_fill(base < -1e4, -1e5), base, atol=0.0001, rtol=1e-4
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.0003)
    rng = torch.Generator().manual_seed(seed)
    valid = base > -1e4
    gain = q.amax(1) - q.gather(1, base.argmax(1, keepdim=True)).flatten()
    weight = (1 + 4 * gain.clamp(0, 1)).float()
    gap = q[:, :, None] - q[:, None, :]
    weights = torch.where((gap > 1e-8) & valid[:, None, :], gap, 0.0).float()
    informative = weights.sum((1, 2)) > 0
    prior = base.softmax(-1)
    soft = (q / 0.35).softmax(-1).float()
    for epoch in range(12):
        for j in torch.randperm(len(x), generator=rng).split(64):
            scores = net(x[j]).squeeze(-1).masked_fill(~valid[j], -1e5)
            logp = scores.log_softmax(-1)
            if method == "hard":
                losses = F.nll_loss(logp, target[j], reduction="none")
            elif method == "soft":
                losses = -(soft[j] * logp).sum(-1)
            else:
                assert method == "pair"
                pair = F.softplus(scores[:, None, :] - scores[:, :, None])
                losses = (weights[j] * pair).sum((1, 2)) / (weights[j] > 0).sum(
                    (1, 2)
                ).clamp_min(1)
            keep = F.kl_div(logp, prior[j], reduction="none").sum(-1)
            loss = (losses * informative[j] * weight[j] + 0.25 * keep).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    with torch.no_grad():
        out = net(x).squeeze(-1).masked_fill(~valid, -1e5)
        assert torch.isfinite(out).all()
        choice = out.argmax(1)
        old = base.argmax(1)
        gap_pre = gain.mean().item()
        change = (
            (q.gather(1, choice[:, None]) - q.gather(1, old[:, None])).mean().item()
        )
        summary = dict(
            n=len(x),
            informative=int(informative.sum()),
            mistakes=int((target != old).sum()),
            learned=int(((target != old) & (target == choice)).sum()),
            swaps=int((old != choice).sum()),
            teacher_gain=gap_pre,
            learned_gain=change,
        )
    return net.state_dict(), summary


if __name__ == "__main__":
    model = load()
    pilot = "--smoke" in sys.argv
    data = training(range(20001, 20002 if pilot else 20017))
    results = {}
    for seed in SEEDS[:1] if pilot else SEEDS:
        for method in METHODS:
            state, metrics = fit(
                model.actor.candidate_router.score_head, method, data, seed
            )
            key = f"{method}-{seed}"
            print(key, metrics, flush=True)
            if not pilot:
                torch.save(state, D / f"{key}.pt")
                results[key] = metrics
    if not pilot:
        (D / "trained.json").write_text(json.dumps(results, indent=2))
