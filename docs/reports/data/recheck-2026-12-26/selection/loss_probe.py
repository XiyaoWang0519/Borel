"""Exercise the archived loss on CPU and test a sufficient condition on earlier roots."""
import argparse
from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

from eval.duplicate import deal_set_sha256, generate_deals
from select_candidates import STAGE, SUMMARY


def probe(loss_fn: Callable, mode: str, scores: list, rewards: list, beta: float) -> tuple:
    """One decision with uniform old policy and the first k actions in the subset."""
    n, k = len(scores), len(rewards)
    logits = torch.tensor(scores, dtype=torch.float32, requires_grad=True)
    actor = SimpleNamespace(decision_states=lambda *_: None, candidate_logits=lambda *a, **kw: logits)
    inputs = SimpleNamespace(decisions=1, rows=torch.zeros(n, dtype=torch.long),
                             cand=None, offsets=None, obs=None)
    batch = (inputs, torch.full((n,), -math.log(n)), torch.arange(4).clamp(max=k - 1)[None],
             torch.arange(4)[None] < k, torch.tensor([rewards + [0.] * (4 - k)]))
    loss, _ = loss_fn(actor, batch, mode, beta)
    return loss.item(), torch.autograd.grad(loss, logits)[0].tolist()


def check_loss(fn: Callable) -> dict:
    gradients = {}
    for mode in ("pg", "neurd"):
        d = [probe(fn, mode, [0.] * 4 + [math.log(2)], [1., -1., 2., 1.], b)[1][-1]
             for b in (0., 0.5)]
        np.testing.assert_allclose(d, [0., 0.5 * (1 / 3 - 1 / 5)], atol=1e-6)
        gradients[mode] = d
    path = []
    for t in (0, 10, 100):
        loss, grad = probe(fn, "neurd", [t, 0.], [1., -1.], 0.5)
        expected = [-t / 1.5 + 0.5 * math.log(math.cosh(t / 2)),
                    -1 / 1.5 + 0.25 * math.tanh(t / 2)]
        np.testing.assert_allclose([loss, grad[0]], expected, atol=1e-5)
        path.append([t, loss, grad[0]])
    return {"untested_gradient_beta_0_and_0.5": gradients, "neurd_t_loss_slope_beta_0.5": path}


def diagnose(path: Path, ci: Callable) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    hits, varying, deals = [], [], []
    for row in rows:
        p = np.array(row["top_k_probs"])  # original probabilities, no subset renormalization
        r = np.array(row["r_full"])
        assert len(r) == len(p) == min(4, row["num_legal"])
        # Lowering logit i by t leaves logsumexp bounded. The coefficient of t
        # is beta*p_old[i] + (R_i-mean(R))/1.5, negative even at the largest beta.
        hits.append(np.min(0.5 * p + (r - r.mean()) / 1.5) < -1e-5)
        varying.append(np.ptp(r) > 0)
        deals.append(row["deal_id"])
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "deals_with_roots": len(set(deals)), "roots": len(rows),
            "nonconstant_returns": int(sum(varying)), "negative_slope_roots": int(sum(hits)),
            "share_of_all_roots": ci(np.array(deals), np.array(hits))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    folder = args.work / "cf-stage0-2026-12-06"
    script = folder / "stage0_cf.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != STAGE:
        raise ValueError("stage0_cf.py differs from the archived version")
    assert SUMMARY.read_bytes() == (folder / "stage0_summary.json").read_bytes()
    original = runpy.run_path(str(script))
    results = {"stage0_cf_sha256": STAGE, **check_loss(original["compute_cf_loss"])}
    for checkpoint in ("u6448", "u36000"):
        path = args.work / f"cf-rollout-probe-2026-12-06/{checkpoint}-256.jsonl"
        results[checkpoint] = diagnose(path, original["deal_ci"])

    # Recreate the seeded deals, independently of model weights or batch size.
    summary = json.loads(SUMMARY.read_bytes())
    a = summary["args"]
    smoke = folder / "smoke-out/stage0_summary.json"
    s = json.loads(smoke.read_bytes())["args"]
    train = generate_deals(a["deals"], seed=a["seed"])
    test = generate_deals(a["h2h_deals"], seed=a["seed"] + 10)
    assert deal_set_sha256(test[:s["h2h_deals"]]) == deal_set_sha256(
        generate_deals(s["h2h_deals"], seed=s["seed"] + 10))
    # At most three levels per paired round can come from each overlapping deal.
    total = summary["h2h"][0]["levels_per_round"][0] * len(test)
    count = s["h2h_deals"]

    def hands(d):
        return tuple(tuple(hand) for hand in d.hands)

    results["regenerated"] = {
        "collection_sha256": deal_set_sha256(train), "h2h_sha256": deal_set_sha256(test),
        "collection_h2h_shared_hands": len(set(map(hands, train)) & set(map(hands, test))),
        "smoke_summary_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest(),
        "smoke_h2h_common_prefix": count,
        "pg_mean_without_prefix_bounds": [(total + sign * 3 * count) / (len(test) - count)
                                          for sign in (-1, 1)],
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
