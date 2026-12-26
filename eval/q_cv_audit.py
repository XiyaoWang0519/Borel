"""Conditional policy-gradient variance at independently sampled decision states.

Use disjoint deals for fitting, coefficient calibration and evaluation. At each
state, pair independent continuations. Half the squared gradient difference
estimates the trace of conditional covariance, including action sampling.
The current control's exact expectation cancels within each pair. This measures
raw on-policy gradients before PPO normalization, clipping or optimizer steps.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from eval.duplicate import make_deal
from eval.q_offline import Branch, Rerunner, spearman_corr, truth_reruns
from train.common.buffer import compute_gae
from train.common.critic import HistoryCritic
from train.q_control_variate import centered, future_trace
from train.rerun import branch_inputs
from train.rollout_targets import team_return


def tiny_runner(seed: int, device: str) -> Rerunner:
    from train.actor.checkpoint import checkpoint_payload, save_history_checkpoint
    from train.history_config import HistoryPPOConfig, config_dict
    from train.history_model import fresh_player

    cfg = HistoryPPOConfig(width=16, layers=1, heads=2, action_width=16, fusion_width=16,
                           critic_rank_layers=4, critic_rank_width=16, critic_rank_heads=2)
    actor, critic = fresh_player(cfg.policy_config(), seed)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny.pt"
        save_history_checkpoint(path, checkpoint_payload(
            actor, critic, lineage="audit", seed=seed, config=config_dict(cfg)))
        return Rerunner(str(path), device)


def play(runner: Rerunner, seed: int, split: int, i: int) -> Branch:
    rng = random.Random(f"{seed}/{split}/{i}")
    b = runner.new_round(make_deal(rng), (False,) * 4, np.random.default_rng([seed, split, i]),
                         record=True, point_rng=rng, point_rate=float(split != 0))
    runner.run([b])
    return b


def fit(runner: Rerunner, args: argparse.Namespace) -> HistoryCritic:
    base = runner.critic
    if not base.is_structured or base.config.vrpo:
        raise ValueError("a structured V checkpoint is required")
    critic = HistoryCritic(replace(base.config, q_cv=True))
    critic.rank_encoder.load_state_dict(base.rank_encoder.state_dict())
    critic.head.load_state_dict(base.head.state_dict())
    critic.to(runner.device).eval()
    optimizer = torch.optim.Adam(critic.cv_head.parameters(), lr=args.lr)
    for i in range(args.fit_rounds):
        b = play(runner, args.seed, 0, i)
        obs, hidden = [torch.as_tensor(np.stack([r[k] for r in b.rows]), device=runner.device)
                       for k in ("obs", "hidden")]
        actions = torch.as_tensor(np.stack([r["cand"][r["chosen"]] for r in b.rows]),
                                  device=runner.device)
        target = torch.tensor([team_return(b.result, r["seat"]) for r in b.rows], device=runner.device)
        with torch.no_grad():
            feature = critic.features(obs, hidden)
            v = critic.head(feature).flatten()
        delta = critic.cv_delta(feature, obs, actions, torch.arange(len(obs), device=runner.device))
        optimizer.zero_grad()
        (v + delta - target).square().mean().backward()
        optimizer.step()
    return critic


@torch.no_grad()
def controls(critic: HistoryCritic, b: Branch, lam: float) -> np.ndarray:
    """Root GAE, future trace, root residual in the mover's perspective."""
    device = next(critic.parameters()).device
    obs, hidden = [torch.as_tensor(np.stack([r[k] for r in b.rows]), device=device)
                   for k in ("obs", "hidden")]
    cand, probs = [torch.as_tensor(np.concatenate([r[k] for r in b.rows]), device=device)
                   for k in ("cand", "probs")]
    seats = np.array([r["seat"] for r in b.rows])
    counts = np.array([len(r["cand"]) for r in b.rows])
    rows = torch.as_tensor(np.repeat(np.arange(len(obs)), counts), device=device)
    features = critic.features(obs, hidden)
    delta = critic.cv_delta(features, obs, cand, rows)
    picks = counts.cumsum() - counts + [r["chosen"] for r in b.rows]
    d = centered(delta, probs, rows, len(obs)).cpu().numpy()[picks]
    v = critic.head(features).flatten().cpu().numpy()[seats % 2 == seats[0] % 2]
    reward = np.zeros_like(v)
    reward[-1] = team_return(b.result, seats[0])
    done = np.zeros(len(v), bool)
    done[-1] = True
    a, _ = compute_gae(v[None], reward[None], done[None], 1., lam)
    return np.array([a[0, 0], future_trace(seats, d, lam)[0], d[0]])


def gradient_gram(actor: torch.nn.Module, logp: torch.Tensor, actions: list[int]) -> np.ndarray:
    """Inner products of actual full-network score gradients for two actions."""
    params = [p for p in actor.parameters() if p.requires_grad]
    gradients = [torch.autograd.grad(logp[a], params, retain_graph=True, allow_unused=True)
                 for a in actions]
    def dot(left, right):
        return torch.stack([(x * y).sum() for x, y in zip(left, right)
                            if x is not None and y is not None]).sum()
    return torch.stack([dot(x, y) for x in gradients for y in gradients]).detach().cpu().numpy().reshape(2, 2)


def measure(runner: Rerunner, critic: HistoryCritic, args: argparse.Namespace,
            split: int, i: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    original = play(runner, args.seed, split, i)
    rng = random.Random(f"point/{args.seed}/{split}/{i}")
    point = rng.choice(original.points)
    seed = [args.seed, split, i]
    trials = [runner.branch(point["state"], point["stream"], original.greedy,
                            rng=np.random.default_rng([*seed, 1, j]), record=True)
              for j in range(2 * args.pairs)]
    inputs, _ = branch_inputs(runner.engine, trials[:1], runner.device)
    runner.run(trials)
    logp = runner.actor.candidate_log_probs(inputs)
    gram = np.zeros((3, 3))
    ranking = []
    for j in range(0, len(trials), 2):
        pair = trials[j:j+2]
        actions = [b.rows[0]["chosen"] for b in pair]
        weights = np.stack([controls(critic, b, args.lam) for b in pair])
        weights[1] *= -1
        scores = gradient_gram(runner.actor, logp, actions)
        gram += weights.T @ scores @ weights / (2 * args.pairs)
    if split == 2:
        # Compare two different legal actions at the same information set.
        # Reuse a common independently sampled V for their advantage ordering.
        row = original.rows[point["index"]]
        chosen = row["chosen"]
        other = (chosen + rng.randrange(1, len(row["cand"]))) % len(row["cand"])
        truth = [truth_reruns(runner, point, original.greedy, a, args.reruns, [*seed, 2, a])
                 for a in (chosen, other)]
        v = np.mean([t["mean_v"] for t in truth])
        with torch.no_grad():
            feature = critic.features(inputs.obs, torch.as_tensor(row["hidden"][None], device=runner.device))
            delta = critic.cv_delta(feature, inputs.obs, inputs.cand, inputs.rows)
            d = centered(delta, logp.exp(), inputs.rows, 1).cpu().numpy()
        ranking = [(float(d[a]), t["mean_q"] - v) for a, t in zip((chosen, other), truth)]
    return gram, ranking


def optimal(gram: np.ndarray) -> np.ndarray:
    """Joint least squares with future coefficient constrained to [0,1]."""
    matrix, rhs = gram[1:, 1:], gram[1:, 0]
    alpha = np.linalg.lstsq(matrix, rhs, rcond=1e-10)[0]
    alpha[0] = np.clip(alpha[0], 0, 1)
    if matrix[1, 1] > 0:
        alpha[1] = (rhs[1] - matrix[1, 0] * alpha[0]) / matrix[1, 1]
    return alpha


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--fit-rounds", type=int, default=8)
    parser.add_argument("--calibration", type=int, default=4)
    parser.add_argument("--test", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--reruns", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--lam", type=float, default=.95)
    parser.add_argument("--cost", type=float, default=0., help="fractional update overhead c")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.fit_rounds, args.calibration, args.test, args.pairs) < 1 or args.reruns < 2:
        parser.error("need positive split sizes, positive pairs and at least two reruns")
    if not 0 <= args.lam <= 1 or not np.isfinite(args.cost) or args.cost <= -1:
        parser.error("lambda must be in [0,1] and fractional overhead must exceed -1")
    torch.manual_seed(args.seed)
    runner = tiny_runner(args.seed, args.device) if args.tiny else Rerunner(args.checkpoint, args.device)
    critic = fit(runner, args)
    calibration = np.mean([measure(runner, critic, args, 1, i)[0]
                           for i in range(args.calibration)], axis=0)
    alpha = optimal(calibration)
    tests = [measure(runner, critic, args, 2, i) for i in range(args.test)]
    gram = np.mean([g for g, _ in tests], axis=0)
    weights = np.r_[1., -alpha]
    if gram[0, 0] <= 0:
        raise ValueError("no baseline variance; collect more states")
    ratio = float(weights @ gram @ weights / gram[0, 0])
    # Very small Q residuals can yield huge fitted current coefficients.
    # Also evaluate two prespecified alternatives on the same held-out deals.
    bounded = np.r_[1., -np.clip(alpha, 0, 1)]
    future = np.array([1., -1., 0.])
    bounded_d = 1 - float(bounded @ gram @ bounded / gram[0, 0])
    future_d = 1 - float(future @ gram @ future / gram[0, 0])
    sample = np.stack([g for g, _ in tests])
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(len(tests), size=(1000, len(tests)))
    bootstrap = sample[draws].mean(axis=1)
    valid = bootstrap[:, 0, 0] > 0
    reductions = 1 - (weights @ bootstrap[valid] @ weights) / bootstrap[valid, 0, 0]
    values = np.array([r for _, r in tests])
    rho = spearman_corr(*values.reshape(-1, 2).T)
    gaps = values[:, 0] - values[:, 1]
    order = spearman_corr(*gaps.T)
    result = dict(checkpoint=args.checkpoint or "tiny", lr=args.lr,
                  d_interval95=np.quantile(reductions, [.025, .975]).tolist(),
                  bounded_d=bounded_d, unit_future_only_d=future_d,
                  seed=args.seed, fit_rounds=args.fit_rounds, calibration=args.calibration,
                  test=args.test, pairs=args.pairs, reruns=args.reruns, lam=args.lam,
                  alpha_future=float(alpha[0]), alpha_current=float(alpha[1]),
                  baseline_trace=float(gram[0, 0]), controlled_trace=float(weights @ gram @ weights),
                  d=1-ratio, assumed_cost=args.cost, cost_ratio=(1+args.cost)*ratio,
                  advantage_spearman=rho if np.isfinite(rho) else None,
                  action_gap_spearman=order if np.isfinite(order) else None,
                  test_grams=[g.tolist() for g, _ in tests], ranking=values.tolist())
    output = json.dumps(result, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
