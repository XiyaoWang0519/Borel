"""Conditional policy-gradient variance at independently sampled decision states.

Use disjoint deals for fitting, coefficient calibration and evaluation. At each
state, pair independent continuations. Half the squared gradient difference
estimates the trace of conditional covariance, including action sampling.
The current control's exact expectation cancels within each pair. This measures
raw on-policy gradients before PPO normalization, clipping or optimizer steps.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from copy import deepcopy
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
from train.history_candidates import afterstate_features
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


def rounds(runner: Rerunner, args: argparse.Namespace, split: int, count: int) -> Iterator[list[Branch]]:
    """Keep random streams per deal, independent of rollout batch boundaries."""
    for start in range(0, count, args.rollout_batch):
        branches = []
        for i in range(start, min(start + args.rollout_batch, count)):
            rng = random.Random(f"{args.seed}/{split}/{i}")
            branches.append(runner.new_round(
                make_deal(rng), (False,) * 4, np.random.default_rng([args.seed, split, i]),
                record=True, point_rng=rng, point_rate=float(split in (1, 2))))
        runner.run(branches)
        yield branches


@torch.no_grad()
def fit_data(runner: Rerunner, args: argparse.Namespace, reference: HistoryCritic,
             split: int, count: int) -> tuple[torch.Tensor, ...]:
    """Cache target minus frozen V, chosen afterstates and the Q encoder inputs."""
    chunks = []
    for branches in rounds(runner, args, split, count):
        rows = [r for b in branches for r in b.rows]
        target = torch.tensor([team_return(b.result, r["seat"]) for b in branches for r in b.rows],
                              device=runner.device)
        obs, hidden = [torch.as_tensor(np.stack([r[k] for r in rows]), device=runner.device)
                       for k in ("obs", "hidden")]
        actions = torch.as_tensor(np.stack([r["cand"][r["chosen"]] for r in rows]),
                                  device=runner.device)
        for part in torch.arange(len(rows), device=runner.device).split(args.fit_batch_size):
            x, h = obs[part], hidden[part]
            feature = reference.features(x, h)
            v = reference.head(feature).flatten()
            after = afterstate_features(x, actions[part], torch.arange(len(x), device=x.device),
                                        include_action=True)
            inputs = (x, h) if args.fit_unfreeze_last_block else (feature,)
            chunks.append((target[part] - v, after, *inputs))
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def fit(runner: Rerunner, args: argparse.Namespace) -> tuple[HistoryCritic, HistoryCritic, dict]:
    base = runner.critic
    if not base.is_structured or base.config.vrpo:
        raise ValueError("a structured V checkpoint is required")
    critic = HistoryCritic(replace(base.config, q_cv=True))
    critic.rank_encoder.load_state_dict(base.rank_encoder.state_dict())
    critic.head.load_state_dict(base.head.state_dict())
    if args.audit_deep_q:
        n, w = critic.cv_head[0].in_features, critic.feature_width
        critic.cv_head = torch.nn.Sequential(
            torch.nn.LayerNorm(n), torch.nn.Linear(n, 2*w), torch.nn.SiLU(),
            torch.nn.Linear(2*w, w), torch.nn.SiLU(), torch.nn.Linear(w, 1))
        for layer in critic.cv_head:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.normal_(layer.weight, std=.02)
                torch.nn.init.zeros_(layer.bias)
    critic.to(runner.device).eval().requires_grad_(False)
    critic.cv_head.requires_grad_(True)
    reference = critic
    if args.fit_unfreeze_last_block:
        reference = deepcopy(base).to(runner.device).requires_grad_(False)
        critic.rank_encoder.layers[-1].requires_grad_(True)
    params = [p for p in critic.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.fit_weight_decay)
    train = fit_data(runner, args, reference, 0, args.fit_rounds)
    val = fit_data(runner, args, reference, 3, args.fit_val_rounds) if args.fit_val_rounds else None

    def predict(data, idx):
        # cv_delta detaches the state in training. Here the optional last block needs gradients.
        feature = (critic.features(data[2][idx], data[3][idx]) if args.fit_unfreeze_last_block
                   else data[2][idx])
        return critic.cv_head(torch.cat((feature, data[1][idx]), -1)).flatten()

    @torch.no_grad()
    def metrics(data):
        delta = torch.cat([predict(data, slice(i, i + args.fit_batch_size))
                           for i in range(0, len(data[0]), args.fit_batch_size)])
        return float((delta - data[0]).square().mean()), float(delta.std(unbiased=False))

    start, _ = metrics(train)
    best, history = None, []
    generator = torch.Generator(device=runner.device).manual_seed(args.seed)
    for epoch in range(1, args.fit_epochs + 1):
        order = torch.randperm(len(train[0]), generator=generator, device=runner.device)
        for idx in order.split(args.fit_batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (predict(train, idx) - train[0][idx]).square().mean()
            loss.backward()
            optimizer.step()
        if val is not None:
            mse, std = metrics(val)
            history.append(dict(epoch=epoch, mse=mse, delta_std=std))
            if best is None or mse < best["mse"]:
                best = history[-1]
                saved = [p.detach().clone() for p in params]
    if best is not None:
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)
    end, std = metrics(train)
    return critic, reference, dict(fit_train_mse_start=start, fit_train_mse_end=end,
                                   fit_delta_std=std, fit_val_history=history,
                                   fit_val_mse_best=best["mse"] if best else None,
                                   fit_selected_epoch=best["epoch"] if best else args.fit_epochs)


@torch.no_grad()
def controls(critic: HistoryCritic, reference: HistoryCritic, b: Branch, lam: float) -> np.ndarray:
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
    baseline = features if reference is critic else reference.features(obs, hidden)
    v = reference.head(baseline).flatten().cpu().numpy()[seats % 2 == seats[0] % 2]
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
            split: int, i: int, original: Branch, reference: HistoryCritic) -> tuple[np.ndarray, list[tuple[float, float]]]:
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
        weights = np.stack([controls(critic, reference, b, args.lam) for b in pair])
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


def unconstrained(gram: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(gram[1:, 1:], gram[1:, 0], rcond=1e-10)[0]


def optimal(gram: np.ndarray) -> np.ndarray:
    """Joint least squares with future coefficient constrained to [0,1]."""
    matrix, rhs = gram[1:, 1:], gram[1:, 0]
    alpha = unconstrained(gram)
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
    parser.add_argument("--fit-epochs", type=int, default=1)
    parser.add_argument("--fit-batch-size", type=int, default=512)
    parser.add_argument("--fit-weight-decay", type=float, default=1e-4)
    parser.add_argument("--fit-val-rounds", type=int, default=0)
    parser.add_argument("--rollout-batch", type=int, default=32)
    parser.add_argument("--audit-deep-q", action="store_true")
    parser.add_argument("--fit-unfreeze-last-block", action="store_true")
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
    if min(args.fit_epochs, args.fit_batch_size, args.rollout_batch) < 1 or args.fit_val_rounds < 0:
        parser.error("epochs and batch sizes must be positive and validation rounds nonnegative")
    if not np.isfinite(args.fit_weight_decay) or args.fit_weight_decay < 0:
        parser.error("weight decay must be finite and nonnegative")
    torch.manual_seed(args.seed)
    runner = tiny_runner(args.seed, args.device) if args.tiny else Rerunner(args.checkpoint, args.device)
    critic, reference, stats = fit(runner, args)

    def evaluate(split, count):
        deals = (b for batch in rounds(runner, args, split, count) for b in batch)
        return [measure(runner, critic, args, split, i, b, reference) for i, b in enumerate(deals)]

    calibration = np.mean([g for g, _ in evaluate(1, args.calibration)], axis=0)
    raw = unconstrained(calibration)
    solo = calibration[0, 1] / calibration[1, 1] if calibration[1, 1] > 0 else 0.
    clipped = float(np.clip(solo, 0, 1))
    solo_weights = np.array([1., -clipped, 0.])
    alpha = optimal(calibration)
    tests = evaluate(2, args.test)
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

    def interval(w):
        reductions = 1 - (w @ bootstrap[valid] @ w) / bootstrap[valid, 0, 0]
        return np.quantile(reductions, [.025, .975]).tolist()

    values = np.array([r for _, r in tests])
    rho = spearman_corr(*values.reshape(-1, 2).T)
    gaps = values[:, 0] - values[:, 1]
    order = spearman_corr(*gaps.T)
    pred, truth = gaps.T
    pred_mean, true_mean = np.abs(gaps).mean(axis=0)
    mask = np.abs(truth) > .2
    result = dict(**stats, fit_epochs=args.fit_epochs, fit_batch_size=args.fit_batch_size,
                  fit_weight_decay=args.fit_weight_decay, fit_val_rounds=args.fit_val_rounds,
                  rollout_batch=args.rollout_batch, audit_deep_q=args.audit_deep_q,
                  fit_unfreeze_last_block=args.fit_unfreeze_last_block,
                  pred_gap_mean=pred_mean, true_gap_mean=true_mean,
                  gap_scale_ratio=true_mean / max(pred_mean, 1e-12),
                  gap_pearson_r=float(np.corrcoef(pred, truth)[0, 1]) if np.isfinite(order) else None,
                  gap_sign_acc=float(np.mean(np.sign(pred[mask]) == np.sign(truth[mask])))
                  if mask.any() else None,
                  unclamped_alpha_future=float(raw[0]), unclamped_alpha_current=float(raw[1]),
                  future_only_optimal_alpha=float(solo), future_only_clamped_alpha=clipped,
                  future_only_d=1 - float(solo_weights @ gram @ solo_weights / gram[0, 0]),
                  future_only_d_interval95=interval(solo_weights),
                  checkpoint=args.checkpoint or "tiny", lr=args.lr,
                  d_interval95=interval(weights),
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
