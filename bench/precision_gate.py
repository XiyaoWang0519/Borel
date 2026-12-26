"""Compare five precision modes on identical real, complete legal lists.

The timed step is one fixed PPO minibatch (policy, entropy, critic MSE,
backward, clipping, Adam). No environment time or auxiliary losses.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.history_steady_breakdown import fresh_borel2_config
from infra.history_artifacts import engine_digest, source_identity
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, decision_inputs, make_engine
from train.common import precision
from train.common.critic import HistoryCritic
from train.common.segments import segment_entropy
from train.history_attention import private_sdpa
from train.history_critic import RECOMMENDED_RANK_CRITIC
from train.history_losses import clipped_surrogate
from train.history_model import HistoryPolicyConfig, fresh_player, load_history_checkpoint
from train.history_transfers import configure_float32_precision
from train.rollout_targets import hidden_counts


@torch.no_grad()
def relative(x: Tensor, ref: Tensor) -> float:
    return float((x - ref).norm() / ref.norm().clamp_min(1e-12))


def stress(device: torch.device, length: int = 1025) -> dict:
    """Fixed upstream gradients, including a learned additive mask."""
    gen = torch.Generator(device=device).manual_seed(1410)
    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    q, k, v = [rand(2, 2, n, 32).requires_grad_() for n in (37, length, length)]
    g = rand(*q.shape)
    limits = torch.linspace(0, length, 37, device=device).long()
    limits[1] = 1
    keep = torch.arange(length, device=device) < limits[:, None]
    bias = rand(2, 2, 37, length).masked_fill(~keep, -torch.inf)
    bias[:, :, 2::2] += 1000
    bias[:, :, 3::2] -= 1000
    errors = {}
    for name, mask in (("bool", keep), ("bias", bias.requires_grad_())):
        inputs = (q, k, v, mask) if mask.requires_grad else (q, k, v)
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(),
                                                 attn_mask=mask.double() if mask.requires_grad else mask)
        expected = torch.autograd.grad(ref, inputs, g.double())
        out = private_sdpa(q, k, v, attn_mask=mask)
        grads = torch.autograd.grad(out, inputs, g)
        if out[:, :, 0].count_nonzero() or any(not t.isfinite().all() for t in (out, *grads)):
            raise FloatingPointError(f"{name}: masked attention produced invalid outputs or VJP")
        errors[name] = dict(output=relative(out, ref.float()),
                            vjp=[relative(x, y) for x, y in zip(grads, expected, strict=True)])
    return errors


def fixture(device: torch.device, rows: int):
    engine = make_engine()
    tables, actions = [], []
    for i in range(rows):
        table = Table.new(engine, 417 + i, i)
        legal = table.pending(engine)
        for j in range(i % 13):
            table.play(engine, legal[(i + j) % len(legal)])
            legal = table.pending(engine)
            if not legal:
                raise ValueError("fixture reached round end")
        tables.append(table)
        actions.append(legal)
    batch = decision_inputs(engine, tables, actions, device)
    hidden = torch.as_tensor(np.stack([hidden_counts(t.state, int(t.state.to_move))
                                      for t in tables]), device=device)
    return batch, hidden


def compare(logp: Tensor, ref: Tensor, counts: list[int]) -> dict:
    flips, gaps, tv = [], [], []
    for a, b in zip(logp.split(counts), ref.split(counts), strict=True):
        flips.append(a.argmax() != b.argmax())
        gaps.append(b.topk(2).values.diff().abs()[0])
        tv.append((a.exp() - b.exp()).abs().sum() * .5)
    flip = torch.stack(flips).float()
    clear = torch.stack(gaps) >= .001
    dist = torch.stack(tv)
    return dict(flip=float(flip.mean()), non_tie_count=int(clear.sum()),
                non_tie_flip=float(flip[clear].mean()) if clear.any() else None,
                tv_mean=float(dist.mean()), tv_p99=float(dist.quantile(.99)))


def models(args):
    torch.manual_seed(17)
    if args.checkpoint:
        actor, critic, _ = load_history_checkpoint(args.checkpoint)
        if not actor.config.candidate_router_rounds:
            raise ValueError("need a Borel 2 candidate router checkpoint")
        return actor, critic
    if args.model == "borel2":
        cfg = fresh_borel2_config(32, 1, 2, 32, 17, full=not args.small)
        return fresh_player(cfg.policy_config(), 17)
    config = Borel3Config(width=192, head_dim=32) if args.small else Borel3Config()
    return Borel3Actor(config), HistoryCritic(HistoryPolicyConfig(
        critic_seat_identity=True, **RECOMMENDED_RANK_CRITIC))


Gradients = dict[str, Tensor | None]


def gradient(model: torch.nn.Module) -> Gradients:
    """Freeze the pre-clipping gradients, including unused parameters."""
    return {name: None if p.grad is None else p.grad.detach().to("cpu", copy=True)
            for name, p in model.named_parameters()}


def gradient_stats(actual: Gradients, reference: Gradients) -> dict:
    if actual.keys() != reference.keys():
        raise ValueError(f"gradient parameter mismatch: missing={sorted(reference.keys() - actual.keys())}, "
                         f"extra={sorted(actual.keys() - reference.keys())}")
    unused = []
    products = []
    for name, ref in reference.items():
        grad = actual[name]
        if grad is None or ref is None:
            if grad is not ref:
                raise ValueError(f"{name}: None gradient in {'actual' if grad is None else 'reference'}")
            unused.append(name)
            continue
        if grad.shape != ref.shape:
            raise ValueError(f"{name}: gradient shape mismatch")
        # Accumulate each tensor separately to bound FP64 scratch space.
        x, y = grad.double().reshape(-1), ref.double().reshape(-1)
        delta = x - y
        products.append((x.dot(x).item(), y.dot(y).item(), x.dot(y).item(), delta.dot(delta).item()))
    if not products:
        raise ValueError(f"no gradients to compare: {unused}")
    xx, yy, xy, dd = map(math.fsum, zip(*products))
    if not all(map(math.isfinite, (xx, yy, xy, dd))):
        raise FloatingPointError("nonfinite gradient comparison")
    if yy == 0 and xx:
        raise ValueError("relative gradient error undefined for a zero reference")
    cosine = xy / (math.sqrt(xx) * math.sqrt(yy)) if xx and yy else float(xx == yy)
    return dict(cosine=max(-1., min(1., cosine)), rel_l2=math.sqrt(dd / yy) if yy else 0.,
                matched=len(products), none_grads=unused)


def run(args) -> dict:
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    batch, hidden = fixture(device, args.rows)
    counts = batch.counts.tolist()
    actor, critic = models(args)
    modules = actor, critic
    initial = [{k: v.clone() for k, v in m.state_dict().items()} for m in modules]
    for m in modules:
        m.to(device).train()
    if cuda and args.model == "borel2":
        actor.candidate_router_triton = True
    precision.prepare(precision.Precision(True, True, True), *modules)
    targets = torch.linspace(-1, 1, args.rows, device=device)
    rows = batch.rows
    picks = batch.offsets[:-1] + torch.arange(args.rows, device=device) % batch.counts
    def policy():
        return actor(batch, args.depth).log_probs if args.model == "borel3" else actor(batch)

    def step(*, measure=False):
        opt.zero_grad(set_to_none=True)
        logp = policy()
        value = critic(batch.obs, hidden)
        loss, ratio, log_ratio = clipped_surrogate(logp[picks], old, targets, .2, None)
        entropy = segment_entropy(logp, rows, args.rows)
        mse = (value - targets).square().mean()
        if any(x.dtype != torch.float32 for x in (logp, value, loss, ratio, log_ratio, entropy, mse)):
            raise TypeError("PPO precision boundary")
        (loss - .01 * entropy.mean() + mse).backward()
        if measure:
            # Compare raw gradients before clipping could hide a blowup.
            return logp.detach(), [gradient(m) for m in modules]
        for model in modules:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        opt.step()
        return logp.detach()

    report = dict(model=args.model, device=torch.cuda.get_device_name() if cuda else "cpu",
                  torch=torch.__version__, rows=args.rows, candidates=sum(counts), modes={},
                  source=source_identity()["source_sha256"], engine=engine_digest(),
                  depth=args.depth, small=args.small, warmup=args.warmup,
                  thresholds=dict(max_logp=args.max_logp, max_l2=args.max_l2, max_tv=args.max_tv,
                                  min_cosine=args.min_cosine, max_stress=.03))
    ref = None
    for name in ("fp32", "tf32", "bf16", "fast", "fp8"):
        tf32 = name == "tf32" and cuda and torch.cuda.get_device_capability() >= (8, 0)
        configure_float32_precision(tf32)
        requested = precision.Precision(name in ("bf16", "fast", "fp8"),
                                        name in ("fast", "fp8"), name == "fp8")
        mode = precision.resolve(requested, device)
        for model, state in zip(modules, initial, strict=True):
            model.load_state_dict(state)
        opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-5)
        with precision.scope(mode):
            checks = stress(device)
            opts = dict(depth=args.depth) if args.model == "borel3" else {}
            choice, collected = actor.act(replace(batch, one_decision_per_stream=True),
                                          greedy=True, **opts)
            if ref is None:
                with torch.no_grad():
                    old = policy()[picks]
            logp, grads = step(measure=True)
            if ref is None:
                ref, baseline = logp, grads
            stats = compare(logp, ref, counts)
            stats["logp_max"] = float((logp[batch.offsets[:-1] + choice] - collected).abs().max())
            for key, g, base in zip(("actor", "critic"), grads, baseline, strict=True):
                stats[key] = gradient_stats(g, base)
            for _ in range(args.warmup):
                step()
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            times, gpu_times = [], []
            if cuda:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
            for _ in range(args.steps):
                start = time.perf_counter()
                if cuda:
                    begin.record()
                step()
                if cuda:
                    end.record()
                    torch.cuda.synchronize()
                    gpu_times.append(begin.elapsed_time(end))
                times.append(1000 * (time.perf_counter() - start))
            peak = torch.cuda.max_memory_allocated() if cuda else None
            if not torch.stack([p.grad.isfinite().all() for m in modules
                                for p in m.parameters() if p.grad is not None]).all():
                raise FloatingPointError(f"{name}: nonfinite gradient after timed steps")
            worst = max(max(c["output"], *c["vjp"]) for c in checks.values())
            stats.update(requested=asdict(requested), precision=asdict(mode), tf32=tf32,
                         stress=checks, peak_bytes=peak,
                         median_ms=statistics.median(times), step_ms=times, cuda_ms=gpu_times,
                         decisions_per_s=1000 * args.rows / statistics.median(times),
                         passed=worst <= .03 and stats["logp_max"] <= args.max_logp
                         and (not cuda or mode.fast_masked_attention == requested.fast_masked_attention)
                         and (not cuda or not requested.fp8_ffn or torch.cuda.get_device_capability() < (8, 9)
                              or mode.fp8_ffn)
                         and stats["tv_p99"] <= args.max_tv and all(
                             stats[k]["cosine"] >= args.min_cosine and stats[k]["rel_l2"] <= args.max_l2
                             for k in ("actor", "critic")))
            report["modes"][name] = stats
        del opt
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("borel2", "borel3"), default="borel2")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--small", action="store_true")
    p.add_argument("--depth", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--max-logp", type=float, default=.005)
    p.add_argument("--max-tv", type=float, default=.02)
    p.add_argument("--min-cosine", type=float, default=.98)
    p.add_argument("--max-l2", type=float, default=.2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.checkpoint and (args.small or args.model != "borel2"):
        p.error("checkpoint requires full borel2")
    if args.rows < 1 or args.steps < 1 or args.warmup < 0:
        p.error("need positive rows and steps and nonnegative warmup")
    report = run(args)
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if args.output:
        args.output.write_text(data + "\n")
    if not all(m["passed"] for m in report["modes"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
