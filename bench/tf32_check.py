"""FP32 against TF32 on the same decisions of a trained checkpoint (``--tf32`` gate).

Resumes a ``history_ppo`` checkpoint into a scratch directory (nothing is saved),
plays one collection in IEEE FP32 with the checkpoint's own rollout options, then
scores exactly those stored learner decisions twice, IEEE FP32 and TF32, and
compares:

- policy: first-choice flips (argmax over the full candidate set), total
  variation distance ``0.5 * sum |p - q|`` per decision and the largest
  log-probability difference, overall and by candidate count;
- gradient: for the first ``--grad-minibatches`` PPO minibatches, the actor and
  critic gradient of one ``minibatch_loss`` step (relative L2 difference and cosine
  per top-level module). A second FP32 pass gives the run-to-run floor of the same
  kernels, so a TF32 difference can be read against it.

Decisions with one candidate are excluded from flips and TV. Flips whose FP32
top-two gap is below ``--tie-gap`` are reported separately as near ties.

Run on the target GPU (Ampere or later; TF32 does nothing on CPU, where every
difference is zero and the tool is only a smoke test) with
``NVIDIA_TF32_OVERRIDE`` unset, about a minute::

    PYTHONPATH=python:oracle:. python -m bench.tf32_check --checkpoint latest.pt \\
        --device cuda --output tf32-check.json

The collection uses the checkpoint's population and options except
``--num-envs``/``--steps``; snapshot seats are sampled as stored. Pass
``--allow-source-change`` / ``--allow-engine-change`` as for a resume when this tree
differs from the checkpoint's. Measures numerics only; no strength claim follows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

from train.history_ppo import HistoryTrainer, HistoryPPOConfig
from train.history_transfers import configure_float32_precision, float32_precision_record

CANDIDATE_BUCKETS = ((2, 4), (5, 16), (17, 64), (65, 10**9))


def _policy_stats(fp32: np.ndarray, tf32: np.ndarray, offsets: np.ndarray,
                  tie_gap: float) -> dict[str, Any]:
    """Per-decision comparison of two flat log-probability vectors."""
    counts = np.diff(offsets)
    multi = counts > 1
    starts = offsets[:-1]
    first_a = np.zeros(len(counts), np.int64)
    first_b = np.zeros(len(counts), np.int64)
    gap = np.full(len(counts), np.inf)
    tv = np.zeros(len(counts))
    max_diff = np.zeros(len(counts))
    for i in np.flatnonzero(multi):
        a, b = fp32[starts[i]:offsets[i + 1]], tf32[starts[i]:offsets[i + 1]]
        first_a[i], first_b[i] = int(np.argmax(a)), int(np.argmax(b))
        top = np.sort(a)[-2:]
        gap[i] = float(top[1] - top[0])
        tv[i] = 0.5 * float(np.abs(np.exp(a.astype(np.float64)) - np.exp(b.astype(np.float64))).sum())
        max_diff[i] = float(np.abs(a - b).max())

    def summary(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if not n:
            return dict(decisions=0)
        flips = mask & (first_a != first_b)
        clear = flips & (gap >= tie_gap)
        return dict(decisions=n, flips=int(flips.sum()), flip_rate=float(flips.sum() / n),
                    flips_clear_gap=int(clear.sum()), flip_rate_clear_gap=float(clear.sum() / n),
                    tv_mean=float(tv[mask].mean()), tv_p95=float(np.quantile(tv[mask], 0.95)),
                    tv_max=float(tv[mask].max()),
                    max_abs_logp_diff=float(max_diff[mask].max()))

    out = dict(all=summary(multi), single_candidate=int((~multi).sum()))
    out["by_candidates"] = {f"{lo}-{hi if hi < 10**9 else 'inf'}":
                            summary(multi & (counts >= lo) & (counts <= hi))
                            for lo, hi in CANDIDATE_BUCKETS}
    return out


def _gradients(trainer: HistoryTrainer, rows: np.ndarray) -> dict[str, torch.Tensor]:
    """One minibatch step's gradient (as ``learn`` would apply before reduction)."""
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    trainer.critic_optimizer.zero_grad(set_to_none=True)
    losses = trainer.minibatch_loss(rows)
    (losses["policy_total"] + losses["value_total"]).backward()
    grads: dict[str, list[torch.Tensor]] = {}
    for prefix, module in (("actor", trainer.actor), ("critic", trainer.critic)):
        for name, param in module.named_parameters():
            if param.grad is None:
                continue
            key = f"{prefix}.{name.split('.')[0]}"
            grads.setdefault(key, []).append(param.grad.detach().double().reshape(-1).cpu())
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    trainer.critic_optimizer.zero_grad(set_to_none=True)
    return {key: torch.cat(parts) for key, parts in grads.items()}


def _compare_grads(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]
                   ) -> dict[str, dict[str, float]]:
    out = {}
    keys = sorted(reference)
    for key in keys + ["total"]:
        a = torch.cat([reference[k] for k in keys]) if key == "total" else reference[key]
        b = torch.cat([other[k] for k in keys]) if key == "total" else other[key]
        norm = float(a.norm())
        out[key] = dict(norm=norm,
                        relative_l2=float((a - b).norm() / norm) if norm else 0.0,
                        cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                        if norm else 1.0)
    return out


def run(checkpoint: str, device: str, output_dir: str, *, num_envs: int, steps: int,
        grad_minibatches: int, tie_gap: float, allow_source_change: bool,
        allow_engine_change: bool) -> dict[str, Any]:
    started = time.perf_counter()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stored = HistoryPPOConfig.from_payload(payload["config"])
    overrides: dict[str, Any] = dict(num_envs=num_envs, tf32=False, profile_collection=False,
                                     profile_learn=False)
    if stored.microbatch_matches:
        overrides["microbatch_matches"] = 0
    del payload
    trainer = HistoryTrainer(HistoryPPOConfig(updates=stored.updates), output_dir, device=device,
                             resume=checkpoint, resume_overrides=overrides,
                             allow_source_change=allow_source_change,
                             allow_engine_change=allow_engine_change)
    trainer.config.steps_per_update = steps   # scratch trainer only; nothing is saved
    trainer.collect()
    trainer.learn_summary()            # current critic values, GAE, finalized rows
    rows = np.asarray(trainer.buffer.samples, np.int64)
    if rows.size == 0:
        raise RuntimeError("the collection finished no round; raise --steps or --num-envs")
    collected = time.perf_counter()

    log_probs: dict[str, np.ndarray] = {}
    arm_records: dict[str, dict[str, Any]] = {}
    offsets = None
    with torch.no_grad():
        for arm in ("fp32", "tf32"):
            configure_float32_precision(arm == "tf32")
            arm_records[arm] = float32_precision_record(arm == "tf32", trainer.device)
            parts, counts = [], []
            for chunk in trainer.buffer.match_chunks(rows, 32):
                inputs, _ = trainer.buffer.decision_inputs(chunk, trainer.store, trainer.device)
                parts.append(trainer.actor.candidate_log_probs(inputs).float().cpu().numpy())
                counts.append(np.diff(inputs.offsets.cpu().numpy()))
            log_probs[arm] = np.concatenate(parts)
            offsets = np.concatenate([[0], np.cumsum(np.concatenate(counts))])
    policy = _policy_stats(log_probs["fp32"], log_probs["tf32"], offsets, tie_gap)
    scored = time.perf_counter()

    minibatches = []
    for index, batch_rows in enumerate(trainer.minibatches()):
        if index >= grad_minibatches:
            break
        minibatches.append(batch_rows)
    gradients = []
    for batch_rows in minibatches:
        configure_float32_precision(False)
        fp32 = _gradients(trainer, batch_rows)
        fp32_again = _gradients(trainer, batch_rows)
        configure_float32_precision(True)
        tf32 = _gradients(trainer, batch_rows)
        gradients.append(dict(rows=int(len(batch_rows)),
                              fp32_repeat=_compare_grads(fp32, fp32_again)["total"],
                              tf32=_compare_grads(fp32, tf32)))
    configure_float32_precision(False)
    return dict(
        checkpoint=str(checkpoint), device=str(trainer.device),
        update=int(trainer.progress["updates"]),
        float32_precision=arm_records,
        decisions=int(rows.size), num_envs=num_envs, steps=steps, tie_gap=tie_gap,
        policy=policy, gradients=gradients,
        seconds=dict(collect=collected - started, score=scored - collected,
                     gradients=time.perf_counter() - scored),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="", help="JSON result (default: stdout only)")
    parser.add_argument("--scratch", default="", help="scratch trainer directory "
                        "(default: a temporary directory; never the lineage's own)")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=256,
                        help="vector steps of the one collection")
    parser.add_argument("--grad-minibatches", type=int, default=4)
    parser.add_argument("--tie-gap", type=float, default=1e-3,
                        help="FP32 top-two log-probability gap below which a flip is a near tie")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--allow-engine-change", action="store_true")
    args = parser.parse_args(argv)
    if torch.device(args.device).type != "cuda":
        print("note: TF32 is a CUDA Tensor Core mode; on CPU every difference is zero "
              "(smoke test only)", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="tf32-check-") as tmp:
        result = run(args.checkpoint, args.device, args.scratch or tmp,
                     num_envs=args.num_envs, steps=args.steps,
                     grad_minibatches=args.grad_minibatches, tie_gap=args.tie_gap,
                     allow_source_change=args.allow_source_change,
                     allow_engine_change=args.allow_engine_change)
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
