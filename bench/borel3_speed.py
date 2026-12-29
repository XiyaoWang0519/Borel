"""Paired, bounded GPU timings at identical Borel 3 update boundaries.

Random initialization only. In-memory snapshots last one step. Only timings,
metrics and fingerprints leave the process. No training checkpoint is written.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import time

import torch

from bench.state_fingerprint import fingerprint
from infra.history_artifacts import engine_digest, source_identity
from train import ckpt
from train.borel3.model import Borel3Config
from train.borel3.play import Table
from train.borel3.ppo import TrainConfig, Trainer
from train.borel3.rollout import Rollout
from train.history_transfers import configure_float32_precision, float32_precision_record


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def sample_summary(rollout: Rollout, *, planning: bool) -> dict:
    """Separate actual play from the selected continuations, outside the timer."""
    data = rollout.buffer.compact()
    # Preserve the original combined digest for existing reports.
    digest = hashlib.sha256()
    for key in ("env", "match", "round", "seat", "prefix", "obs", "cand_count", "cand", "chosen"):
        digest.update(data[key].tobytes())
    digest.update(bytes(rollout.depths))
    streams = {k: s.arrays() for k, s in rollout.store.streams.items()}
    rewards = [(t.env, t.team, t.reward) for t in rollout.buffer.trajectories]
    main = fingerprint((digest.hexdigest(), streams, rewards))
    targets = {}
    settled = 0
    for row, pair in sorted(rollout.pairs.items()):
        digest.update(repr((row, pair.actions, pair.futures)).encode())
        both = all(f.gain is not None for f in pair.futures)
        if pair.to_end and not both:
            raise RuntimeError("incomplete full continuation pair")
        settled += both
        # Probability is diagnostic. Only the draw type and target masks matter here.
        targets[row] = (pair.actions, pair.probability is None, pair.to_end,
                        both and (pair.to_end or not planning), pair.futures)
    pairs = rollout.pairs.values()
    full = sum(p.to_end for p in pairs)
    return dict(trajectory=digest.hexdigest(), main_trajectory=main["sha256"],
                branch_targets=fingerprint(targets)["sha256"], eligible=rollout.eligible,
                pairs=len(pairs), full_pairs=full, settled_pairs=settled,
                disagreement_pairs=sum(p.probability is None for p in pairs),
                first_pairs=sum(all(f.first is not None for f in p.futures) for p in pairs),
                margin_pairs=full if planning else settled)


def gradient_errors(reference: dict, candidate: dict, *, tf32: bool = False) -> dict:
    """Never align equal-sized gradients belonging to different parameters."""
    result = {}
    for key, (names, a) in reference.items():
        actual, b = candidate[key]
        if names != actual:
            raise RuntimeError(f"{key} gradient parameters differ")
        if not tf32:
            torch.testing.assert_close(a, b, rtol=5e-4, atol=1e-5)
        delta = a - b
        norm = float(a.norm())
        stats = dict(relative_l2=float(delta.norm()) / norm if norm else None)
        if tf32:
            stats["cosine"] = float(torch.cosine_similarity(a, b, dim=0))
        else:
            stats["max_abs"] = float(delta.abs().max())
        result[key] = stats
    return result


class Probe(Trainer):
    def collect(self) -> Rollout:
        self.rollout = super().collect()
        self.end_collect = sync()
        return self.rollout

    def snapshot(self) -> io.BytesIO:
        stream = io.BytesIO()
        torch.save(([m.state_dict() for m in (self.actor, self.critic, self.aux, self.optimizer)],
                    self.version, self.samples, [t.record() for t in self.tables],
                    ckpt.rng_state(self.rng), self.sampler.get_state()), stream)
        return stream

    def reset(self, stream: io.BytesIO, cfg: TrainConfig) -> None:
        if cfg.plan_branches != (self.aux["future"].first is not None):
            raise ValueError("planning heads require a separate benchmark run")
        stream.seek(0)
        # Only the in-memory buffer created above is accepted.
        states, self.version, self.samples, tables, rng, sampler = torch.load(stream, weights_only=False)
        for module, state in zip((self.actor, self.critic, self.aux, self.optimizer), states, strict=True):
            module.load_state_dict(state)
        self.tables = [Table.restore(t) for t in tables]
        ckpt.restore_rng(rng, self.rng)
        self.sampler.set_state(sampler)
        self.config = cfg
        self.set_precision()
        self.optimizer.zero_grad(set_to_none=True)

    def measure(self) -> dict:
        gc.collect()
        torch.cuda.empty_cache()
        old = self.actor.move[0].weight.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()["num_alloc_retries"]
        start = sync()
        metrics = self.update()
        end = sync()
        timestamp = time.time()
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        change = float((self.actor.move[0].weight.detach() - old).abs().max())
        if not 0 < change < float("inf") or metrics["replay_error"] >= (0.01 if self.config.tf32 else 1e-3):
            raise RuntimeError("invalid update or replay")
        data = self.rollout.buffer.compact()
        summary = sample_summary(self.rollout, planning=self.config.plan_branches)
        if any(metrics[k] != summary[k] for k in metrics.keys() & summary.keys()):
            raise RuntimeError("recorded branch counts disagree with collected pairs")
        metrics.update(summary)
        return dict(timestamp=timestamp, seconds=end-start, collect=self.end_collect-start,
                    precision=float32_precision_record(self.config.tf32)["effective"],
                    learn=end-self.end_collect, rows_s=metrics["rows"]/(end-start),
                    peak_mib=peak/2**20, reserved_mib=reserved/2**20, weight_change=change,
                    retries=torch.cuda.memory_stats()["num_alloc_retries"]-before,
                    prefix=float(data["prefix"].mean()), moves=int(data["cand_count"].sum()),
                    max_moves=int(data["cand_count"].max()),
                    reasoning_rows=self.rollout.reasoning_rows, **metrics)

    def gradients(self, rollout: Rollout) -> tuple[dict, dict]:
        self._advantages(rollout, 0)
        metrics = {}
        self._backward(rollout, 0, metrics)
        gradients = {}
        for name in ("actor", "critic", "aux"):
            module = getattr(self, name)
            active = {k: p.grad for k, p in module.named_parameters() if p.grad is not None}
            flat = torch.cat([g.flatten() for g in active.values()]).cpu()
            if not torch.isfinite(flat).all():
                raise FloatingPointError(f"non-finite {name} gradient")
            gradients[name] = (tuple(active), flat)
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("non-finite verification metrics")
        return gradients, metrics

    def verify(self, state: io.BytesIO, cases: dict[str, TrainConfig], *,
               learner: bool, tf32: bool) -> dict:
        """Replay the last arm's samples with the shared pre-update weights."""
        rollout, current = self.rollout, self.config
        baseline, candidate = ("fast64", "learner") if learner else ("reference", "fast64")
        with self.snapshot() as following:
            try:
                self.reset(state, cases[baseline])
                ref, metrics = self.gradients(rollout)
                values = self._values(rollout)
                self.reset(state, cases[candidate])
                fast, other = self.gradients(rollout)
                torch.testing.assert_close(self._values(rollout), values, rtol=5e-4, atol=1e-5)
                if metrics.keys() != other.keys():
                    raise RuntimeError("loss terms differ")
                delta = max(abs(metrics[k]-other[k]) for k in metrics)
                if delta >= 1e-4:
                    raise RuntimeError(f"loss mismatch {delta}")
                result = dict(verification=dict(
                    baseline=baseline, candidate=candidate, gradients=gradient_errors(ref, fast),
                    max_metric_delta=delta, rows=len(rollout.buffer),
                    **sample_summary(rollout, planning=current.plan_branches)))
                if tf32:
                    self.reset(state, cases["learner_tf32" if learner else "tf32"])
                    reduced, tf_metrics = self.gradients(rollout)
                    result["tf32_gradients"] = dict(
                        gradients=gradient_errors(fast, reduced, tf32=True), metrics=tf_metrics)
                return result
            finally:
                self.reset(following, current)


def options(argv: list[str] | None = None) -> tuple[argparse.Namespace, Borel3Config, dict[str, TrainConfig]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tables", type=int, default=4)
    parser.add_argument("--updates", type=int, choices=range(2, 9), default=5)
    parser.add_argument("--arms", nargs="+", choices=("reference", "fast16", "fast64", "tf32",
                                                     "learner", "learner_tf32", "early", "early_tf32",
                                                     "branches"),
                        default=["reference", "fast16", "fast64"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, default=Borel3Config.feedback)
    parser.add_argument("--plan-branches", action=argparse.BooleanOptionalAction, default=TrainConfig.plan_branches)
    parser.add_argument("--prioritize-close", action="store_true")
    parser.add_argument("--branch-points", type=int, default=TrainConfig.branch_points)
    parser.add_argument("--finish-share", type=float, default=TrainConfig.finish_share)
    args = parser.parse_args(argv)
    cfg = TrainConfig(seed=17, depth=0, tables=args.tables, plan_branches=args.plan_branches,
                      branch_points=args.branch_points, finish_share=args.finish_share,
                      prioritize_close=args.prioritize_close)
    cases = dict(reference=cfg, fast16=replace(cfg, fast=True),
                 fast64=replace(cfg, fast=True, batch_rows=64, batch_history=8192))
    cases["tf32"] = replace(cases["fast64"], tf32=True)
    cases["learner"] = replace(cases["fast64"], fast_learner=True)
    cases["learner_tf32"] = replace(cases["learner"], tf32=True)
    cases["early"] = replace(cases["learner"], early_exit=True)
    cases["branches"] = replace(cases["early"], batch_branches=True)
    cases["early_tf32"] = replace(cases["learner_tf32"], early_exit=True)
    return args, Borel3Config(slots=64, feedback=args.feedback), cases


def main() -> None:
    args, model, cases = options()
    torch.set_num_threads(1)
    precision = configure_float32_precision(False)
    if precision["effective"] != "ieee" or torch.cuda.device_count() != 1:
        raise ValueError("start with a single CUDA device in IEEE FP32")
    learner = any(cases[a].fast_learner for a in args.arms)
    tf32 = any(cases[a].tf32 for a in args.arms)
    probe = Probe(model, cases["reference"], "cuda")
    with args.output.open("x") as file:
        def record(kind: str, **fields) -> None:
            line = json.dumps(dict(kind=kind, **fields), allow_nan=False)
            print(line, file=file, flush=True)
            print("B3JSON", line, flush=True)

        record("config", source=source_identity()["source_sha256"], engine=engine_digest(),
               gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               initial_precision=precision, model=asdict(probe.actor.config),
               configs={arm: asdict(cases[arm]) for arm in args.arms})
        if tf32:
            if torch.cuda.get_device_capability()[0] < 8:
                raise RuntimeError("this GPU does not support TF32")
            x = torch.randn(256, 384, device="cuda")
            ieee = x @ x.T
            flags = configure_float32_precision(True)
            difference = float((x @ x.T - ieee).abs().max())
            if not difference > 0 or flags["effective"] != "tf32":
                raise RuntimeError("TF32 was not effective on the probe matrix")
            record("tf32", flags=flags, matmul_difference=difference)
            configure_float32_precision(False)
        for i in range(args.updates):
            with probe.snapshot() as state:
                # Rotate the order. Each arm sees the identical pre-update state.
                j = i % len(args.arms)
                for name in args.arms[j:] + args.arms[:j]:
                    probe.reset(state, cases[name])
                    record("step", arm=name, warmup=i == 0, **probe.measure())
                if i == 1 and args.verify:
                    checks = probe.verify(state, cases, learner=learner, tf32=tf32)
                    for kind, fields in checks.items():
                        record(kind, sample_arm=name, **fields)
        record("done")


if __name__ == "__main__":
    main()
