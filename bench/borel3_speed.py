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
from pathlib import Path
import time

import torch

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
        stream.seek(0)
        # Only the in-memory buffer created above is accepted.
        states, self.version, self.samples, tables, rng, sampler = torch.load(stream, weights_only=False)
        for module, state in zip((self.actor, self.critic, self.aux, self.optimizer), states):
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
        digest = hashlib.sha256()
        for key in ("env", "match", "round", "seat", "prefix", "obs", "cand_count", "cand", "chosen"):
            digest.update(data[key].tobytes())
        digest.update(bytes(self.rollout.depths))
        for row, pair in sorted(self.rollout.pairs.items()):
            digest.update(repr((row, pair.actions, pair.futures)).encode())
        return dict(timestamp=timestamp, seconds=end-start, collect=self.end_collect-start,
                    precision=float32_precision_record(self.config.tf32)["effective"],
                    learn=end-self.end_collect, rows_s=metrics["rows"]/(end-start),
                    peak_mib=peak/2**20, reserved_mib=reserved/2**20, weight_change=change,
                    retries=torch.cuda.memory_stats()["num_alloc_retries"]-before,
                    prefix=float(data["prefix"].mean()), moves=int(data["cand_count"].sum()),
                    max_moves=int(data["cand_count"].max()), trajectory=digest.hexdigest(),
                    reasoning_rows=self.rollout.reasoning_rows, **metrics)

    def gradients(self, rollout: Rollout) -> tuple[dict, dict]:
        self._advantages(rollout, 0)
        metrics = {}
        self._backward(rollout, 0, metrics)
        gradients = {}
        for name in ("actor", "critic", "aux"):
            module = getattr(self, name)
            gradients[name] = torch.cat([w.grad.flatten() for w in module.parameters()
                                         if w.grad is not None]).cpu()
        return gradients, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tables", type=int, default=4)
    parser.add_argument("--updates", type=int, choices=range(2, 9), default=5)
    parser.add_argument("--arms", nargs="+", choices=("reference", "fast16", "fast64", "tf32",
                                                     "learner", "learner_tf32", "early", "early_tf32"),
                        default=["reference", "fast16", "fast64"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    precision = configure_float32_precision(False)
    if precision["effective"] != "ieee" or torch.cuda.device_count() != 1:
        raise ValueError("start with a single CUDA device in IEEE FP32")
    cfg = TrainConfig(seed=17, depth=0, tables=args.tables)
    cases = dict(reference=cfg, fast16=replace(cfg, fast=True),
                 fast64=replace(cfg, fast=True, batch_rows=64, batch_history=8192))
    cases["tf32"] = replace(cases["fast64"], tf32=True)
    cases["learner"] = replace(cases["fast64"], fast_learner=True)
    cases["learner_tf32"] = replace(cases["learner"], tf32=True)
    cases["early"] = replace(cases["learner"], early_exit=True)
    cases["early_tf32"] = replace(cases["learner_tf32"], early_exit=True)
    learner = any(cases[a].fast_learner for a in args.arms)
    tf32 = any(cases[a].tf32 for a in args.arms)
    probe = Probe(Borel3Config(slots=64), cfg, "cuda")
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
                    # Outside timing, use exactly the same second-round samples,
                    # including prior-round summary gradients and branch targets.
                    following = probe.snapshot()
                    rollout = probe.rollout
                    baseline, candidate = ("fast64", "learner") if learner else ("reference", "fast64")
                    probe.reset(state, cases[baseline])
                    ref, metrics = probe.gradients(rollout)
                    values = probe._values(rollout)
                    probe.reset(state, cases[candidate])
                    fast, other = probe.gradients(rollout)
                    torch.testing.assert_close(probe._values(rollout), values, rtol=5e-4, atol=1e-5)
                    errors = {}
                    for key, a in ref.items():
                        b = fast[key]
                        torch.testing.assert_close(a, b, rtol=5e-4, atol=1e-5)
                        errors[key] = dict(max_abs=float((a-b).abs().max()),
                                           relative_l2=float((a-b).norm()/a.norm()))
                    delta = max(abs(metrics[k]-other[k]) for k in metrics)
                    if delta >= 1e-4:
                        raise RuntimeError(f"loss mismatch {delta}")
                    record("verification", baseline=baseline, candidate=candidate,
                           gradients=errors, max_metric_delta=delta,
                           rows=len(rollout.buffer))
                    if tf32:
                        probe.reset(state, cases["learner_tf32" if learner else "tf32"])
                        reduced, tf_metrics = probe.gradients(rollout)
                        stats = {}
                        for key, a in fast.items():
                            b = reduced[key]
                            stats[key] = dict(cosine=float(torch.cosine_similarity(a, b, dim=0)),
                                              relative_l2=float((a-b).norm()/a.norm()))
                        record("tf32_gradients", gradients=stats, metrics=tf_metrics)
                    probe.reset(following, cases[name])
                    following.close()
        record("done")


if __name__ == "__main__":
    main()
