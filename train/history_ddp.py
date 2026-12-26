"""Data-parallel collection for the history PPO trainer (engineering lever, opt-in).

Each rank is a complete ``HistoryTrainer`` with its own environments, event store,
rollout buffer and seat-assignment RNG. All ranks start from the same random
initialization (``fresh_player(config.seed)``) and share one lineage. Every PPO
minibatch step averages the actor and critic gradients over the ranks that had a
real minibatch at that step (``all_reduce`` over gloo), clips the averaged
gradient and applies the same Adam step, so parameters stay identical across
ranks; ``update`` verifies this with a parameter checksum. Snapshots are taken
at the same updates on every rank and are therefore identical too.

Nothing else changes: full canonical candidates, full public history, FP32
(TF32 matmuls only with ``--tf32``, identical on every rank),
reward/GAE semantics and match-pinned own-lineage snapshots. The effective batch
per update is ``world_size`` times larger, so this changes training dynamics and
needs a development-curve A/B before it is used as evidence. ``world_size == 1``
delegates to the base trainer unchanged; rank 0 uses the base seeds.

Actor ranks on one GPU. To keep a single-process run's batch while spreading
its host work over W processes, give each rank ``num_envs / W`` environments and
``minibatch_matches / W`` matches and set ``ddp_global_minibatch``: each step's
rank minibatches then act as one minibatch (advantages normalized over all of
its rows, gradient = row mean over all of them). What still differs from one
process is how the random streams split (per-rank environments, seat RNG and
samplers) and that each minibatch draws the same number of matches from every
rank's shard; the data distribution is the same. Collectives run on host copies
over gloo by default, so any number of ranks may share a GPU. ``--ddp-backend ipc`` sums the gradients
on the GPUs while several ranks share each one: CUDA IPC within a GPU, NCCL
between one leader per GPU (``train.history_shared_reduce``). ``python -m train.history_ddp
--world-size W ...`` launches the ranks; rank 0 writes checkpoints to ``--output``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from infra.node_local import require_node_local
from train import history_ppo
from train.history_checkpoint_writer import periodic_checkpoints
from train.history_config import (HistoryPPOConfig, add_config_argument,
                                  build_parser as base_parser, config_from_args,
                                  resume_overrides_from_args, parse_training_args, warn_ignored_resume_args)
from train.history_losses import PreparedInputs, branch_learning
from train.history_ppo import HistoryTrainer

RANK_SEED_STRIDE = 7919
RANK_ENV_STRIDE = history_ppo.RANK_ENV_STRIDE
DDP_BACKENDS = ("gloo", "ipc")


class HistoryDDPTrainer(HistoryTrainer):
    def __init__(self, config: HistoryPPOConfig, output: str | Path, device: str = "cpu",
                 rank: int = 0, world_size: int = 1, resume: str | Path | None = None,
                 allow_source_change: bool = False,
                 resume_overrides: dict[str, Any] | None = None,
                 ddp_backend: str = "gloo",
                 allow_engine_change: bool = False) -> None:
        if ddp_backend not in DDP_BACKENDS:
            raise ValueError(f"ddp_backend must be one of {DDP_BACKENDS}, got {ddp_backend!r}")
        if world_size > 1 and not dist.is_initialized():
            raise RuntimeError("initialize torch.distributed before building a multi-rank trainer")
        if ddp_backend == "ipc":
            parsed = torch.device(device)
            if parsed.type != "cuda":
                raise ValueError(f"ddp_backend={ddp_backend!r} requires a CUDA device (got {device!r})")
            if not torch.cuda.is_available():
                raise RuntimeError(f"ddp_backend={ddp_backend!r} requires CUDA")
            if parsed.index is not None:
                torch.cuda.set_device(parsed.index)
        self.rank, self.world_size = int(rank), int(world_size)
        super().__init__(config, output, device=device, resume=resume,
                         allow_source_change=allow_source_change,
                         allow_engine_change=allow_engine_change,
                         resume_overrides=resume_overrides)
        self.ddp_backend = ddp_backend
        self.shared_reducer: Any = None
        self.router_overlap: Any = None
        self.shared_adam: Any = None
        self.shared_router: Any = None
        if self.world_size == 1:
            return
        if self.ddp_backend == "ipc":
            from train.history_shared_reduce import SharedGpuReducer
            numel = sum(p.numel() for p in self.parameters_all()) + 1
            self.shared_reducer = SharedGpuReducer(
                numel, self.device, self.rank, self.world_size,
                fused_local_sum=self.config.ddp_fused_local_sum)
            if self.config.ddp_overlap_router:
                from train.history_router_reduce import RouterGradientOverlap
                self.router_overlap = RouterGradientOverlap(
                    self.shared_reducer, self.actor, self.parameters_all())
            if (self.config.ddp_shared_adam
                    and all(len(peers) > 1 for peers in self.shared_reducer.groups.values())):
                from train.history_shared_adam import SharedAdam
                self.shared_adam = SharedAdam(self.shared_reducer)
            if (self.config.ddp_shared_router
                    and all(len(peers) > 1 for peers in self.shared_reducer.groups.values())):
                from train.history_shared_router import SharedRouter
                self.shared_router = SharedRouter(self.shared_reducer,
                                                  reserve_slots=self.config.rollout_reserve_slots)
        self.check_precision()
        config = self.config
        if self.rank:
            # The base trainer already seeded this rank's environment. The collector
            # holds the generator and population by reference, so reseed them in place.
            updates = int(self.progress["updates"])
            offset = RANK_SEED_STRIDE * self.rank + 1000 * updates
            self.rng = np.random.default_rng(config.seed + offset)
            self.generator.manual_seed(config.seed + offset)
            self.population.rng = np.random.default_rng(config.seed + 17 + offset)
            # Only the writer's local seat and decision history was saved.
            # Archive events are shared, so keep those counters intact.
            self.population.seat_matches.clear()
            self.population.decisions.clear()
        self.write_manifest(distributed=self.distributed_settings())
        self.population_event(dict(event="ddp", rank=self.rank, world_size=self.world_size,
                                   lineage=self.lineage, resumed=resume is not None,
                                   ddp_backend=self.ddp_backend))
        self.check_synchronized()

    # -- collectives --------------------------------------------------------------

    def _resolve_lineage(self, seed: int, saved: str | None) -> str:
        lineage = super()._resolve_lineage(seed, saved)
        if self.world_size == 1:
            return lineage
        shared = [lineage]
        dist.broadcast_object_list(shared, src=0)
        if saved is not None and shared[0] != saved:
            raise RuntimeError("ranks resumed different lineages")
        return shared[0]

    def trim_cuda_cache(self, point: str, trims: dict[str, dict]) -> None:
        reducer = self.shared_reducer
        if (point == "after_learn" and self.config.ddp_coordinated_trim
                and reducer is not None and len(reducer.groups) < self.world_size):
            # All ranks have synchronized the learner stream at this point.
            start = time.perf_counter()
            trims[point] = reducer.trim_allocator()
            trims[point]["seconds"] = time.perf_counter() - start
        else:
            super().trim_cuda_cache(point, trims)

    def distributed_settings(self) -> dict[str, Any]:
        """Record the process layout and requested NCCL setting, not a guessed transport."""
        info = dict(rank=self.rank, world_size=self.world_size, ddp_backend=self.ddp_backend)
        reducer = self.shared_reducer
        if reducer is not None:
            info["gpu_leaders"] = reducer.leaders
            if len(reducer.leaders) > 1:
                info["nccl_version"] = torch.cuda.nccl.version()
                info["nccl_shm_use_cuda_memcpy"] = os.getenv("NCCL_SHM_USE_CUDA_MEMCPY")
        return info

    def parameters_all(self) -> list[torch.nn.Parameter]:
        return [*self.actor.parameters(), *self.critic.parameters()]

    def check_precision(self) -> None:
        """Every rank runs the same FP32 precision: one rank's environment cannot
        quietly differ from the others' (the ``tf32`` flag itself is shared)."""
        record = self.float32_precision
        override = record["nvidia_tf32_override"]
        local = torch.tensor([record["effective"] == "tf32", record["tf32_matmul"],
                              -1 if override is None else override == "0"], dtype=torch.long)
        high, low = local.clone(), local.clone()
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        if not torch.equal(high, low):
            raise RuntimeError(f"data-parallel ranks run different FP32 precisions "
                               f"(this rank: {record})")

    def check_synchronized(self) -> None:
        local = torch.stack([p.detach().sum(dtype=torch.float64) for p in self.parameters_all()]).cpu()
        # max(-x) = -min(x). Send both bounds in a single Gloo collective.
        # A nonfinite sum must fail on every rank, even if MAX would ignore a NaN.
        bounds = torch.stack((local, -local))
        bounds.masked_fill_(~torch.isfinite(bounds), torch.inf)
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
        if not torch.equal(bounds[0], -bounds[1]):
            raise RuntimeError("data-parallel ranks diverged: parameter checksum mismatch")

    def close_reducer(self) -> None:
        """Release IPC-backed gradients together, after normal completion."""
        if getattr(self, "router_overlap", None) is not None:
            self.router_overlap.close()
            self.router_overlap = None
        if getattr(self, "shared_router", None) is not None:
            self.shared_router.close(self.collector.snapshot_heads)
            self.collector.shared_router = self.collector.snapshot_heads = self.shared_router = None
        if getattr(self, "shared_adam", None) is not None:
            self.shared_adam.close()
            self.shared_adam = None
        if self.shared_reducer is not None:
            for p in self.parameters_all():
                p.grad = None
            self.shared_reducer.close()
            self.shared_reducer = None

    def reduce_gradients(self, real: bool) -> int:
        """Average the gradients of ranks that had a real minibatch; returns that count."""
        if self.world_size == 1:
            return super().reduce_gradients(real)
        if self.router_overlap is not None:
            return self.router_overlap.average(real)
        params = self.parameters_all()
        if self.ddp_backend == "ipc":
            return self.shared_reducer.average_gradients(params, real)
        return self._gloo_average(params, int(real))

    def reduce_critic(self, rows: int) -> int:
        """Reduce only the critic, including padding and unequally sized minibatches."""
        if self.world_size == 1:
            return rows
        weight = rows if self.config.ddp_global_minibatch else int(rows > 0)
        # A synthesized zero gradient would still advance Adam's Q moments.
        params = [p for name, p in self.critic.named_parameters() if not name.startswith("cv_head.")]
        return self._gloo_average(params, weight)

    @staticmethod
    def _gloo_average(params: list[torch.nn.Parameter], weight: int) -> int:
        flat = torch.cat([(p.grad if (weight and p.grad is not None) else torch.zeros_like(p)).reshape(-1)
                          for p in params] + [torch.ones(1, dtype=params[0].dtype, device=params[0].device)
                                              * float(bool(weight))])
        # Reduced on a host copy: gloo on CUDA tensors is not relied upon, so
        # several ranks can share one GPU.
        host = flat.cpu()
        if weight > 1:
            host.mul_(weight)
        dist.all_reduce(host)
        count = int(round(float(host[-1])))
        if count == 0:
            return 0
        # The division allocates a fresh tensor, so each gradient can be a view
        # of its slice instead of a per-parameter copy; clip_grad_norm_ scales
        # the views in place over disjoint slices.
        flat = host[:-1].to(flat.device) / count
        begin = 0
        for p in params:
            n = p.numel()
            p.grad = flat[begin:begin + n].view_as(p)
            begin += n
        return count

    def _advantage_totals(self, batches: list[np.ndarray | None]) -> np.ndarray:
        """Sum counts and first/second moments, keeping every optimizer step separate.

        The buffer's advantages are fixed throughout learning. One CPU collective
        can normalize all the minibatches in this epoch before the first backward.
        """
        branches = branch_learning(self.config)
        totals = np.zeros((len(batches), 5 if branches else 4), np.float64)
        for i, rows in enumerate(batches):
            if rows is not None:
                advantage = self.buffer.advantage[rows].astype(np.float64)
                totals[i, :4] = len(advantage), advantage.sum(), np.square(advantage).sum(), 1.0
                if branches:
                    totals[i, 4] = self.branch_pairs(rows)
        if len(batches):
            dist.all_reduce(torch.from_numpy(totals))
        return totals

    def global_minibatch(self, rows: np.ndarray | None, total: np.ndarray | None = None) -> float:
        """With ``ddp_global_minibatch``, treat the union of this step's rank
        minibatches as one minibatch: set the advantage moments over all of its
        rows and return this rank's loss weight, so that the gradient average in
        ``reduce_gradients`` equals the gradient of the row mean over the union.
        Otherwise each rank normalizes locally and has weight 1. All ranks
        must agree on whether to pass precomputed global statistics.
        """
        if not self.config.ddp_global_minibatch:
            return 1.0
        if total is None:
            total = self._advantage_totals([rows])[0]
        n, first, second, ranks = (float(x) for x in total[:4])
        if rows is None or n == 0:
            return 1.0
        if n > 1:
            mean = first / n
            std = math.sqrt(max(second - n * mean * mean, 0.0) / (n - 1))
            self.advantage_moments = (mean, std)
        return len(rows) * ranks / n

    # -- learning: the base PPO loop with collective hooks -------------------------

    def collect(self):
        if self.shared_router is not None:
            self.shared_router.prepare(self.population, self.collector.snapshot_heads)
            self.collector.shared_router = self.shared_router
        return super().collect()

    def collective(self) -> bool:
        return self.world_size > 1

    def epoch_batches(self, samples: int):
        """This rank's minibatches, padded with ``None`` to the longest rank's count
        so every rank takes the same optimizer steps."""
        if self.world_size == 1:
            return super().epoch_batches(samples)
        batches = list(self.minibatches()) if samples else []
        longest = torch.tensor([len(batches)], dtype=torch.long)
        dist.all_reduce(longest, op=dist.ReduceOp.MAX)
        batches.extend([None] * (int(longest) - len(batches)))
        if not self.config.ddp_global_minibatch and not branch_learning(self.config):
            return ((rows, None) for rows in batches)
        totals = self._advantage_totals(batches)
        self.learn_mark("advantage_reduce")
        return zip(batches, totals, strict=True)

    def backward_minibatch(self, rows: np.ndarray | None, totals: np.ndarray | None = None, *,
                           prepared: PreparedInputs | None = None
                           ) -> dict[str, torch.Tensor] | None:
        if self.world_size == 1:
            return super().backward_minibatch(rows, prepared=prepared)
        branches = branch_learning(self.config)
        if branches and totals is None:
            totals = self._advantage_totals([rows])[0]
        scale = self.global_minibatch(rows, totals)
        if rows is None:
            return None
        try:
            # Row scaling multiplies this rank's gradient by scale, then
            # reduce_gradients divides by the number of non-padding ranks.
            # Cancel both factors for the sum over sparse branch pairs.
            density = None
            if branches:
                ranks, pairs = totals[3:5]
                density = float(pairs * scale / (ranks * len(rows)))
            return self._accumulate_chunks(rows, scale=scale, branch_pairs_per_row=density,
                                           prepared=prepared)
        finally:
            self.advantage_moments = None

    def learn(self) -> dict[str, Any]:
        if getattr(self, "shared_adam", None) is None:
            return super().learn()
        with self.shared_adam.interval():
            return super().learn()

    def update(self) -> dict[str, Any]:
        line = super().update()
        if self.world_size > 1:
            self.check_synchronized()
        return line

    def extend_metrics(self, line: dict[str, Any]) -> None:
        if self.world_size == 1:
            return
        if self.router_overlap is not None:
            line["router_reductions"] = self.router_overlap.counts.copy()
        # Lineage counters count every rank's data, so that a checkpoint (rank 0)
        # and a resume with another world size continue the same totals.
        local = torch.tensor([line["update_samples"], line["step_decisions"],
                              line["step_rounds"], line["step_learner_rows"],
                              line["step_matches"], line["step_snapshot_decisions"],
                              line["step_snapshot_seat_matches"]], dtype=torch.float64)
        totals = local.clone()
        dist.all_reduce(totals)
        for key, index in (("samples", 0), ("decisions", 1), ("rounds", 2),
                           ("learner_rows", 3), ("matches", 4)):
            self.progress[key] += int(totals[index]) - int(local[index])
        line.update(decisions=self.progress["decisions"], rounds=self.progress["rounds"],
                    matches=self.progress["matches"])
        local_update = float(line["collect_seconds"]) + float(line["learn_seconds"])
        if "branch" in line:
            local_update += line["branch"]["seconds"]
        slowest = torch.tensor([line["collect_seconds"], line["learn_seconds"], local_update],
                               dtype=torch.float64)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        line["global_update_samples"] = int(totals[0])
        line["global_step_decisions"] = int(totals[1])
        line["global_step_rounds"] = int(totals[2])
        line["global_step_snapshot_decisions"] = int(totals[5])
        line["global_step_snapshot_seat_matches"] = int(totals[6])
        line["population"]["counts_since_update"] = self.session_first_update if self.rank else 0
        line["global_decisions"] = self.progress["decisions"]
        line["global_collect_seconds"] = float(slowest[0])
        line["global_learn_seconds"] = float(slowest[1])
        line["global_update_seconds"] = float(slowest[2])
        line["global_decisions_per_sec"] = float(totals[1]) / max(float(slowest[0]), 1e-9)
        line["global_update_decisions_per_sec"] = float(totals[1]) / max(float(slowest[2]), 1e-9)
        line["world_size"] = self.world_size
        line["ddp_backend"] = self.ddp_backend
        if self.config.critic_calibration and "critic_calibration" in line:
            cal = line["critic_calibration"]
            cal_totals = torch.zeros((len(self.CALIBRATION_BUCKETS), 3), dtype=torch.float64)
            for i, (label, _, _) in enumerate(self.CALIBRATION_BUCKETS):
                bucket = cal[label]
                n = int(bucket["count"])
                if n:
                    cal_totals[i, 0] = n
                    cal_totals[i, 1] = float(bucket["mse"]) * n
                    cal_totals[i, 2] = float(bucket["signed_error"]) * n
            dist.all_reduce(cal_totals)
            merged: dict[str, dict[str, Any]] = {}
            for i, (label, _, _) in enumerate(self.CALIBRATION_BUCKETS):
                n = int(round(float(cal_totals[i, 0])))
                merged[label] = {
                    "count": n,
                    "mse": float(cal_totals[i, 1] / n) if n else None,
                    "signed_error": float(cal_totals[i, 2] / n) if n else None,
                }
            line["critic_calibration"] = merged

    def run(self) -> None:
        if self.world_size == 1:
            return super().run()
        with periodic_checkpoints(self) as after_update:
            while self.progress["updates"] < self.config.updates:
                # A stop seen by any rank stops every rank at the same update;
                # otherwise the others would wait in a collective forever.
                flag = torch.tensor([float(self.stop_requested)])
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                if float(flag):
                    break
                line = self.update()
                if self.rank == 0:
                    keys = ("update", "global_decisions", "global_update_samples", "policy_loss",
                            "entropy", "global_decisions_per_sec", "mean_prefix")
                    print(json.dumps({k: line[k] for k in keys}), flush=True)
                    after_update()
        if self.rank == 0:
            self.save()
        dist.barrier()


# ---- CLI: W ranks as local processes, e.g. several actor ranks on one GPU --------

def rank_output(output: str | Path, rank: int) -> Path:
    """Rank 0 writes checkpoints and metrics to ``output`` itself, so tools that
    read a single-process run's directory work unchanged; rank r > 0 logs to
    ``output/rank-r``."""
    return Path(output) if rank == 0 else Path(output) / f"rank-{rank}"


def cuda_index(device: str) -> int | None:
    """The CUDA device index to select in a rank, or None (CPU, or bare "cuda"
    on the default device; ``torch.cuda.set_device`` rejects an index-less device)."""
    parsed = torch.device(device)
    return parsed.index if parsed.type == "cuda" else None


def rank_cuda_index(device: str, rank: int, spread_gpus: bool, gpu_count: int) -> int | None:
    """The CUDA index a rank selects. With ``spread_gpus`` and a bare ``cuda`` device the
    ranks take the visible GPUs in turn (rank r -> r % gpu_count); an explicit ``cuda:N``
    is kept for every rank. The device itself stays bare ``cuda`` (the current device)
    so the rollout/learner device comparisons in the trainer are unchanged."""
    index = cuda_index(device)
    if spread_gpus and index is None and torch.device(device).type == "cuda":
        return rank % max(1, gpu_count)
    return index


def _rank_main(rank: int, world: int, port: int, argv: list[str]) -> None:
    require_node_local(f"history rank {rank}")
    args = parse_training_args(build_parser(), argv)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        index = rank_cuda_index(args.device, rank, args.spread_gpus,
                                torch.cuda.device_count() if torch.cuda.is_available() else 0)
        if index is not None:
            torch.cuda.set_device(index)
        trainer = HistoryDDPTrainer(config_from_args(args), rank_output(args.output, rank),
                                    device=args.device, rank=rank, world_size=world,
                                    resume=args.resume,
                                    allow_source_change=args.allow_source_change,
                                    allow_engine_change=args.allow_engine_change,
                                    resume_overrides=resume_overrides_from_args(args),
                                    ddp_backend=args.ddp_backend)
        if rank == 0:
            warn_ignored_resume_args(args, trainer.config)

        def stop(signum, frame):
            trainer.stop_requested = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        history_ppo.run_profiled(trainer, rank)
        trainer.close_reducer()
    finally:
        dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = base_parser()
    parser.description = ("History PPO over --world-size local ranks. --num-envs, "
                          "--num-threads and --minibatch-matches are per rank.")
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--spread-gpus", action="store_true",
                        help="with --device cuda, rank r uses visible GPU r %% device_count "
                             "(with --ddp-backend gloo collectives stay on host copies)")
    parser.add_argument("--ddp-backend", choices=DDP_BACKENDS, default="gloo",
                        help="gradient all-reduce backend: gloo (default, host copies, "
                             "multiple ranks may share a GPU) or ipc (GPU sum with several "
                             "ranks per GPU: CUDA IPC within a GPU, NCCL between GPUs)")
    add_config_argument(parser, "ddp_global_minibatch")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.world_size < 1:
        raise SystemExit("--world-size must be positive")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = mp.get_context("spawn")
    ranks = [context.Process(target=_rank_main, args=(r, args.world_size, port, argv),
                             name=f"history-rank-{r}") for r in range(args.world_size)]
    for process in ranks:
        process.start()

    def forward(signum, frame):
        for process in ranks:
            if process.is_alive():
                os.kill(process.pid, signal.SIGTERM)
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    # If any rank fails, the others would block in a collective: stop them all.
    failed = False
    while any(p.is_alive() for p in ranks):
        for process in ranks:
            process.join(timeout=1.0)
            if process.exitcode not in (None, 0) and not failed:
                failed = True
                print(f"{process.name} exited with {process.exitcode}; terminating all ranks",
                      file=sys.stderr, flush=True)
                for other in ranks:
                    if other.is_alive():
                        other.kill()
    return 0 if not failed and all(p.exitcode == 0 for p in ranks) else 1


if __name__ == "__main__":
    sys.exit(main())
