"""Paired cold starts for algorithm experiments. Use torchrun for multiple GPUs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from infra.history_artifacts import engine_digest, source_identity
from train.history_config import HistoryPPOConfig, add_config_argument, config_dict

COMMON = ("amp_bf16", "fast_masked_attention", "fp8_ffn", "rollout_async_env", "rollout_lanes",
          "optimizer", "actor_epochs", "critic_epochs", "critic_replay_updates")
BOREL2 = ("microbatch_adaptive", "microbatch_candidates", "ddp_shared_snapshots",
          "q_cv", "q_cv_auto_alpha", "q_cv_frozen_lag", "snapshot_static_aux")

ARMS = {
    "baseline": {},
    "a1c2": dict(actor_epochs=1, critic_epochs=2),
    "a1c3": dict(actor_epochs=1, critic_epochs=3),
    "muon": dict(optimizer="muon"),
    "replay": dict(critic_replay_updates=2),
    "paired": dict(paired_branch_points=4),
}
SNAPSHOT_ARMS = {"baseline": .5, "snap25": .25, "snap20": .2}
METRICS = ("approx_kl", "explained_variance", "actor_grad_norm", "critic_grad_norm",
           "paired_branch_seconds", "paired_branch_points", "paired_branch_var_ratio")


def build(args, arm: str, rank: int, world: int, device: torch.device):
    switches = (dict(snapshot_probability=SNAPSHOT_ARMS[arm])
                if args.snapshot_sweep else ARMS[arm])
    if arm == "paired":
        switches = dict(paired_branch_points=args.paired_branch_points)
    switches = {**args.options, **switches}
    smoke = device.type == "cpu"
    if args.model == "borel3":
        from train.borel3.ppo import Borel3Config, TrainConfig, Trainer
        model = Borel3Config(width=32, head_dim=16, move_width=16) if smoke else Borel3Config()
        minimum = max(args.rollout_lanes, 2 if args.rollout_async_env else 1)
        cfg = TrainConfig(seed=args.seed + rank, tables=args.tables or (minimum if smoke else 16),
                          fast=not smoke, fast_learner=not smoke, **switches)
        trainer = Trainer(model, cfg, str(device))
        trainer.diagnostics = True
        return trainer, asdict(model)
    from train.history_ddp import HistoryDDPTrainer
    total = args.updates + args.warmup
    if smoke:
        cfg = HistoryPPOConfig(seed=args.seed, updates=total, width=32, layers=1, heads=4,
                               num_envs=args.tables or 4, steps_per_update=90, num_threads=1,
                               minibatch_matches=4, ddp_global_minibatch=world > 1)
    else:
        from scripts.velocity.borel2_run import recipe
        cfg = replace(recipe(args.seed, total, world), microbatch_matches=4, balance_candidates=False)
        if args.tables:
            cfg = replace(cfg, num_envs=args.tables)
    if smoke and (args.q_cv or args.snapshot_static_aux):
        switches.update(snapshot_greedy=True, critic_rank_layers=1, critic_rank_width=32,
                        critic_rank_heads=4, aux_heads="belief", aux_coef=.1)
    if args.ddp_shared_snapshots:
        switches.update(rollout_router_columns=True)
    cfg = replace(cfg, **switches)
    root = args.output / arm / f"rank-{rank}"
    trainer = HistoryDDPTrainer(cfg, root, str(device), rank=rank, world_size=world,
                                ddp_backend=args.ddp_backend)
    return trainer, asdict(cfg.policy_config())


def measure(args, arm: str, rank: int, world: int, device: torch.device) -> dict:
    gc.collect()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
    trainer, model = build(args, arm, rank, world, device)
    if args.snapshot_sweep:
        # Otherwise cold tables can play the entire timed interval without a snapshot.
        trainer._snapshot_population(0)
    for _ in range(args.warmup):
        trainer.update()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    if args.snapshot_sweep:
        before = trainer.population.seat_matches.copy()
    start = time.perf_counter()
    rows = []
    for _ in range(args.updates):
        line = trainer.update()
        rows.append(dict(samples=line.get("rows", line.get("update_samples")),
                         **{k: line.get(k) for k in METRICS}))
        if args.snapshot_sweep:
            rows[-1].update(learner_rows=line["step_learner_rows"],
                            collect_seconds=line.get("global_collect_seconds", line["collect_seconds"]),
                            learn_seconds=line.get("global_learn_seconds", line["learn_seconds"]))
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = dict(rank=rank, seed=trainer.config.seed, wall_seconds=elapsed, updates=rows,
                  vram_peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                  device=torch.cuda.get_device_name(device) if cuda else "cpu")
    if args.snapshot_sweep:
        seats = trainer.population.seat_matches - before
        result.update(seats=sum(seats.values()), snapshot_seats=sum(seats.values()) - seats[0])
    if args.model == "borel2":
        trainer.collector.close()
        trainer.close_reducer()
    ranks = [result]
    if world > 1:
        ranks = [None] * world
        dist.all_gather_object(ranks, result)
    elapsed = max(r["wall_seconds"] for r in ranks)
    all_rows = [row for r in ranks for row in r["updates"]]
    samples = sum(row["samples"] for row in all_rows)
    summary = {}
    if args.snapshot_sweep:
        total = sum(r["seats"] for r in ranks)
        frozen = sum(r["snapshot_seats"] for r in ranks)
        summary.update(seconds_per_update=elapsed / args.updates,
                       learner_rows_per_update=sum(r["learner_rows"] for r in all_rows) / args.updates,
                       learner_samples_per_second=samples / elapsed,
                       snapshot_seat_share=frozen / total if total else None,
                       assigned_seats=total)
        for key in ("collect_seconds", "learn_seconds"):
            summary[key] = statistics.fmean(r[key] for r in all_rows)
    for key in METRICS:
        values = [row[key] for row in all_rows if row[key] is not None]
        summary[key] = statistics.fmean(values) if values else None
    return dict(arm=arm, wall_seconds=elapsed, samples=samples, samples_per_hour=3600 * samples / elapsed,
                vram_peak_bytes=max(r["vram_peak_bytes"] for r in ranks), **summary,
                config=config_dict(trainer.config), architecture=model, ranks=ranks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("borel2", "borel3"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ddp-backend", choices=("gloo", "ipc"), default="gloo")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--tables", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--paired-branch-points", type=int, default=4)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--arms", nargs="+", choices=ARMS)
    selection.add_argument("--snapshot-sweep", action="store_true",
                           help="Borel 2 only: compare 0.5, 0.25 and 0.2 with a frozen initial player")
    for key in COMMON + BOREL2:
        add_config_argument(parser, key)
    args = parser.parse_args(argv)
    if args.snapshot_sweep and args.model != "borel2":
        parser.error("--snapshot-sweep requires Borel 2")
    args.arms = list(SNAPSHOT_ARMS) if args.snapshot_sweep else args.arms or list(ARMS)
    args.options = {k: getattr(args, k) for k in COMMON + BOREL2
                    if getattr(args, k) != parser.get_default(k)}
    if args.model == "borel3" and args.options.keys() & set(BOREL2):
        parser.error("Borel 2 options are not available for Borel 3")
    if args.ddp_shared_snapshots and args.ddp_backend != "ipc":
        parser.error("shared snapshots require a CUDA IPC run")
    if (args.warmup < 0 or args.updates < 1 or args.seed < 0 or args.paired_branch_points < 1
            or (args.tables is not None and args.tables < 1)):
        parser.error("invalid seed, budget or update count")
    if args.ddp_backend == "ipc" and (args.model != "borel2" or args.device != "cuda"):
        parser.error("IPC is a Borel 2 CUDA backend")
    torch.set_num_threads(1)
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()
        mode = "ddp" if args.model == "borel2" else "independent_seeds"
        receipt = dict(snapshot_sweep=args.snapshot_sweep, model=args.model, seed=args.seed, warmup=args.warmup, updates=args.updates,
                       world_size=world, mode=mode, smoke=device.type == "cpu", torch=torch.__version__,
                       source=source_identity(), engine_digest=engine_digest(),
                       ddp_backend=args.ddp_backend if args.model == "borel2" else None,
                       action_set="full_face_multisets_v2", arms=[])
        for arm in dict.fromkeys(["baseline", *args.arms]):
            row = measure(args, arm, rank, world, device)
            receipt["arms"].append(row)
            base = receipt["arms"][0]["samples_per_hour"]
            row["throughput_ratio"] = row["samples_per_hour"] / base if base else None
            if rank == 0:
                path = args.output / "receipt.json"
                path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                print(arm, row["samples_per_hour"], flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
