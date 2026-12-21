"""Benchmark Borel 2 PPO updates from a common seed.

Full scale uses 128 environments per rank and a fixed synthetic pool of 20
snapshot identities sharing the initial policy weights. This exercises the
snapshot workload without training or importing another lineage. Timings are
the trainer's collect and learn times with synchronized phase diagnostics.
Profiled updates are extra and excluded from the measured samples.

Example (with CUDA MPS already active for shared-GPU ranks):
    PYTHONPATH=python:oracle:. python -m bench.borel2_gpu_bench \
        --scale full --device cuda --world-size 2 --arms ref b1_flags --output l4.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import fields, replace
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import torch

from bench.history_dispatch import Dispatches
from bench.history_steady_breakdown import (
    CUDA_MEMORY_KEYS, MERGED_FLAGS, compatible_speed_flags, fresh_borel2_config,
    profiler_events, top_ops,
)
from train.history_config import HistoryPPOConfig, config_dict
from train.history_ddp import rank_output
from train.history_model import save_history_checkpoint
from train.history_ppo import (
    CPROFILE_ENV, TORCH_PROFILE_ENV, TORCH_PROFILE_UPDATES_ENV, HistoryTrainer,
)
from train.history_transfers import configure_float32_precision

ARMS = ("ref", "b1_flags", "b2_opt_ieee", "b2_opt_tf32")
PHASE_KEYS = {"phase_seconds": "collection_phase_seconds",
              "learn_phase_seconds": "learn_phase_seconds"}


def arm_config(base: HistoryPPOConfig, arm: str, device: str) -> HistoryPPOConfig:
    if arm == "ref":
        return base
    flags: dict[str, Any] = compatible_speed_flags(device)
    if arm in ("b2_opt_ieee", "b2_opt_tf32"):
        flags.update(dict.fromkeys(MERGED_FLAGS, True))
        flags.update(rollout_grouped_router=device == "cuda", tf32=arm == "b2_opt_tf32",
                     balance_candidates=True, microbatch_candidates=22000, microbatch_matches=8)
    try:
        return replace(base, **flags)
    except ValueError as exc:
        raise ValueError(f"{arm}: {exc}") from exc


def seed_pool(base: HistoryPPOConfig, output: Path, device: str) -> dict[str, Any]:
    """Build a compact scratch checkpoint with 4 recent and 16 archived slots."""
    trainer = HistoryTrainer(base, output, device="cpu")
    identity = trainer.population.snapshot(1)
    payload = trainer.payload()
    pool = payload["population"]
    snapshot = pool["snapshots"][identity]
    size = base.population_recent + base.population_archive_size
    pool.update(archive=list(range(1, base.population_archive_size + 1)), next_id=size + 1,
                snapshots={i: dict(metadata=dict(snapshot["metadata"], identity=i, update=0),
                                   model=snapshot["model"])
                           for i in range(1, size + 1)})
    if device == "cuda":
        generator = torch.Generator(device=device).manual_seed(base.seed)
        payload["rng"].update(sampler=generator.get_state(), sampler_device=device)
    return payload


def run_ddp(cfg: HistoryPPOConfig, output: Path, args: argparse.Namespace,
            checkpoint: Path | None, profile_index: int) -> None:
    command = [sys.executable, "-m", "train.history_ddp",
               "--output", str(output), "--device", args.device,
               "--world-size", str(args.world_size), "--ddp-backend", "ipc",
               "--ddp-global-minibatch"]
    if args.spread_gpus:
        command.append("--spread-gpus")
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if not f.metadata["cli"] or value == f.default:
            continue
        command.append("--" + f.name.replace("_", "-"))
        if f.type != "bool":
            command.append(str(value))
    if checkpoint:
        command.extend(("--resume", str(checkpoint)))
    env = os.environ.copy()
    for key in (CPROFILE_ENV, TORCH_PROFILE_ENV, TORCH_PROFILE_UPDATES_ENV):
        env.pop(key, None)
    if args.profile_ops:
        env[TORCH_PROFILE_ENV] = str(output / "ops")
        env[TORCH_PROFILE_UPDATES_ENV] = str(profile_index)
    subprocess.run(command, env=env, check=True, stdout=sys.stderr)


def operator_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for event in events:
        if event["name"].startswith("aten::"):
            counts[event["name"]] += event["count"]
    return dict(count_source="profiler_aten_events", aten_dispatches=sum(counts.values()),
                aten_counts=dict(counts.most_common()),
                top_ops=top_ops(events))


def run_single(cfg: HistoryPPOConfig, output: Path, args: argparse.Namespace,
               checkpoint: Path | None, profile_index: int
               ) -> tuple[int, dict[str, Any] | None]:
    trainer = HistoryTrainer(cfg, output, device=args.device, resume=checkpoint)
    initial_retries = 0
    if args.device == "cuda":
        initial_retries = torch.cuda.memory_stats(trainer.device).get("num_alloc_retries", 0)
    for _ in range(profile_index):
        trainer.update()
    if not args.profile_ops:
        return initial_retries, None
    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler, Dispatches() as dispatches:
        trainer.update()
    return initial_retries, dict(count_source="torch_dispatch",
                                 aten_dispatches=dispatches.ops.total(),
                                 aten_counts=dict(dispatches.ops.most_common()),
                                 top_ops=top_ops(profiler_events(profiler)))


def update_metrics(rows: list[dict], retries: list[int], gpus: int) -> dict[str, Any]:
    first = rows[0]
    collect = first.get("global_collect_seconds", first["collect_seconds"])
    learn = first.get("global_learn_seconds", first["learn_seconds"])
    update = first.get("global_update_seconds", collect + learn)
    decisions = sum(row["step_decisions"] for row in rows)
    learner_rows = sum(row["step_learner_rows"] for row in rows)
    samples = sum(row["update_samples"] for row in rows)
    result = dict(update_seconds=update, collect_seconds=collect, learn_seconds=learn,
                  decisions_per_sec=decisions / collect, learn_decisions_per_sec=samples / learn,
                  update_decisions_per_sec=decisions / update,
                  population_snapshots=max(row["population"]["resident_snapshots"] for row in rows),
                  single_gpu_hours_per_1b_decisions=(1e9 * update * gpus / (3600 * decisions)
                                                     if gpus else None),
                  cuda_alloc_retries=sum(retries))
    for key in ("mean_prefix", "mean_effective_prefix"):
        result[key] = (sum(row[key] * row["step_learner_rows"] for row in rows)
                       / max(learner_rows, 1))
    for key in CUDA_MEMORY_KEYS.keys() - {"cuda_alloc_retries"}:
        result[key] = max(row[key] for row in rows)
        result[f"max_rank_{key}"] = result[key]
        result[f"sum_rank_{key}"] = sum(row[key] for row in rows)
    for key, source in PHASE_KEYS.items():
        phases = {phase for row in rows for phase in row.get(source, {})}
        result[key] = {phase: max(row.get(source, {}).get(phase, 0) for row in rows)
                       for phase in sorted(phases)}
    return result


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    def spread(values: list) -> dict[str, float]:
        return dict(median=median(values), min=min(values), max=max(values))

    summary = {key: spread([row[key] for row in samples]) for key, value in samples[0].items()
               if value is not None and key not in PHASE_KEYS}
    for key in PHASE_KEYS:
        phases = {phase for row in samples for phase in row[key]}
        summary[key] = {phase: spread([row[key].get(phase, 0) for row in samples])
                        for phase in sorted(phases)}
    summary.setdefault("single_gpu_hours_per_1b_decisions", None)
    return summary


def run(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    full = args.scale == "full"
    profile_index = args.warmup_updates + args.measure_updates
    base = replace(
        fresh_borel2_config(32, 1, 128 if full else 2, 64, args.seed, full=full),
        updates=profile_index + int(args.profile_ops), checkpoint_updates=profile_index + 2,
        num_threads=2 if full else 1, torch_threads=1,
        profile_collection=True, profile_learn=True,
        snapshot_updates=0 if full else 2,
        ddp_global_minibatch=args.world_size > 1,
    )
    configs = {arm: arm_config(base, arm, args.device) for arm in args.arms}
    gpus = 0
    if args.device == "cuda":
        visible = torch.cuda.device_count()
        if not visible:
            raise RuntimeError("CUDA was requested but is unavailable")
        gpus = min(args.world_size, visible) if args.spread_gpus else 1
    checkpoint = root / "pool.pt" if full else None
    payload = seed_pool(base, root / "seed", args.device) if full else None
    arms = {}
    for arm, cfg in configs.items():
        output = root / arm
        if checkpoint:
            # Every arm starts at update zero with its own runtime config. Some
            # fast paths are fixed for a lineage and aren't resume overrides.
            save_history_checkpoint(checkpoint, {**payload,
                                    "config": payload["config"] | config_dict(cfg)})
        initial_retries, ops = 0, None
        if args.world_size == 1:
            initial_retries, ops = run_single(cfg, output, args, checkpoint, profile_index)
        else:
            run_ddp(cfg, output, args, checkpoint, profile_index)
            if args.profile_ops:
                profiles = {p.stem: json.loads(p.read_text())
                            for p in sorted((output / "ops").glob("*.json"))}
                if len(profiles) != 2 * args.world_size:
                    raise RuntimeError("DDP did not produce a collect and learn profile per rank")
                ops = {name: operator_summary(record["events"]) if "error" not in record
                       else {"error": record["error"]} for name, record in profiles.items()}
        rank_rows = [
            [json.loads(line) for line in (rank_output(output, rank) / "metrics.jsonl").read_text().splitlines()]
            for rank in range(args.world_size)
        ]
        if any(len(rows) != cfg.updates for rows in rank_rows):
            raise RuntimeError(f"{arm} did not finish all {cfg.updates} updates")
        previous_retries = [initial_retries] * args.world_size
        samples = []
        for index, rows in enumerate(zip(*rank_rows)):
            cumulative = [row["cuda_allocation_retries"] for row in rows]
            if args.warmup_updates <= index < profile_index:
                retries = [now - previous for now, previous in zip(cumulative, previous_retries)]
                samples.append(update_metrics(rows, retries, gpus))
            previous_retries = cumulative
        arms[arm] = dict(config=config_dict(cfg), samples=samples, summary=summarize(samples),
                         profile_ops=ops)
    return dict(scale=args.scale, device=args.device, world_size=args.world_size, gpu_count=gpus,
                warmup_updates=args.warmup_updates, measure_updates=args.measure_updates,
                pool="fixed_synthetic_20" if full else "fresh", arms=arms)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["ref"])
    parser.add_argument("--scale", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup-updates", type=int, default=2)
    parser.add_argument("--measure-updates", type=int, default=3)
    parser.add_argument("--world-size", type=int, default=1,
                        help="local rank count (CUDA IPC for multiple ranks)")
    parser.add_argument("--spread-gpus", action="store_true",
                        help="place ranks round-robin across visible GPUs")
    parser.add_argument("--profile-ops", action="store_true",
                        help="count ATen operations and profile one extra update")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="write JSON here as well as stdout")
    args = parser.parse_args(argv)
    if args.warmup_updates < 0 or min(args.measure_updates, args.world_size) < 1:
        parser.error("warmup must be nonnegative, with at least one measured update and rank")
    if args.device == "cpu" and args.world_size != 1:
        parser.error("CUDA IPC requires --device cuda")
    if "b2_opt_tf32" in args.arms and args.device != "cuda":
        parser.error("b2_opt_tf32 requires --device cuda")
    if len(set(args.arms)) != len(args.arms):
        parser.error("each arm can be requested once")
    try:
        with TemporaryDirectory(prefix="borel2-bench-") as directory, redirect_stdout(sys.stderr):
            result = run(args, Path(directory))
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        configure_float32_precision(False)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
