"""Experimental one-update-lag benchmark. No checkpoint is emitted.

The single outstanding Future is a capacity-one queue. Neither side can start
the next iteration until the batch and the new weights have both arrived.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy, deepcopy
import json
from pathlib import Path
import time
from typing import Any

import torch


def _device(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _collect(source: Any, history: bool) -> tuple:
    with _device(source.device):
        if not history:
            rollout = source.collect()
            # Tables continue to append to these streams during the next learn.
            rollout.store = deepcopy(rollout.store)
            source.advance_tables()
            return source.version, len(rollout.buffer), rollout
        stats = source.collect()
        if source.collector.branch_sampler is not None:
            source.play_branches()
        source.buffer.compact()
        # next_iteration replaces trajectories and chunks, gathering all carry
        # rows into fresh arrays. Transfer ownership of the old arrays to PPO.
        static = source.collector.static_buffer
        if static is not None:
            static.compact()
        batch = (copy(source.buffer), deepcopy(source.store),
                 source.collector.seat_updates.copy(), copy(static))
        cited = source.buffer.next_iteration()
        if static is not None:
            cited.update(static.next_iteration())
        source.store.prune(cited)
        source.population.decisions.update(source.collector.policy_decisions)
        source.population.prune(source.collector.assignments)
        return source.progress["updates"], stats.decisions, batch


def _publish(source: Any, learner: Any, history: bool, snapshot: bool) -> None:
    # Called only at a barrier with no outstanding reader or optimizer step.
    _sync(learner.device)
    with _device(source.device):
        source.actor.load_state_dict(learner.actor.state_dict())
        if history:
            source.collector.invalidate_learner_cache()
            source.progress.update(learner.progress)
            if snapshot:
                source._snapshot_population()
        else:
            source.critic.load_state_dict(learner.critic.state_dict())
            source.version = learner.version
        _sync(source.device)


def run_pipeline(source: Any, learner: Any, updates: int) -> list[dict]:
    """Run two independent fresh HistoryTrainer or Borel 3 Trainer instances."""
    history = hasattr(source, "collector")
    producer_device = next(source.actor.parameters()).device
    learner_device = next(learner.actor.parameters()).device
    if (source is learner or source.config != learner.config or type(source) is not type(learner)
            or updates < 1 or (producer_device.type == "cuda" and producer_device == learner_device)):
        raise ValueError("use separate trainers with matching configuration and distinct GPUs")
    if source.config.paired_branch_points:
        raise ValueError("paired branches require current behavior weights, incompatible with pipeline lag")
    if history:
        if source.progress["updates"] or learner.progress["updates"] or source.config.wild_usage != "all":
            raise ValueError("use fresh full-action trainers")
    elif source.version or learner.version:
        raise ValueError("use fresh trainers")
    lines = []
    try:
        _publish(source, learner, history, False)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gd-rollout") as pool:
            future = pool.submit(_collect, source, history)
            for i in range(updates):
                version, decisions, batch = future.result()
                if version != max(0, i - 1):
                    raise RuntimeError("unexpected policy lag")
                if i + 1 < updates:
                    future = pool.submit(_collect, source, history)
                with _device(learner.device):
                    if history:
                        (learner.buffer, learner.store, learner.collector.seat_updates,
                         learner.collector.static_buffer) = batch
                        stats = learner.learn()
                        learner.progress["updates"] += 1
                        learner.progress["decisions"] += decisions
                        if learner.config.critic_teaching and stats["minibatches"]:
                            learner.progress["teaching_updates"] += 1
                        period = learner.config.snapshot_updates
                        snapshot = bool(stats["minibatches"] and period and (i + 1) % period == 0)
                    else:
                        stats = learner.learn(batch)
                        snapshot = False
                if i + 1 < updates:
                    future.result()
                _publish(source, learner, history, snapshot)
                lines.append(dict(update=i + 1, behavior_version=version, decisions=decisions,
                                  elapsed_seconds=time.perf_counter() - started, stats=stats))
    finally:
        if history:
            source.collector.close()
            learner.collector.close()
    return lines


def main() -> None:
    from train.history_config import build_parser, config_from_args
    from train.history_ppo import HistoryTrainer

    parser = build_parser()
    parser.description = __doc__
    parser.add_argument("--rollout-device", default="cuda:0")
    args = parser.parse_args()
    if args.resume or args.resume_set:
        parser.error("benchmark requires fresh weights")
    cfg = config_from_args(args)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    with _device(torch.device(args.rollout_device)):
        source = HistoryTrainer(cfg, root / "rollout", args.rollout_device)
    with _device(torch.device(args.device)):
        learner = HistoryTrainer(cfg, root / "learn", args.device)
        lines = run_pipeline(source, learner, cfg.updates)
    with (root / "metrics.jsonl").open("x") as log:
        for line in lines:
            print(json.dumps(line, allow_nan=False), file=log)
            print(json.dumps({k: v for k, v in line.items() if k != "stats"}))


if __name__ == "__main__":
    main()
