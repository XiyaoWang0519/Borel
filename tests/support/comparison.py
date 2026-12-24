"""Whole-update comparisons and collection with offloaded snapshots."""
from __future__ import annotations

import numpy as np
import torch

from tests.support.history import make_env
from train import history_rollout as rollout

TRIM_KEYS = {"rollout_trim_cuda_cache", "cuda_trim", "cuda_trim_seconds"}
UPDATE_TIMING_KEYS = {
    "collection_phase_seconds", "collection_profile_synchronized",
    "collection_group_phase_seconds", "collection_policy_call_rows",
    "decisions_per_sec", "collect_seconds", "learn_seconds", "learn_decisions_per_sec",
    "learn_exposures_per_sec", "learner_collect_decisions_per_sec", "elapsed_seconds",
}
# The allocator trim follows the merged arm by default.
SNAPSHOT_KEYS = UPDATE_TIMING_KEYS | TRIM_KEYS | {
    "collection_policy_batches", "rollout_batch_snapshot_policies", "snapshot_heads",
}
# Process-wide CUDA allocator telemetry: torch.cuda.memory_* count every live
# tensor of the process (other trainers, the cuBLAS workspace, test fixtures),
# and reserved/split/retry counters are exactly what the trim changes. None of
# them is a training result; all zero on CPU.
MEMORY_KEYS = {"cuda_allocated_bytes", "cuda_peak_allocated_bytes", "cuda_reserved_bytes",
               "cuda_peak_reserved_bytes", "cuda_inactive_split_peak_bytes",
               "cuda_allocation_retries"}
EXCLUDED_KEYS = UPDATE_TIMING_KEYS | MEMORY_KEYS | TRIM_KEYS


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    return value


def record(trainer, lines) -> dict:
    """Everything the comparison needs, copied off the device, so the trainer
    can be freed before the next one runs."""
    return dict(lines=lines, choices=[c.copy() for c in trainer.collector.choice_log],
                rows={k: np.array(v, copy=True) for k, v in trainer.buffer.compact().items()},
                actor=cpu_copy(trainer.actor.state_dict()),
                critic=cpu_copy(trainer.critic.state_dict()),
                actor_optimizer=cpu_copy(trainer.actor_optimizer.state_dict()["state"]),
                critic_optimizer=cpu_copy(trainer.critic_optimizer.state_dict()["state"]),
                generator=trainer.generator.get_state().clone(),
                progress=dict(trainer.progress))


MERGED = dict(kv_cache=True, paged_cache=True, batch_snapshot_policies=True,
              batch_snapshot_encoder=True, decoder_kv_cache=True, snapshot_decoder_kv_cache=True)


def device_of(module) -> torch.device:
    return next(module.parameters()).device


def run_collector(device, policies, **options):
    collector = rollout.HistoryCollector(
        make_env(6, 23), policies[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator(device=device).manual_seed(31), device=device,
        seat_policy=lambda env, match: [0, 1 + env % 5, 2 + match % 3, 1 + (env + match) % 5],
        resolve_policy=policies.__getitem__, record_choices=True, **options)
    for _ in range(3):
        with collector.frozen_weights():
            collector.collect(120)
    return collector


def comparable(line: dict) -> dict:
    skip = SNAPSHOT_KEYS | {"cuda_memory", "memory"}
    return {k: v for k, v in line.items()
            if k not in skip and "seconds" not in k and "per_sec" not in k
            and "memory" not in k and "bytes" not in k}
