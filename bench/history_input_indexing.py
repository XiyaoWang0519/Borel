"""Host time of the collector's ``input_indexing`` phase (``HistoryCollector._plan``).

Builds a collector over ``--envs`` environments with ``--identities`` frozen
snapshot identities, merged snapshot inference, the merged encoder and the paged
cache, around an actor with the structure of the router4 recipe (4 encoder
layers, 3-layer private decoder with 4 query slots, wide trunk, hidden norms,
auxiliary heads, a 4-round candidate router) but narrow widths, so the CPU forward
stays cheap: ``_plan`` cost depends on the number of rows, candidates, identities
and parameter tensors, not on widths. Collection runs inside the collector's
``frozen_weights`` scope, as the trainer's does.

Reports the per-step ``_plan`` wall time and a SHA-256 fingerprint of every host
array it hands to the upload, step by step: two source trees that produce the same
fingerprint fed bitwise-identical tensors to the device. Run it once per tree with
that tree first on ``PYTHONPATH`` to compare them::

    PYTHONPATH=python:oracle:. python -m bench.history_input_indexing --output after.json

A CPU result; the production number is the ``input_indexing`` phase of
``--profile-collection`` on the training host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch


def build(envs: int, identities: int, seed: int, threads: int):
    import gd
    from train import history_rollout as rollout
    from train.history_model import HistoryPolicyConfig, fresh_player

    cfg = HistoryPolicyConfig(
        width=32, layers=4, heads=8, max_rounds=16, action_width=16, fusion_width=32,
        critic_width=16, response_mode="auxiliary", aux_heads="next,belief,outcome,lead",
        private_decoder_layers=3, private_query_slots=4, private_hidden=32, private_layers=3,
        trunk_hidden=32, private_obs_mode="full", negative_slope=0.01, hidden_norm=True,
        candidate_afterstate=True, critic_seat_identity=True, candidate_router_rounds=4,
        candidate_router_width=32, candidate_router_heads=8, candidate_router_slots=8)
    policies = {i: fresh_player(cfg, 80 + i)[0].requires_grad_(False)
                for i in range(identities + 1)}

    def seat_policy(env: int, match: int) -> list[int]:
        r = np.random.default_rng(seed + 1000 * env + match)
        seats = [0, 0, 0, 0]
        if r.random() < 0.5:   # half the matches: one opposing team of snapshots
            seats = [0, int(r.integers(1, identities + 1)), 0, int(r.integers(1, identities + 1))]
            if r.random() < 0.5:
                seats = seats[1:] + seats[:1]
        return seats

    env = gd.VecEnv(num_envs=envs, num_threads=threads, seed=seed, actions=gd.ActionConfig.full(),
                    log_public_actions=True, log_env_limit=envs)
    return rollout.HistoryCollector(
        env, policies[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator().manual_seed(seed), seat_policy=seat_policy,
        resolve_policy=policies.__getitem__, kv_cache=True, paged_cache=True, page_span=True,
        batch_snapshot_policies=True, batch_snapshot_encoder=True, decoder_kv_cache=True,
        snapshot_greedy=True)


def run(envs: int = 128, identities: int = 8, warmup: int = 40, steps: int = 64,
        seed: int = 5, threads: int = 2) -> dict:
    torch.set_num_threads(1)
    collector = build(envs, identities, seed, threads)
    original = collector._plan
    times: list[float] = []
    digest = hashlib.sha256()
    rows = arrays = 0
    recording = False

    def timed(step_rows):
        nonlocal rows, arrays
        start = time.perf_counter()
        plan = original(step_rows)
        elapsed = time.perf_counter() - start
        if recording:
            times.append(elapsed)
            rows += len(step_rows.choices)
            for array in plan.host_fields:
                array = np.ascontiguousarray(array)
                digest.update(f"{array.dtype.str}{array.shape}".encode())
                digest.update(array.tobytes())
                arrays += 1
        return plan

    collector._plan = timed
    with collector.frozen_weights():
        collector.collect(warmup)
    recording = True
    with collector.frozen_weights():
        collector.collect(steps)
    ms = [t * 1e3 for t in times]
    return dict(envs=envs, identities=identities, warmup=warmup, steps=len(ms), seed=seed,
                plan_ms_median=statistics.median(ms), plan_ms_mean=statistics.fmean(ms),
                plan_ms_p90=float(np.quantile(ms, 0.9)), plan_seconds_total=sum(times),
                rows_per_step=rows / max(len(ms), 1), host_arrays=arrays,
                fingerprint=digest.hexdigest(), torch=torch.__version__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--identities", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2, help="engine threads")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    result = run(args.envs, args.identities, args.warmup, args.steps, args.seed, args.threads)
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
