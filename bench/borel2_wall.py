"""Wall-time measurements for independent, identically resumed Borel 2 jobs.

Run with --pair BASE OPT, once for each held-out checkpoint. Paths are trainer
output directories. The launcher's start.json binds each pair to the same
checkpoint bytes and layout. No CUDA, checkpoint loading or pickle is needed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


# Explicitly enumerate implementation flags. Even opt-in architecture changes
# must not quietly turn a comparison into a different training recipe.
RUNTIME_FLAGS = frozenset({"rollout_trim_cuda_cache", "rollout_adaptive_trim",
                           "learner_cuda_graphs", "checkpoint_copy", "checkpoint_overlap",
                           "ddp_fused_local_sum", "ddp_shared_adam", "ddp_shared_router",
                           "ddp_coordinated_trim", "ddp_overlap_router", "ddp_trim_router_growth",
                           "ddp_shared_learner_router", "ddp_shared_head_weights",
                           "rollout_host_bytes", "rollout_decoder_graph", "rollout_compact_context",
                           "learner_small_attention", "learner_candidate_gate", "learner_hidden_grad",
                           "learner_hidden_forward",
                           "rollout_router_columns", "rollout_summary_graph", "learner_reuse_labels",
                           "rollout_summary_pages", "rollout_early_ranks", "rollout_reserve_slots",
                           "learner_parallel_norm", "grid_review_four_warps", "candidate_tiled_feedback",
                           "candidate_split_report",
                           "rollout_grouped_graph", "rollout_rank_graph", "learner_review_partials",
                           "rollout_append_graph", "rollout_grouped_tiles", "rollout_short_graph",
                           "grid_review_shared", "rollout_fused_readout",
                           "rollout_fused_residual", "rollout_live_norm",
                           "learner_grid_init_partials", "learner_candidate_partials", "learner_prefetch",
                           "learner_adam_graph", "learner_clip_graph", "learner_head_grad", "learner_head_stats"})
TRAJECTORY = ("step_decisions", "update_samples", "minibatches", "microbatches",
              "policy_loss", "value_loss", "entropy", "actor_grad_norm", "critic_grad_norm",
              "next_loss", "belief_loss", "outcome_loss", "response_loss", "lead_loss",
              "teaching_loss", "teaching_coefficient")
Json = dict[str, Any]


@dataclass
class Segment:
    manifest: Json
    start: Json
    rows: list[list[Json]]
    # One row per *global* update; columns are wall seconds, samples, decisions.
    counts: np.ndarray
    stats: Json


def _check(value: bool, what: str) -> None:
    if not value:
        raise ValueError(what)


def _read_json(path: Path) -> Json:
    return json.loads(path.read_text(encoding="utf-8"))


def _whole_process(receipt: Json, first: Json, rows: list[list[Json]], gpus: int) -> Json:
    """Account for all updates, including warmup and the final save, exactly once."""
    marks = receipt["marks"]
    wall = receipt["wall_s"]
    _check(receipt["returncode"] == 0 and receipt.get("complete", True)
           and not receipt.get("memory_guard", False)
           and receipt["source"] == first["source"]["source_sha256"]
           and receipt["started_update"] == rows[0][0]["update"] - 1
           and receipt["stop"] == rows[0][-1]["update"]
           and [m[0] for m in marks] == [r["update"] for r in rows[0]],
           "incomplete or mismatched process receipt")
    times = [m[1] for m in marks]
    _check(math.isfinite(wall) and 0 < times[0] <= times[-1] <= wall
           and all(a < b for a, b in zip(times, times[1:])), "invalid process timestamps")
    samples = sum(r["update_samples"] for rank in rows for r in rank)
    decisions = sum(r["step_decisions"] for rank in rows for r in rank)
    return dict(seconds=wall, launch_to_first_update_s=times[0],
                final_save_and_exit_s=wall - times[-1], samples=samples, decisions=decisions,
                samples_per_hour=3600 * samples / wall, decisions_per_hour=3600 * decisions / wall,
                card_hours_per_100m=1e8 * wall * gpus / (3600 * samples))


def measure(root: Path, warmup: int, updates: int) -> Segment:
    """Use rank zero's monotonic elapsed time between adjacent logged updates.

    A save after row U is charged to U+1. Require at least one warmup row as
    the time anchor. The last forced save and job startup are accounted for
    separately by the launcher.
    """
    _check(warmup >= 1 and updates >= 1, "need a warmup row and measured updates")
    _check(not (root / "trajectory.jsonl").exists(), "trajectory audit is not a timing run")
    first = _read_json(root / "manifest.json")
    layout = first.get("distributed", {})
    ranks = layout.get("world_size", 1)
    gpus = len(layout.get("gpu_leaders", [0]))
    _check(ranks == 1 or layout.get("ddp_backend") == "ipc", "need a known GPU layout")
    _check(0 < gpus <= ranks, "invalid GPU count")
    start = _read_json(root / "start.json") if (root / "start.json").exists() else {}
    if start:
        _check(bool(re.fullmatch(r"[0-9a-f]{64}", start["checkpoint_sha256"])),
               "invalid starting checkpoint hash")
        _check(len(start["gpu_names"]) == gpus, "wrong number of physical GPUs")
        _check(start.get("world_size", ranks) == ranks, "wrong number of processes")
    cfg = first["config"]
    _check(isinstance(cfg["checkpoint_updates"], int) and cfg["checkpoint_updates"] > 0,
           "a positive checkpoint period is required")
    _check(not cfg["tf32"] and not cfg["profile_collection"] and not cfg["profile_learn"],
           "expected IEEE FP32 with diagnostic timing disabled")
    _check(cfg["epochs"] == 2 and cfg["candidate_router_width"] == 384
           and cfg["candidate_router_rounds"] == 4, "expected the full Borel 2 recipe")
    steps = cfg["steps_per_update"] * cfg["num_envs"]
    data = []
    for rank in range(ranks):
        path = root / f"rank-{rank}" if rank else root
        manifest = _read_json(path / "manifest.json")
        actual = manifest.get("distributed", {})
        _check(actual.get("rank", 0) == rank and {**actual, "rank": 0} == {**layout, "rank": 0},
               "rank layout mismatch")
        _check(all(first[k] == manifest[k] for k in
                   ("config", "lineage", "source", "engine_digest", "torch", "model_config")),
               "rank manifests disagree")
        with (path / "metrics.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        _check(len(rows) == warmup + updates, "expected one complete, isolated process segment")
        _check(start.get("update", rows[0]["update"] - 1) == rows[0]["update"] - 1,
               "starting update mismatch")
        for i, row in enumerate(rows):
            _check(row["update"] == rows[0]["update"] + i, "nonconsecutive updates")
            _check(isinstance(row["update_samples"], int) and row["update_samples"] >= 0,
                   "invalid number of training samples")
            _check(row["step_decisions"] == steps and row["float32_precision"] == "ieee"
                   and not row["collection_profile_synchronized"] and not row["learn_phase_seconds"]
                   and row["critic_seat_lookup_misses"] == 0, "unexpected training path")
            _check(all(v is None or math.isfinite(v) for v in (row[k] for k in TRAJECTORY)),
                   "nonfinite training metric")
            if i:
                dt = row["elapsed_seconds"] - rows[i - 1]["elapsed_seconds"]
                _check(dt > 0 and math.isfinite(dt), "invalid wall clock")
                _check(row["decisions"] - rows[i - 1]["decisions"] == steps * ranks,
                       "global decision counter mismatch")
        data.append(rows)
    measured = [rows[warmup:] for rows in data]
    times = np.diff([r["elapsed_seconds"] for r in data[0][warmup - 1:]])
    counts = []
    for i, group in enumerate(zip(*data, strict=True)):
        head = group[0]
        _check(all((row["update"], row["minibatches"], row["decisions"]) ==
                   (head["update"], head["minibatches"], head["decisions"]) for row in group),
               "rank updates disagree")
        samples = sum(row["update_samples"] for row in group)
        decisions = sum(row["step_decisions"] for row in group)
        if ranks > 1:
            _check(all((r["global_update_samples"], r["global_step_decisions"]) ==
                       (samples, decisions) for r in group),
                   "global counts do not match local rows")
        if i >= warmup:
            counts.append((times[i - warmup], samples, decisions))
    a = np.asarray(counts, dtype=np.float64)
    seconds, samples, decisions = map(float, a.sum(axis=0))
    _check(samples > 0, "no effective samples")
    head = measured[0]
    stats = dict(
        source=first["source"]["source_sha256"], warmup=warmup, measured=updates,
        first=head[0]["update"], last=head[-1]["update"], gpus=gpus, ranks=ranks,
        seconds=seconds, samples=int(samples), decisions=int(decisions),
        samples_per_hour=3600 * samples / seconds, decisions_per_hour=3600 * decisions / seconds,
        card_hours_per_100m=1e8 * seconds * gpus / (3600 * samples),
        optimizer_steps_per_network=sum(r["minibatches"] for r in head),
        microbatches_by_rank=[sum(r["microbatches"] for r in rows) for rows in measured],
        worst_update_s=float(times.max()), median_update_s=float(np.median(times)),
        peak_reserved_bytes_by_rank=[max(r["cuda_peak_reserved_bytes"] for r in rows)
                                     for rows in measured],
        peak_allocated_bytes_by_rank=[max(r["cuda_peak_allocated_bytes"] for r in rows)
                                      for rows in measured],
        retries=sum(rows[-1]["cuda_allocation_retries"] - rows[warmup-1]["cuda_allocation_retries"]
                    for rows in data),
        routine_saves=[r["update"]-1 for r in head if (r["update"]-1) % cfg["checkpoint_updates"] == 0],
    )
    if (root / "segment.json").exists():
        stats["whole_process"] = _whole_process(_read_json(root / "segment.json"), first,
                                               data, gpus)
    # Per-phase maxima can occur on different ranks. Do not add them.
    for name in ("collect_seconds", "learn_seconds", "cuda_trim_seconds"):
        values = np.array([[r[name] for r in rows] for rows in measured])
        stats[name] = dict(by_rank=values.sum(axis=1).tolist(),
                           max_sum=float(values.max(axis=0).sum()),
                           spread_sum=float(np.ptp(values, axis=0).sum()))
    return Segment(first, start, measured, a, stats)


def _same_start(reference: Segment, candidate: Segment) -> None:
    _check(bool(reference.start) and reference.start == candidate.start,
           "missing or different start.json checkpoint receipts")
    a, b = reference.manifest, candidate.manifest
    for key in ("lineage", "engine_digest", "torch", "model_config", "distributed",
                "reward", "action_set", "token_schema"):
        _check(a.get(key) == b.get(key), f"different {key}")
    changes = {k for k in set(a["config"]) | set(b["config"])
               if a["config"].get(k) != b["config"].get(k)}
    _check(not (changes - RUNTIME_FLAGS), f"recipe mismatch: {sorted(changes - RUNTIME_FLAGS)}")
    _check(all(reference.stats[k] == candidate.stats[k]
               for k in ("gpus", "ranks", "first", "last", "routine_saves")),
           "measurement windows differ")


def _condition(segment: Segment) -> Json:
    """An experiment arm may start at other updates or seeds, with the same implementation."""
    m = segment.manifest
    return {
        "source": segment.stats["source"],
        "config": {k: v for k, v in m["config"].items() if k not in ("seed", "updates")},
        "training": {k: m.get(k) for k in ("engine_digest", "torch", "model_config", "distributed",
                                          "reward", "action_set", "token_schema")},
        "hardware": {k: segment.start.get(k) for k in ("gpu_names", "mps", "cpus", "driver",
                                                       "pinned", "alloc", "nccl_copy")},
    }


def _aggregate(totals: np.ndarray, gpus: int) -> Json:
    seconds, samples, decisions = map(float, totals)
    return dict(seconds=seconds, samples=int(samples), decisions=int(decisions),
                samples_per_hour=3600 * samples / seconds, decisions_per_hour=3600 * decisions / seconds,
                card_hours_per_100m=1e8 * gpus * seconds / (3600 * samples))


def compare(pairs: list[tuple[Segment, Segment]], block: int = 4, draws: int = 10000,
            seed: int = 20261220) -> Json:
    """Resample circular blocks in lockstep within each fixed checkpoint pair."""
    _check(bool(pairs) and draws > 0 and block > 0, "invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    per_start = []
    pooled = np.zeros((draws + 1, 2, 3))
    layout = pairs[0][0].stats
    conditions = [_condition(item) for item in pairs[0]]
    whole = np.zeros((2, 3))
    complete = True
    for base, opt in pairs:
        _same_start(base, opt)
        _check(all(layout[k] == base.stats[k] for k in ("gpus", "ranks")),
               "cannot pool different process layouts")
        for side, segment in enumerate((base, opt)):
            _check(_condition(segment) == conditions[side],
                   "cannot pool different implementations, recipes or hardware within an arm")
            receipt = segment.stats.get("whole_process")
            if receipt is None:
                complete = False
            else:
                whole[side] += [receipt[k] for k in ("seconds", "samples", "decisions")]
        n = len(base.counts)
        _check(n >= block, "block longer than measurement")
        starts = rng.integers(n, size=(draws, (n + block - 1) // block))
        ix = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        raw = np.stack((base.counts, opt.counts), axis=1)
        stats = np.concatenate((raw.sum(axis=0, keepdims=True), raw[ix].sum(axis=1)))
        pooled += stats
        same_trace = all(all(a[k] == b[k] for k in TRAJECTORY)
                         for left, right in zip(base.rows, opt.rows, strict=True)
                         for a, b in zip(left, right, strict=True))
        per_start.append(dict(start=base.start, baseline=base.stats, candidate=opt.stats,
                              sampled_metrics_identical=same_trace, ratios=_ratios(stats)))
    hrs, samples = pooled[:, :, 0] / 3600, pooled[:, :, 1]
    _check(bool((samples > 0).all()), "cannot estimate a cost for zero samples")
    card_hours = hrs * layout["gpus"] * 1e8 / samples
    saved = card_hours[:, 0] - card_hours[:, 1]
    hours = 100 * card_hours[:, 1] / card_hours[:, 0]
    def totals(raw: np.ndarray) -> Json:
        arms = ("baseline", "candidate")
        metrics = {arm: _aggregate(row, layout["gpus"])
                   for arm, row in zip(arms, raw[0], strict=True)}
        if len(raw) > 1:
            for side, arm in enumerate(arms):
                times, rows, choices = raw[1:, side].T
                for name, values in (
                    ("samples_per_hour", 3600 * rows / times),
                    ("decisions_per_hour", 3600 * choices / times),
                    ("card_hours_per_100m", 1e8 * layout["gpus"] * times / (3600 * rows)),
                ):
                    metrics[arm][name + "_ci95"] = np.quantile(values, [.025, .975]).tolist()
        return metrics

    return dict(per_start=per_start, pooled=_ratios(pooled),
                distinct_checkpoints=len({r["start"]["checkpoint_sha256"] for r in per_start}),
                timed_totals=totals(pooled), process_totals=totals(whole[None]) if complete else None,
                switches=[{k: v for k, v in c["config"].items() if k in RUNTIME_FLAGS}
                          for c in conditions],
                hours_for_100h=float(hours[0]),
                hours_for_100h_ci95=np.quantile(hours[1:], [.025, .975]).tolist(),
                card_hours_saved={str(int(1e8 * n)): float(n * saved[0])
                                  for n in (1, 10, 100)},
                card_hours_saved_ci95={
                    str(int(1e8 * n)): np.quantile(n * saved[1:], [.025, .975]).tolist()
                    for n in (1, 10, 100)},
                bootstrap=dict(seed=seed, draws=draws, block=block,
                               unit="paired circular blocks within fixed starts"))


def _ratios(stats: np.ndarray) -> Json:
    result = {}
    for col, key in [(1, "samples"), (2, "decisions")]:
        rates = stats[:, :, col] / stats[:, :, 0]
        _check(bool((rates > 0).all()), "cannot estimate a ratio for zero throughput")
        ratio = rates[:, 1] / rates[:, 0]
        result[key] = dict(ratio=float(ratio[0]),
                           ci95=np.quantile(ratio[1:], [.025, .975]).tolist())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pair", nargs=2, type=Path, action="append", metavar=("BASE", "CANDIDATE"))
    modes.add_argument("--single", type=Path)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--updates", type=int, default=52)
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    def read(path: Path) -> Segment:
        return measure(path, args.warmup, args.updates)

    result = (read(args.single).stats if args.single else
              compare([(read(a), read(b)) for a, b in args.pair], args.block, args.draws))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
