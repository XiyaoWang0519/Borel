"""Project finite Slurm slices from a complete, uninstrumented process.

Separate time spent waiting for the allocation from paid time. Never infer a
queue distribution from training logs. All arguments ending in "_s" are seconds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from bench.borel2_wall import Segment, measure


def project(segment: Segment, *, limit_s: float, reserve_s: float, queue_s: float,
            stage_s: float, sync_s: float, save_s: float) -> dict[str, Any]:
    """Estimate one slice, preserving the observed prefix of cold updates.

    save_s is the incremental cost of the pair of periodic files. A final save
    at process exit is included even if the last update also triggers a periodic
    save. The caller supplies pre-launch and post-exit allocation costs once.
    """
    assumptions = dict(limit_s=limit_s, reserve_s=reserve_s, queue_s=queue_s,
                       stage_s=stage_s, sync_s=sync_s, save_s=save_s)
    if any(not math.isfinite(x) or x < 0 for x in assumptions.values()):
        raise ValueError("finite nonnegative timing inputs required")
    s = segment.stats
    if "whole_process" not in s:
        raise ValueError("need a complete process timing receipt")
    whole = s["whole_process"]
    period = segment.manifest["config"]["checkpoint_updates"]
    if not isinstance(period, int) or period <= 0:
        raise ValueError("a positive checkpoint period is required")
    before = s["first"] - s["warmup"] - 1
    saves = s["last"] // period - before // period
    elapsed = s["seconds"] - save_s * len(s["routine_saves"])
    update_s = elapsed / s["measured"]
    # Remove every periodic event from the measured full process. This
    # includes events inside warmup and a possible save after its final row.
    fixed_s = whole["seconds"] - elapsed - saves * save_s
    if update_s <= 0 or fixed_s <= 0:
        raise ValueError("save cost is inconsistent with observed times")

    def paid(n: int) -> float:
        periodic = (before + n) // period - before // period
        return stage_s + fixed_s + (n - s["warmup"]) * update_s + periodic * save_s + sync_s

    # Fit integer updates, allowing for discontinuities at checkpoint boundaries.
    low = s["warmup"]
    if paid(low) > limit_s - reserve_s:
        raise ValueError("allocation too short for the observed warmup and exit")
    high = low + int(limit_s / update_s) + 1
    while high - low > 1:
        mid = (low + high) // 2
        if paid(mid) <= limit_s - reserve_s:
            low = mid
        else:
            high = mid
    seconds = paid(low)
    calendar = seconds + queue_s
    cold_samples = whole["samples"] - s["samples"]
    cold_decisions = whole["decisions"] - s["decisions"]
    samples = cold_samples + (low - s["warmup"]) * s["samples"] / s["measured"]
    decisions = cold_decisions + (low - s["warmup"]) * s["decisions"] / s["measured"]
    if samples <= 0 or seconds <= 0:
        raise ValueError("no paid sample throughput")
    return dict(
        assumptions=assumptions, gpus=s["gpus"], ranks=s["ranks"], start_update=before,
        update_s_excluding_periodic_saves=update_s,
        process_launch_warmup_exit_s_excluding_periodic_saves=fixed_s,
        projected_updates=low, projected_periodic_saves=(before + low) // period - before // period,
        projected_samples=samples, projected_decisions=decisions,
        allocated_s=seconds, calendar_s=calendar,
        allocated_samples_per_hour=samples * 3600 / seconds,
        calendar_samples_per_hour=samples * 3600 / calendar,
        calendar_decisions_per_hour=decisions * 3600 / calendar,
        card_hours_per_100m=1e8 * s["gpus"] * seconds / (3600 * samples),
    )


def break_even_wait(scenario: dict[str, Any], other: dict[str, Any]) -> float:
    """Maximum wait in seconds for scenario to match the other calendar rate.

    A negative value means an immediate allocation is still too slow.
    Comparing different global batches is a scheduling scenario only.
    """
    return (scenario["projected_samples"] * 3600 / other["calendar_samples_per_hour"]
            - scenario["allocated_s"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--updates", type=int, default=52)
    for key in ("limit", "reserve", "queue", "stage", "sync", "save"):
        parser.add_argument(f"--{key}-s", type=float, required=True)
    args = vars(parser.parse_args(argv))
    run = measure(args.pop("root"), args.pop("warmup"), args.pop("updates"))
    result = dict(observed=run.stats, projection=project(run, **args))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
