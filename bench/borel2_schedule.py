"""Project finite Slurm slices from a complete, uninstrumented process.

Separate time spent waiting for the allocation from paid time. Never infer a
queue distribution from training logs. All arguments ending in "_s" are seconds.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any

from bench.borel2_wall import Segment, measure


def _storage(start: int, updates: int, minimum: int, period: int, checkpoint_mib: float,
             home_budget_gib: float | None, node_budget_gib: float | None) -> tuple[int, dict[str, Any]]:
    """A file-size scenario for a new output directory on both filesystems."""
    if not (math.isfinite(checkpoint_mib) and checkpoint_mib > 0):
        raise ValueError("expected a positive finite checkpoint size in MiB")
    # Retain latest.pt plus every numbered checkpoint. Budget a temporary
    # file for atomic replacement and a separate node-local resume input.
    resume = int(start > 0)
    fit = updates
    for budget, overhead in [(home_budget_gib, 2), (node_budget_gib, 2 + resume)]:
        if budget is None:
            continue
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("expected a finite nonnegative storage budget in GiB")
        available = (Fraction(budget) * 1024) // Fraction(checkpoint_mib) - overhead
        # Stop before the first periodic save that exceeds the budget.
        fit = min(fit, (start // period + available + 1) * period - 1 - start)
    if fit < minimum:
        raise ValueError("checkpoint storage cannot cover the observed warmup and exit")
    files = 1 + (start + fit) // period - start // period
    gib = checkpoint_mib / 1024
    return fit, dict(
        checkpoint_mib=checkpoint_mib, home_budget_gib=home_budget_gib,
        node_budget_gib=node_budget_gib, time_only_updates=updates, limited=fit < updates,
        stop_update=start + fit, retained_files=files, retained_output_gib=files * gib,
        home_peak_budget_gib=(files + 1) * gib, node_peak_budget_gib=(files + 1 + resume) * gib,
    )


def project(segment: Segment, *, limit_s: float, reserve_s: float, queue_s: float,
            stage_s: float, sync_s: float, save_s: float, checkpoint_mib: float | None = None,
            home_budget_gib: float | None = None, node_budget_gib: float | None = None) -> dict[str, Any]:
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
    space = None
    if checkpoint_mib is not None:
        low, space = _storage(before, low, s["warmup"], period, checkpoint_mib,
                              home_budget_gib, node_budget_gib)
    elif home_budget_gib is not None or node_budget_gib is not None:
        raise ValueError("a storage budget requires a checkpoint size in MiB")
    seconds = paid(low)
    calendar = seconds + queue_s
    cold_samples = whole["samples"] - s["samples"]
    cold_decisions = whole["decisions"] - s["decisions"]
    samples = cold_samples + (low - s["warmup"]) * s["samples"] / s["measured"]
    decisions = cold_decisions + (low - s["warmup"]) * s["decisions"] / s["measured"]
    if samples <= 0 or seconds <= 0:
        raise ValueError("no paid sample throughput")
    result = dict(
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
    if space is not None:
        result["checkpoint_space"] = space
    return result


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
    parser.add_argument("--checkpoint-mib", type=float, help="assumed size of one full checkpoint")
    parser.add_argument("--home-budget-gib", type=float, help="space available for home checkpoint files")
    parser.add_argument("--node-budget-gib", type=float, help="space available for node checkpoint files")
    args = vars(parser.parse_args(argv))
    run = measure(args.pop("root"), args.pop("warmup"), args.pop("updates"))
    result = dict(observed=run.stats, projection=project(run, **args))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
