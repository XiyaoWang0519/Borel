"""Optional synchronized profiles and counters for one collection or update."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import time

import torch

from train.rollout.seats import LEARNER

if TYPE_CHECKING:
    from train.rollout.planning import PolicyBatch, StepPlan, StepRows


# CollectStats fields written only in profile mode (timings and call shapes);
# everything else must be identical with profiling on and off.
PROFILE_STATS = ("phase_seconds", "group_phase_seconds", "policy_call_rows", "candidate_stats")


@dataclass
class CollectStats:
    steps: int = 0
    decisions: int = 0  # pending rows stepped (all seats, all phases)
    learner_rows: int = 0  # rows stored for PPO
    rounds: int = 0
    matches: int = 0
    team0_return: float = (
        0.0  # sum of seat_return[0] over finished rounds (zero-sum: team 1 is its negative)
    )
    gain: float = 0.0  # sum of RoundResult.gain (levels won) over finished rounds
    prefix_sum: int = 0
    prefix_max: int = 0
    # Round summaries only: positions the private decoder reads per learner row
    # (summaries of finished rounds plus the current round's events).
    effective_prefix_sum: int = 0
    effective_prefix_max: int = 0
    phase_seconds: dict[str, float] = field(default_factory=dict)
    # Profile mode only: the per-call phases split by identity group ("learner",
    # "snapshot"), a histogram {rows per policy call: calls} per group, and
    # candidate/snapshot-padding totals under the real training distribution.
    group_phase_seconds: dict[str, dict[str, float]] = field(default_factory=dict)
    policy_call_rows: dict[str, dict[int, int]] = field(default_factory=dict)
    candidate_stats: dict[str, int] = field(default_factory=dict)
    policy_batches: int = 0

    @property
    def mean_prefix(self) -> float:
        return self.prefix_sum / self.learner_rows if self.learner_rows else 0.0

    @property
    def mean_effective_prefix(self) -> float:
        return self.effective_prefix_sum / self.learner_rows if self.learner_rows else 0.0


class PhaseTimer:
    """Profile mode: synchronized wall time per phase (and per identity group)."""

    def __init__(self, stats: CollectStats, device: torch.device, enabled: bool) -> None:
        self.stats, self.device, self.enabled = stats, device, enabled
        self.stamp = time.perf_counter() if enabled else 0.0

    def __call__(self, name: str, group: str | None = None) -> None:
        if not self.enabled:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        phases = self.stats.phase_seconds
        phases[name] = phases.get(name, 0.0) + now - self.stamp
        if group is not None:
            split = self.stats.group_phase_seconds.setdefault(group, {})
            split[name] = split.get(name, 0.0) + now - self.stamp
        self.stamp = now


def count_call(
    stats: CollectStats, label: str, groups: list[PolicyBatch], decisions: dict[int, int], profile: bool
) -> None:
    for group in groups:
        decisions[group.identity] = decisions.get(group.identity, 0) + len(group.rows)
    stats.policy_batches += 1
    if profile:
        size = sum(len(group.rows) for group in groups)
        sizes = stats.policy_call_rows.setdefault(label, {})
        sizes[size] = sizes.get(size, 0) + 1


def record_candidates(stats: CollectStats, r: StepRows, plan: StepPlan, *, router: bool) -> None:
    """Record candidate skew and padding only when phase profiling is active."""
    cs = stats.candidate_stats
    play = r.policy
    for prefix, mask in (("learner", r.acting), ("snapshot", play & (r.identities != LEARNER))):
        counts = r.counts[mask]
        if counts.size:
            gt100 = counts > 100
            cs[f"{prefix}_decisions"] = cs.get(f"{prefix}_decisions", 0) + int(counts.size)
            cs[f"{prefix}_candidates"] = cs.get(f"{prefix}_candidates", 0) + int(counts.sum())
            cs[f"{prefix}_max_candidates"] = max(cs.get(f"{prefix}_max_candidates", 0), int(counts.max()))
            cs[f"{prefix}_decisions_gt_100"] = cs.get(f"{prefix}_decisions_gt_100", 0) + int(gt100.sum())
            cs[f"{prefix}_candidates_gt_100"] = cs.get(f"{prefix}_candidates_gt_100", 0) + int(
                counts[gt100].sum()
            )
    if plan.layout is not None:
        layout = plan.layout
        cs["snapshot_merged_steps"] = cs.get("snapshot_merged_steps", 0) + 1
        cs["snapshot_active_slots_sum"] = cs.get("snapshot_active_slots_sum", 0) + len(plan.merged)
        cs["snapshot_slot_span_sum"] = cs.get("snapshot_slot_span_sum", 0) + int(layout.slots)
        cs["snapshot_real_rows"] = cs.get("snapshot_real_rows", 0) + len(layout.rows)
        cs["snapshot_padded_rows"] = cs.get("snapshot_padded_rows", 0) + int(
            layout.slots * layout.rows_per_slot
        )
        real = int(r.counts[layout.rows].sum())
        cs["snapshot_real_candidates"] = cs.get("snapshot_real_candidates", 0) + real
        padded = real if router else int(layout.slots * layout.cands_per_slot)
        cs["snapshot_padded_candidates"] = cs.get("snapshot_padded_candidates", 0) + padded
