#!/usr/bin/env python3
"""Dynamic 1/2/3-GPU SLURM planning, 1-GPU upgrade checks, and pending-queue adjustment.

Stdlib only so it runs both with the staged node-local Python and with the login
node's system ``python3``. Designed for Velocity's single L40S node
(``max-compute-11``: 3 schedulable GPUs, 216 CPUs, 2,880 GPU-minute per-user
running cap on partition ``normal``).

Subcommands:
  layout        Print shell assignments for the trainer layout of 1, 2 or 3 GPUs.
  plan-next     Choose (gpus, cpus, mem, time) for the next slice at slice end.
  check-upgrade Exit 0 (and print reason) iff a running 1-GPU job can safely
                hand off to 2 or 3 idle GPUs with no competing queued jobs.
  adjust-queue  Login-node cron helper: if a single pending job cannot fit the
                currently free resources after ``--min-wait-secs`` while fewer
                GPUs/CPUs are immediately free, atomically replace it via
                ``sbatch --hold`` -> verify still PENDING -> ``scancel`` ->
                ``scontrol release``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Iterable


@dataclass(frozen=True)
class GpuProfile:
    gpus: int
    wall_time: str
    desired_cpus: int
    min_cpus: int
    mem_gb: int
    world_size: int
    num_envs: int
    minibatch_matches: int
    microbatch_matches: int


# Velocity ``normal`` QOS caps GPUs * remaining_minutes at 2,880:
#   3 GPUs -> 16:00:00 (3 * 960 = 2,880)
#   2 GPUs -> 24:00:00 (2 * 1,440 = 2,880)
#   1 GPU  -> 24:00:00 (1 * 1,440 = 1,440; upgrades early only when queue is empty)
# Every profile keeps ~65,536 decisions/update and ~64 global minibatch matches:
#   3 GPUs: 9 * 114 * 64 = 65,664 decisions, 9 * 7 = 63 matches
#   2 GPUs: 8 * 128 * 64 = 65,536 decisions, 8 * 8 = 64 matches
#   1 GPU:  4 * 256 * 64 = 65,536 decisions, 4 * 16 = 64 matches (microbatch 8 -> 2x accum)
PROFILES: dict[int, GpuProfile] = {
    3: GpuProfile(
        gpus=3, wall_time="16:00:00", desired_cpus=36, min_cpus=27, mem_gb=200,
        world_size=9, num_envs=114, minibatch_matches=7, microbatch_matches=0,
    ),
    2: GpuProfile(
        gpus=2, wall_time="24:00:00", desired_cpus=32, min_cpus=24, mem_gb=160,
        world_size=8, num_envs=128, minibatch_matches=8, microbatch_matches=0,
    ),
    1: GpuProfile(
        gpus=1, wall_time="24:00:00", desired_cpus=16, min_cpus=12, mem_gb=80,
        world_size=4, num_envs=256, minibatch_matches=16, microbatch_matches=8,
    ),
}

INACTIVE_PENDING_REASONS = frozenset({
    "JobHeldUser",
    "JobHeldAdmin",
    "Dependency",
    "DependencyNeverSatisfied",
    "BeginTime",
})

UNUSABLE_NODE_FLAGS = ("DOWN", "DRAIN", "FAIL", "NOT_RESPONDING", "POWERED_DOWN", "MAINT")


@dataclass(frozen=True)
class NodeResources:
    name: str
    state: str
    cfg_gpus: int
    alloc_gpus: int
    cfg_cpus: int
    alloc_cpus: int
    cfg_mem_mb: int
    alloc_mem_mb: int

    @property
    def usable(self) -> bool:
        upper = self.state.upper()
        return not any(flag in upper for flag in UNUSABLE_NODE_FLAGS)

    @property
    def free_gpus(self) -> int:
        return max(0, self.cfg_gpus - self.alloc_gpus)

    @property
    def free_cpus(self) -> int:
        return max(0, self.cfg_cpus - self.alloc_cpus)

    @property
    def free_mem_mb(self) -> int:
        return max(0, self.cfg_mem_mb - self.alloc_mem_mb)


@dataclass(frozen=True)
class QueueJob:
    job_id: str
    user: str
    partition: str
    name: str
    state: str
    cpus: int
    gpus: int
    mem_mb: int
    reason: str
    submit_ts: float | None = None
    eligible_ts: float | None = None


def parse_mem_mb(raw: str) -> int:
    """Parse a SLURM memory string (e.g. ``1668288M``, ``160G``, ``1.5T``) into MiB."""
    text = raw.strip()
    if not text:
        return 0
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGTkmgt]?)", text)
    if not match:
        return 0
    value = float(match.group(1))
    unit = match.group(2).upper()
    scale = {"": 1.0, "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}[unit]
    return int(value * scale)


def parse_tres(raw: str) -> tuple[int, int, int]:
    """Return ``(gpus, cpus, mem_mb)`` from a SLURM TRES string."""
    gpus_total: int | None = None
    gpus_typed = 0
    cpus = 0
    mem_mb = 0
    for item in raw.strip().split(","):
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key == "cpu":
            cpus = int(float(val))
        elif key == "mem":
            mem_mb = parse_mem_mb(val)
        elif key == "gres/gpu":
            gpus_total = int(float(val))
        elif key.startswith("gres/gpu:"):
            gpus_typed += int(float(val))
    gpus = gpus_total if gpus_total is not None else gpus_typed
    return gpus, cpus, mem_mb


def parse_gres_field(raw: str) -> int:
    """Parse GPU count from ``squeue %b`` (e.g. ``gres/gpu:2``, ``gres/gpu:l40s:1``, ``N/A``)."""
    text = raw.strip()
    if not text or text == "N/A":
        return 0
    total = 0
    for part in text.split(","):
        part = part.strip()
        if "gpu" not in part:
            continue
        # Formats: gres/gpu:2, gres/gpu:l40s:1, gpu:2, gres/gpu:l40s:1(S:0-1)
        cleaned = part.split("(", 1)[0]
        tokens = cleaned.split(":")
        for token in reversed(tokens):
            if token.isdigit():
                total += int(token)
                break
        else:
            # Bare ``gres/gpu`` without count implies 1 (or truncated column like ``gres/gpu:l40s:``).
            total += 1
    return total


def parse_slurm_time(raw: str) -> float | None:
    """Parse a SLURM ISO timestamp (local time) to epoch seconds, or None."""
    text = raw.strip()
    if not text or text in ("Unknown", "N/A", "None"):
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        return None


def _parse_kv_line(text: str) -> dict[str, str]:
    """Parse ``Key=Value`` fields from ``scontrol show ... -o`` output."""
    fields: dict[str, str] = {}
    for token in text.strip().split():
        if "=" in token:
            key, val = token.split("=", 1)
            fields[key] = val
    return fields


def parse_scontrol_node(output: str) -> NodeResources:
    """Parse ``scontrol show node -o <node>`` output."""
    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty scontrol node output")
    fields = _parse_kv_line(lines[0])
    cfg_g, cfg_c, cfg_m = parse_tres(fields.get("CfgTRES", ""))
    alloc_g, alloc_c, alloc_m = parse_tres(fields.get("AllocTRES", ""))
    if cfg_c == 0 and "CPUTot" in fields:
        cfg_c = int(fields["CPUTot"])
    if alloc_c == 0 and "CPUAlloc" in fields:
        alloc_c = int(fields["CPUAlloc"])
    if cfg_m == 0 and "RealMemory" in fields:
        cfg_m = int(fields["RealMemory"])
    if alloc_m == 0 and "AllocMem" in fields:
        alloc_m = int(fields["AllocMem"])
    return NodeResources(
        name=fields.get("NodeName", "unknown"),
        state=fields.get("State", "UNKNOWN"),
        cfg_gpus=cfg_g,
        alloc_gpus=alloc_g,
        cfg_cpus=cfg_c,
        alloc_cpus=alloc_c,
        cfg_mem_mb=cfg_m,
        alloc_mem_mb=alloc_m,
    )


def parse_scontrol_job(output: str) -> dict[str, str]:
    """Parse ``scontrol show job -o <job_id>`` output into key/value fields."""
    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty scontrol job output")
    return _parse_kv_line(lines[0])


def parse_squeue(output: str) -> list[QueueJob]:
    """Parse ``squeue -h -o '%i|%u|%P|%j|%T|%C|%b|%m|%r|%V'`` output."""
    jobs: list[QueueJob] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 10:
            continue
        job_id, user, partition, name, state, cpus_s, gres_s, mem_s, reason, submit_s = parts[:10]
        # Clean surrounding parentheses on reason if present.
        reason = reason.strip().strip("()")
        cpus = int(cpus_s) if cpus_s.strip().isdigit() else 0
        jobs.append(QueueJob(
            job_id=job_id.strip(),
            user=user.strip(),
            partition=partition.strip(),
            name=name.strip(),
            state=state.strip().upper(),
            cpus=cpus,
            gpus=parse_gres_field(gres_s),
            mem_mb=parse_mem_mb(mem_s),
            reason=reason,
            submit_ts=parse_slurm_time(submit_s),
        ))
    return jobs


def plan_resources(
    avail_gpus: int,
    avail_cpus: int,
    avail_mem_mb: int,
    allowed_gpus: Iterable[int] = (3, 2, 1),
) -> tuple[GpuProfile, int] | None:
    """Pick the highest-GPU profile that fits ``(avail_gpus, avail_cpus, avail_mem_mb)``.

    Returns ``(profile, cpus)`` with ``profile.min_cpus <= cpus <= profile.desired_cpus``,
    or ``None`` if no allowed profile fits.
    """
    for g in sorted(set(allowed_gpus), reverse=True):
        profile = PROFILES.get(g)
        if profile is None:
            continue
        if (avail_gpus >= profile.gpus
                and avail_cpus >= profile.min_cpus
                and avail_mem_mb >= profile.mem_gb * 1024):
            cpus = min(profile.desired_cpus, avail_cpus)
            return profile, cpus
    return None


def plan_next_slice(
    node: NodeResources,
    current_job: QueueJob | None,
    fallback_gpus: int = 2,
) -> tuple[GpuProfile, int]:
    """Choose the next slice's ``(profile, cpus)`` when ``current_job`` is about to exit."""
    my_gpus = current_job.gpus if current_job is not None else 0
    my_cpus = current_job.cpus if current_job is not None else 0
    my_mem_mb = current_job.mem_mb if current_job is not None else 0
    avail_gpus = min(3, node.free_gpus + my_gpus)
    avail_cpus = node.free_cpus + my_cpus
    avail_mem_mb = node.free_mem_mb + my_mem_mb
    if node.usable:
        picked = plan_resources(avail_gpus, avail_cpus, avail_mem_mb, allowed_gpus=(3, 2, 1))
        if picked is not None:
            return picked
    fb = PROFILES[fallback_gpus]
    return fb, fb.desired_cpus


def should_upgrade_running_job(
    node: NodeResources,
    jobs: list[QueueJob],
    current_job_id: str,
    user: str,
) -> tuple[bool, str, tuple[GpuProfile, int] | None]:
    """Decide whether a running 1-GPU job can safely exit to hand off to 2 or 3 GPUs.

    Conservative by design:
    - Only applies when our running job holds exactly 1 GPU.
    - Requires the extra GPU(s), CPU(s) and memory to ALREADY be free on the node.
    - Refuses if ANY other user has an active (non-held, non-Dependency) pending
      GPU job, or if active pending CPU jobs could consume the extra CPUs needed.
    """
    if not node.usable:
        return False, f"node {node.name} state={node.state} is not usable", None
    current = next((j for j in jobs if j.job_id == current_job_id), None)
    if current is None:
        return False, f"current job {current_job_id} not found in squeue", None
    if current.state != "RUNNING":
        return False, f"current job {current_job_id} state={current.state}", None
    if current.gpus != 1:
        return False, f"current job holds {current.gpus} GPUs (only 1-GPU jobs upgrade mid-run)", None
    if node.free_gpus < 1:
        return False, "no free GPU on node", None

    avail_gpus = min(3, current.gpus + node.free_gpus)
    avail_cpus = current.cpus + node.free_cpus
    avail_mem_mb = current.mem_mb + node.free_mem_mb
    target = plan_resources(avail_gpus, avail_cpus, avail_mem_mb, allowed_gpus=(3, 2))
    if target is None:
        return False, (
            f"free resources insufficient for >=2 GPUs "
            f"(avail_gpus={avail_gpus}, avail_cpus={avail_cpus}, avail_mem_gb={avail_mem_mb // 1024})"
        ), None
    profile, target_cpus = target

    extra_cpus_needed = max(0, target_cpus - current.cpus)
    competing_cpu_sum = 0
    for job in jobs:
        if job.job_id == current_job_id or job.user == user:
            continue
        if job.state != "PENDING":
            continue
        if job.reason in INACTIVE_PENDING_REASONS:
            continue
        if job.gpus > 0:
            return False, f"other user has active pending GPU job {job.job_id} ({job.reason})", None
        competing_cpu_sum += job.cpus

    if node.free_cpus - competing_cpu_sum < extra_cpus_needed:
        return False, (
            f"active pending CPU jobs request {competing_cpu_sum} CPUs "
            f"(free={node.free_cpus}, need_extra={extra_cpus_needed})"
        ), None

    return True, (
        f"safe upgrade 1->{profile.gpus} GPUs ({target_cpus} CPUs, {profile.mem_gb}G, "
        f"free_gpus={node.free_gpus}, free_cpus={node.free_cpus})"
    ), target


def plan_queue_adjustment(
    node: NodeResources,
    jobs: list[QueueJob],
    job_name: str,
    user: str,
    now_ts: float,
    min_wait_secs: int = 900,
    eligible_ts_override: float | None = None,
) -> tuple[str, QueueJob | None, tuple[GpuProfile, int] | None]:
    """Check whether our single pending job should be adjusted to fit currently free resources.

    Returns ``(action, pending_job, target)`` where ``action`` is ``"replace"`` or a
    human-readable skip reason. Never touches a job that already fits free resources,
    is waiting on a dependency/hold, or has been eligible for less than ``min_wait_secs``.
    """
    if not node.usable:
        return f"skip: node {node.name} state={node.state} not usable", None, None

    mine = [j for j in jobs if j.user == user and j.name == job_name]
    active = [j for j in mine if j.state in ("RUNNING", "COMPLETING")]
    if active:
        return f"skip: active job(s) {[j.job_id for j in active]}", None, None

    pending = [j for j in mine if j.state == "PENDING"]
    if not pending:
        return "skip: no pending job", None, None
    if len(pending) > 1:
        return f"skip: multiple pending jobs {[j.job_id for j in pending]}", None, None

    job = pending[0]
    if job.reason in INACTIVE_PENDING_REASONS:
        return f"skip: job {job.job_id} reason={job.reason}", job, None

    wait_start = eligible_ts_override if eligible_ts_override is not None else (
        job.eligible_ts if job.eligible_ts is not None else job.submit_ts
    )
    if wait_start is None:
        return f"skip: job {job.job_id} has unknown eligible/submit time", job, None
    waited = now_ts - wait_start
    if waited < min_wait_secs:
        return f"skip: job {job.job_id} waited {int(waited)}s < {min_wait_secs}s", job, None

    if (node.free_gpus >= job.gpus
            and node.free_cpus >= job.cpus
            and node.free_mem_mb >= job.mem_mb):
        return f"skip: job {job.job_id} already fits free resources", job, None

    if node.free_gpus < 1:
        return f"skip: 0 free GPUs on {node.name}", job, None

    allowed = [g for g in (3, 2, 1) if g <= max(1, job.gpus)]
    target = plan_resources(node.free_gpus, node.free_cpus, node.free_mem_mb, allowed_gpus=allowed)
    if target is None:
        return (
            f"skip: free resources (gpus={node.free_gpus}, cpus={node.free_cpus}, "
            f"mem_gb={node.free_mem_mb // 1024}) cannot fit any smaller profile"
        ), job, None

    profile, target_cpus = target
    if profile.gpus == job.gpus and target_cpus >= job.cpus:
        return f"skip: target ({profile.gpus} GPUs, {target_cpus} CPUs) is not smaller than job {job.job_id}", job, None

    return "replace", job, target


# ---- SLURM CLI wrappers ---------------------------------------------------------

def _run(cmd: list[str], timeout: int = 30) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return proc.stdout


def query_node(node_name: str) -> NodeResources:
    return parse_scontrol_node(_run(["scontrol", "show", "node", "-o", node_name]))


def query_squeue() -> list[QueueJob]:
    out = _run(["squeue", "-h", "-o", "%i|%u|%P|%j|%T|%C|%b|%m|%r|%V"])
    return parse_squeue(out)


def query_job_details(job_id: str) -> dict[str, str]:
    return parse_scontrol_job(_run(["scontrol", "show", "job", "-o", job_id]))


def detect_default_node() -> str:
    env_node = os.environ.get("SLURMD_NODENAME", "").strip()
    if env_node:
        return env_node
    try:
        out = _run(["sinfo", "-h", "-p", "normal", "-o", "%N"])
        first = out.strip().splitlines()[0].strip()
        if first:
            return first
    except Exception:
        pass
    return "max-compute-11"


# ---- Subcommands ----------------------------------------------------------------

def cmd_layout(args: argparse.Namespace) -> int:
    profile = PROFILES.get(args.gpus)
    if profile is None:
        print(f"unsupported GPU count: {args.gpus} (expected 1, 2 or 3)", file=sys.stderr)
        return 2
    print(f"GZ_WORLD_SIZE={profile.world_size}")
    print(f"GZ_NUM_ENVS={profile.num_envs}")
    print(f"GZ_MINIBATCH_MATCHES={profile.minibatch_matches}")
    print(f"GZ_MICROBATCH_MATCHES={profile.microbatch_matches}")
    print(f"GZ_WALL_TIME={profile.wall_time}")
    print(f"GZ_DESIRED_CPUS={profile.desired_cpus}")
    print(f"GZ_MEM_GB={profile.mem_gb}")
    return 0


def cmd_plan_next(args: argparse.Namespace) -> int:
    node_name = args.node or detect_default_node()
    node = query_node(node_name)
    current = None
    if args.current_job:
        current = next((j for j in query_squeue() if j.job_id == args.current_job), None)
    if current is not None and current.mem_mb == 0:
        try:
            details = query_job_details(current.job_id)
            g, c, m = parse_tres(details.get("TRES") or details.get("ReqTRES", ""))
            current = QueueJob(
                job_id=current.job_id, user=current.user, partition=current.partition,
                name=current.name, state=current.state,
                cpus=c or current.cpus, gpus=g or current.gpus, mem_mb=m or current.mem_mb,
                reason=current.reason, submit_ts=current.submit_ts,
            )
        except Exception:
            pass
    profile, cpus = plan_next_slice(node, current, fallback_gpus=args.fallback_gpus)
    print(f"NEXT_GPUS={profile.gpus}")
    print(f"NEXT_CPUS={cpus}")
    print(f"NEXT_MEM={profile.mem_gb}G")
    print(f"NEXT_TIME={profile.wall_time}")
    return 0


def cmd_check_upgrade(args: argparse.Namespace) -> int:
    node_name = args.node or detect_default_node()
    node = query_node(node_name)
    jobs = query_squeue()
    user = args.user or os.environ.get("USER", "")
    # Fill current job's exact TRES memory from scontrol if squeue omitted it.
    patched: list[QueueJob] = []
    for job in jobs:
        if job.job_id == args.current_job:
            try:
                details = query_job_details(job.job_id)
                g, c, m = parse_tres(details.get("TRES") or details.get("ReqTRES", ""))
                job = QueueJob(
                    job_id=job.job_id, user=job.user, partition=job.partition,
                    name=job.name, state=job.state,
                    cpus=c or job.cpus, gpus=g or job.gpus, mem_mb=m or job.mem_mb,
                    reason=job.reason, submit_ts=job.submit_ts,
                )
            except Exception:
                pass
        patched.append(job)
    ok, reason, _ = should_upgrade_running_job(node, patched, args.current_job, user)
    print(reason)
    return 0 if ok else 1


def _load_queue_meta(run_dir: Path) -> dict[str, str]:
    meta_path = run_dir / ".queue_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text())
        return {str(k): str(v) for k, v in data.items() if v is not None}
    except Exception:
        return {}


def cmd_adjust_queue(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser()
    if (run_dir / "STOP").exists():
        print("skip: STOP marker present")
        return 0
    script = Path(args.script).expanduser()
    if not script.is_file():
        print(f"skip: script missing: {script}", file=sys.stderr)
        return 1

    node_name = args.node or detect_default_node()
    node = query_node(node_name)
    jobs = query_squeue()
    user = args.user or os.environ.get("USER", "")

    # Enrich the pending target job with exact ReqTRES and EligibleTime from scontrol.
    eligible_override: float | None = None
    mine_pending = [j for j in jobs if j.user == user and j.name == args.job_name and j.state == "PENDING"]
    patched: list[QueueJob] = list(jobs)
    if len(mine_pending) == 1:
        pjob = mine_pending[0]
        try:
            details = query_job_details(pjob.job_id)
            g, c, m = parse_tres(details.get("ReqTRES", ""))
            eligible_override = parse_slurm_time(details.get("EligibleTime", ""))
            updated = QueueJob(
                job_id=pjob.job_id, user=pjob.user, partition=pjob.partition,
                name=pjob.name, state=pjob.state,
                cpus=c or pjob.cpus, gpus=g or pjob.gpus, mem_mb=m or pjob.mem_mb,
                reason=details.get("Reason", pjob.reason).strip("()"),
                submit_ts=pjob.submit_ts, eligible_ts=eligible_override,
            )
            patched = [updated if j.job_id == pjob.job_id else j for j in jobs]
        except Exception:
            pass

    action, pending_job, target = plan_queue_adjustment(
        node, patched, args.job_name, user, now_ts=time.time(),
        min_wait_secs=args.min_wait_secs, eligible_ts_override=eligible_override,
    )
    if action != "replace" or pending_job is None or target is None:
        print(action)
        return 0

    profile, target_cpus = target
    meta = _load_queue_meta(run_dir)
    export_parts = ["ALL"]
    if "min_update" in meta:
        export_parts.append(f"GZ_SEQ_MIN_UPDATE={meta['min_update']}")
    if "target_updates" in meta:
        export_parts.append(f"GZ_TARGET_UPDATES={meta['target_updates']}")
    if "prev_job" in meta:
        export_parts.append(f"GZ_SEQ_PREV={meta['prev_job']}")

    sbatch_cmd = [
        "sbatch", "--hold", "--parsable",
        "-p", args.partition,
        f"--gres=gpu:{profile.gpus}",
        "-c", str(target_cpus),
        f"--mem={profile.mem_gb}G",
        "-t", profile.wall_time,
        "--no-requeue",
        "--signal=B:USR1@900",
        "-J", args.job_name,
        f"--output={run_dir}/slurm-%j.out",
        f"--export={','.join(export_parts)}",
        str(script),
    ]
    if args.dry_run:
        print(f"dry-run: would replace pending job {pending_job.job_id} "
              f"({pending_job.gpus} GPUs, {pending_job.cpus} CPUs) with "
              f"{profile.gpus} GPUs, {target_cpus} CPUs ({profile.wall_time})")
        print("cmd:", " ".join(sbatch_cmd))
        return 0

    new_id = _run(sbatch_cmd).strip().split(";", 1)[0]
    # Re-verify the old job did not start while sbatch was running.
    try:
        state_now = _run(["squeue", "-h", "-j", pending_job.job_id, "-o", "%T"]).strip().upper()
    except subprocess.CalledProcessError:
        state_now = ""
    if state_now != "PENDING":
        subprocess.run(["scancel", new_id], check=False, capture_output=True)
        print(f"abort: old job {pending_job.job_id} changed state to {state_now!r}; cancelled new job {new_id}")
        return 0

    subprocess.run(["scancel", pending_job.job_id], check=True, capture_output=True)
    subprocess.run(["scontrol", "release", new_id], check=True, capture_output=True)
    print(f"replaced pending job {pending_job.job_id} ({pending_job.gpus}g/{pending_job.cpus}c) "
          f"-> {new_id} ({profile.gpus}g/{target_cpus}c/{profile.wall_time})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dynamic 1/2/3-GPU SLURM helper for Velocity.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_layout = sub.add_parser("layout", help="Print shell assignments for GPU count layout.")
    p_layout.add_argument("--gpus", type=int, required=True)
    p_layout.set_defaults(func=cmd_layout)

    p_next = sub.add_parser("plan-next", help="Plan next slice resources at slice end.")
    p_next.add_argument("--current-job", default="")
    p_next.add_argument("--node", default="")
    p_next.add_argument("--fallback-gpus", type=int, default=2)
    p_next.set_defaults(func=cmd_plan_next)

    p_up = sub.add_parser("check-upgrade", help="Check whether a 1-GPU job can safely upgrade.")
    p_up.add_argument("--current-job", required=True)
    p_up.add_argument("--user", default="")
    p_up.add_argument("--node", default="")
    p_up.set_defaults(func=cmd_check_upgrade)

    p_adj = sub.add_parser("adjust-queue", help="Adjust a stuck pending job to fit free GPUs/CPUs.")
    p_adj.add_argument("--job-name", required=True)
    p_adj.add_argument("--run-dir", required=True)
    p_adj.add_argument("--script", required=True)
    p_adj.add_argument("--partition", default="normal")
    p_adj.add_argument("--user", default="")
    p_adj.add_argument("--node", default="")
    p_adj.add_argument("--min-wait-secs", type=int, default=900)
    p_adj.add_argument("--dry-run", action="store_true")
    p_adj.set_defaults(func=cmd_adjust_queue)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
