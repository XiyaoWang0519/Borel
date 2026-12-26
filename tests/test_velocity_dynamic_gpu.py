"""Unit tests for scripts/velocity/dynamic_gpu.py (SLURM 1/2/3-GPU planning and safety guards)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock


_SPEC = importlib.util.spec_from_file_location(
    "dynamic_gpu", Path(__file__).resolve().parents[1] / "scripts" / "velocity" / "dynamic_gpu.py"
)
assert _SPEC is not None and _SPEC.loader is not None
dg = importlib.util.module_from_spec(_SPEC)
import sys
sys.modules["dynamic_gpu"] = dg
_SPEC.loader.exec_module(dg)


REAL_NODE_OUTPUT = (
    "NodeName=max-compute-11 Arch=x86_64 CoresPerSocket=54 "
    "CPUAlloc=216 CPUEfctv=216 CPUTot=216 CPULoad=56.87 "
    "Gres=gpu:l40s:3(S:0-1) RealMemory=1668288 AllocMem=1160768 FreeMem=60077 "
    "State=ALLOCATED CfgTRES=cpu=216,mem=1668288M,billing=216,gres/gpu=3 "
    "AllocTRES=cpu=216,mem=1160768M,billing=216,gres/gpu=3"
)


def _node(free_gpus: int, free_cpus: int, free_mem_gb: int = 500, state: str = "MIXED") -> dg.NodeResources:
    return dg.NodeResources(
        name="max-compute-11", state=state,
        cfg_gpus=3, alloc_gpus=3 - free_gpus,
        cfg_cpus=216, alloc_cpus=216 - free_cpus,
        cfg_mem_mb=1600 * 1024, alloc_mem_mb=(1600 - free_mem_gb) * 1024,
    )


def _job(job_id: str, user: str = "me", name: str = "gz-router4", state: str = "RUNNING",
         gpus: int = 1, cpus: int = 16, mem_gb: int = 80, reason: str = "None",
         submit_ts: float = 1000.0, eligible_ts: float | None = 1000.0,
         partition: str = "normal") -> dg.QueueJob:
    return dg.QueueJob(
        job_id=job_id, user=user, partition=partition, name=name, state=state,
        cpus=cpus, gpus=gpus, mem_mb=mem_gb * 1024, reason=reason,
        submit_ts=submit_ts, eligible_ts=eligible_ts,
    )


def test_parse_real_velocity_node_and_tres():
    node = dg.parse_scontrol_node(REAL_NODE_OUTPUT)
    assert node.name == "max-compute-11"
    assert node.usable
    assert node.cfg_gpus == 3 and node.alloc_gpus == 3 and node.free_gpus == 0
    assert node.cfg_cpus == 216 and node.alloc_cpus == 216 and node.free_cpus == 0
    assert node.cfg_mem_mb == 1668288 and node.alloc_mem_mb == 1160768
    assert dg.parse_gres_field("gres/gpu:2") == 2
    assert dg.parse_gres_field("gres/gpu:l40s:1") == 1
    assert dg.parse_gres_field("N/A") == 0
    assert dg.parse_mem_mb("160G") == 160 * 1024
    assert dg.parse_mem_mb("1668288M") == 1668288


def test_profiles_respect_velocity_2880_gpu_min_cap():
    for g, p in dg.PROFILES.items():
        hours, mins, secs = (int(x) for x in p.wall_time.split(":"))
        total_min = hours * 60 + mins + secs // 60
        assert g * total_min <= 2880
        assert total_min <= 1440
    # 1-GPU uses microbatch_matches=8 to keep exact 64-match global minibatch safely in 48 GB.
    assert dg.PROFILES[1].world_size * dg.PROFILES[1].num_envs == 1024
    assert dg.PROFILES[1].world_size * dg.PROFILES[1].minibatch_matches == 64
    assert dg.PROFILES[1].microbatch_matches == 8


def test_plan_next_queries_queue_only_for_current_job(monkeypatch, capsys):
    monkeypatch.setattr(dg, "query_node", lambda name: _node(free_gpus=1, free_cpus=16))
    queue = Mock(return_value=[_job("100")])
    monkeypatch.setattr(dg, "query_squeue", queue)
    args = ["plan-next", "--node", "test"]
    assert dg.main(args) == 0
    queue.assert_not_called()
    assert "NEXT_GPUS=1\n" in capsys.readouterr().out
    assert dg.main([*args, "--current-job", "100"]) == 0
    queue.assert_called_once_with()
    assert "NEXT_GPUS=2\n" in capsys.readouterr().out


def test_plan_next_slice_selects_3_2_or_1_gpus():
    # Holding 2 GPUs + 1 free GPU + 10 free CPUs -> 3 GPUs with 36 CPUs (16h)
    node = _node(free_gpus=1, free_cpus=10)
    prof, cpus = dg.plan_next_slice(node, _job("100", gpus=2, cpus=32, mem_gb=160))
    assert prof.gpus == 3 and cpus == 36 and prof.wall_time == "16:00:00"

    # Holding 2 GPUs + 1 free GPU + 0 free CPUs -> 32 total CPUs >= min 27 -> still grabs 3 GPUs with 32 CPUs
    node = _node(free_gpus=1, free_cpus=0)
    prof, cpus = dg.plan_next_slice(node, _job("100", gpus=2, cpus=32, mem_gb=160))
    assert prof.gpus == 3 and cpus == 32

    # Holding 2 GPUs + 0 free GPU -> stays on 2 GPUs (24h)
    node = _node(free_gpus=0, free_cpus=0)
    prof, cpus = dg.plan_next_slice(node, _job("100", gpus=2, cpus=32, mem_gb=160))
    assert prof.gpus == 2 and cpus == 32 and prof.wall_time == "24:00:00"

    # Holding 1 GPU + 0 free GPU -> stays on 1 GPU (24h)
    node = _node(free_gpus=0, free_cpus=10)
    prof, cpus = dg.plan_next_slice(node, _job("100", gpus=1, cpus=16, mem_gb=80))
    assert prof.gpus == 1 and cpus == 16 and prof.wall_time == "24:00:00"


def test_upgrade_blocked_when_other_user_queues_gpu():
    # Even if 1 GPU is idle, another user waiting for 2 GPUs would snatch both if we exit!
    node = _node(free_gpus=1, free_cpus=40)
    jobs = [
        _job("100", user="me", gpus=1, cpus=16, state="RUNNING"),
        _job("101", user="alice", name="other", gpus=2, cpus=24, state="PENDING", reason="Resources"),
    ]
    ok, reason, target = dg.should_upgrade_running_job(node, jobs, "100", "me")
    assert not ok and "101" in reason and target is None


def test_upgrade_ignores_held_and_dependency_pending_jobs():
    node = _node(free_gpus=1, free_cpus=20)
    jobs = [
        _job("100", user="me", gpus=1, cpus=16, state="RUNNING"),
        _job("101", user="alice", name="held", gpus=2, cpus=24, state="PENDING", reason="JobHeldUser"),
        _job("102", user="bob", name="dep", gpus=0, cpus=32, state="PENDING", reason="Dependency"),
    ]
    ok, _, target = dg.should_upgrade_running_job(node, jobs, "100", "me")
    assert ok and target is not None and target[0].gpus == 2 and target[1] == 32


def test_upgrade_blocked_when_competing_cpu_jobs_need_free_cpus():
    # 1 GPU free and 18 CPUs free, but another user has an active pending 16-CPU job.
    node = _node(free_gpus=1, free_cpus=18)
    jobs = [
        _job("100", user="me", gpus=1, cpus=16, state="RUNNING"),
        _job("102", user="bob", name="cpu-q", gpus=0, cpus=16, state="PENDING", reason="Priority", partition="short"),
    ]
    ok, reason, _ = dg.should_upgrade_running_job(node, jobs, "100", "me")
    assert not ok and "CPU" in reason


def test_upgrade_never_interrupts_2_gpu_job():
    node = _node(free_gpus=1, free_cpus=40)
    jobs = [_job("100", user="me", gpus=2, cpus=32, state="RUNNING")]
    ok, reason, _ = dg.should_upgrade_running_job(node, jobs, "100", "me")
    assert not ok and "only 1-GPU" in reason


def test_queue_adjustment_downgrades_stuck_pending_job_when_fewer_gpus_free():
    # Pending for 2 GPUs for 20 min, only 1 GPU + 20 CPUs free -> downgrade to 1 GPU.
    node = _node(free_gpus=1, free_cpus=20)
    jobs = [_job("200", user="me", state="PENDING", gpus=2, cpus=32, reason="Resources", eligible_ts=1000.0)]
    action, pjob, target = dg.plan_queue_adjustment(node, jobs, "gz-router4", "me", now_ts=2200.0, min_wait_secs=900)
    assert action == "replace" and pjob is not None and pjob.job_id == "200"
    assert target is not None and target[0].gpus == 1 and target[1] == 16

    # Not waited long enough (< 15 min) -> skip.
    action, _, _ = dg.plan_queue_adjustment(node, jobs, "gz-router4", "me", now_ts=1500.0, min_wait_secs=900)
    assert action.startswith("skip:")

    # Waiting on Dependency -> skip.
    dep_jobs = [_job("200", user="me", state="PENDING", gpus=2, cpus=32, reason="Dependency", eligible_ts=1000.0)]
    action, _, _ = dg.plan_queue_adjustment(node, dep_jobs, "gz-router4", "me", now_ts=5000.0, min_wait_secs=900)
    assert action.startswith("skip:")

    # Already fits free resources -> skip (let SLURM start it).
    node2 = _node(free_gpus=2, free_cpus=40)
    action, _, _ = dg.plan_queue_adjustment(node2, jobs, "gz-router4", "me", now_ts=5000.0, min_wait_secs=900)
    assert action.startswith("skip:")

    # 2 GPUs free, only 26 CPUs free, pending job asked for 2 GPUs / 32 CPUs -> trim CPUs to 26 on 2 GPUs!
    node_tight_cpu = _node(free_gpus=2, free_cpus=26)
    action, _, target = dg.plan_queue_adjustment(node_tight_cpu, jobs, "gz-router4", "me", now_ts=5000.0, min_wait_secs=900)
    assert action == "replace" and target is not None and target[0].gpus == 2 and target[1] == 26
