"""Data-parallel history PPO: one rank is the base trainer; ranks stay identical,
average real-minibatch gradients, learn, and collect different trajectories."""
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryPPOConfig, HistoryTrainer


def small_config(**overrides) -> HistoryPPOConfig:
    values = dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90, seed=3,
                  updates=2, epochs=1, minibatch_matches=2, snapshot_updates=1)
    values.update(overrides)
    return HistoryPPOConfig(**values)


def test_single_rank_matches_base_trainer(tmp_path):
    previous = (torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True)
    try:
        base = HistoryTrainer(small_config(), tmp_path / "base")
        ddp = HistoryDDPTrainer(small_config(), tmp_path / "ddp", rank=0, world_size=1)
        for _ in range(2):
            a, b = base.update(), ddp.update()
            assert a["update_samples"] == b["update_samples"]
            assert a["policy_loss"] == b["policy_loss"]
        for p, q in zip(base.actor.state_dict().values(), ddp.actor.state_dict().values()):
            assert torch.equal(p, q)
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def _worker(rank, world, port, root, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        trainer = HistoryDDPTrainer(small_config(), os.path.join(root, f"rank-{rank}"),
                                    rank=rank, world_size=world)
        # Gradient averaging over ranks that had a real minibatch.
        params = trainer.parameters_all()
        for p in params:
            p.grad = torch.full_like(p, float(rank + 1))
        count = trainer.reduce_gradients(real=rank == 0 or rank == 1)
        averaged = float(params[0].grad.flatten()[0])
        initial = [p.detach().clone() for p in trainer.actor.parameters()]
        lines = [trainer.update() for _ in range(2)]
        changed = any(not torch.equal(a, b) for a, b in zip(initial, trainer.actor.parameters()))
        checksum = float(sum(p.detach().double().sum() for p in trainer.parameters_all()))
        decisions = sum(int(l["step_decisions"]) for l in lines)
        first_obs = trainer.buffer.compact()["obs"][:1].copy()
        snapshots = sorted(trainer.population.metadata[i]["sha256"] for i in trainer.population.metadata)
        queue.put(dict(rank=rank, count=count, averaged=averaged, changed=changed,
                       checksum=checksum, decisions=decisions, lineage=trainer.lineage,
                       global_samples=lines[-1]["global_update_samples"],
                       samples=lines[-1]["update_samples"], first_obs=first_obs,
                       snapshots=snapshots, minibatches=[l["minibatches"] for l in lines],
                       global_update_seconds=lines[-1]["global_update_seconds"],
                       global_update_dps=lines[-1]["global_update_decisions_per_sec"],
                       ddp_backend=lines[-1]["ddp_backend"]))
    finally:
        dist.destroy_process_group()


def test_two_ranks_stay_synchronized_and_learn(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_worker, args=(r, 2, port, str(tmp_path), queue))
                 for r in range(2)]
    for p in processes:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in processes), key=lambda r: r["rank"])
    for p in processes:
        p.join(timeout=60)
        assert p.exitcode == 0
    a, b = results
    assert a["count"] == b["count"] == 2 and a["averaged"] == b["averaged"] == 1.5
    assert a["changed"] and b["changed"]
    assert a["checksum"] == b["checksum"]
    assert a["lineage"] == b["lineage"]
    assert a["snapshots"] == b["snapshots"] and a["snapshots"]
    assert a["minibatches"] == b["minibatches"]
    assert a["global_samples"] == b["global_samples"] == a["samples"] + b["samples"]
    assert a["global_update_seconds"] == b["global_update_seconds"] > 0
    assert a["global_update_dps"] == b["global_update_dps"] > 0
    assert a["ddp_backend"] == b["ddp_backend"] == "gloo"
    # Different environments and seat RNG per rank.
    assert not np.array_equal(a["first_obs"], b["first_obs"])


def _resume_worker(rank, world, port, root, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        config = small_config(updates=4)
        first = HistoryDDPTrainer(config, os.path.join(root, f"a-{rank}"), rank=rank, world_size=world)
        for _ in range(2):
            first.update()
        path = os.path.join(root, "latest.pt")
        if rank == 0:
            first.save(path)
        dist.barrier()
        before = dict(first.progress)
        lineage = first.lineage
        second = HistoryDDPTrainer(config, os.path.join(root, f"b-{rank}"), rank=rank,
                                   world_size=world, resume=path)
        resumed_progress = dict(second.progress)
        line = second.update()
        queue.put(dict(rank=rank, lineage=second.lineage, same_lineage=second.lineage == lineage,
                       updates_before=before["updates"], updates_resumed=resumed_progress["updates"],
                       update_after=line["update"],
                       checksum=float(sum(p.detach().double().sum() for p in second.parameters_all())),
                       snapshots=sorted(m["sha256"] for m in second.population.metadata.values())))
    finally:
        dist.destroy_process_group()


def test_two_ranks_resume_one_lineage(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_resume_worker, args=(r, 2, port, str(tmp_path), queue))
                 for r in range(2)]
    for p in processes:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in processes), key=lambda r: r["rank"])
    for p in processes:
        p.join(timeout=60)
        assert p.exitcode == 0
    a, b = results
    assert a["same_lineage"] and b["same_lineage"] and a["lineage"] == b["lineage"]
    assert a["updates_resumed"] == b["updates_resumed"] == a["updates_before"] == 2
    assert a["update_after"] == b["update_after"] == 3
    assert a["checksum"] == b["checksum"]
    assert a["snapshots"] == b["snapshots"] and a["snapshots"]


def test_cuda_index_accepts_bare_cuda():
    from train.history_ddp import cuda_index
    assert cuda_index("cpu") is None and cuda_index("cuda") is None
    assert cuda_index("cuda:1") == 1


@pytest.mark.parametrize("response_mode", ["none", "auxiliary"])
def test_global_minibatch_matches_one_union_minibatch(tmp_path, monkeypatch, response_mode):
    """Two rank minibatches with ddp_global_minibatch give the gradient of one
    minibatch over their union (emulated in one process: the all-reduce adds
    the other half's statistics, the gradient average divides by two)."""
    import train.history_ddp as history_ddp
    config = small_config(ddp_global_minibatch=True, num_envs=6, response_mode=response_mode)
    trainer = HistoryDDPTrainer(config, tmp_path / "t", rank=0, world_size=1)
    trainer.collect()
    values = trainer.refresh_values()
    assert trainer.buffer.finalize(values, config.gamma, config.gae_lambda) > 8
    rows = trainer.buffer.samples
    halves = (rows[: len(rows) // 3], rows[len(rows) // 3:])   # unequal sizes
    params = trainer.parameters_all()

    def gradient(parts):
        for p in params:
            p.grad = None
        for index, part in enumerate(parts):
            other = halves[1 - index]
            extra = np.array([len(other), trainer.buffer.advantage[other].astype(np.float64).sum(),
                              np.square(trainer.buffer.advantage[other].astype(np.float64)).sum(),
                              1.0])
            monkeypatch.setattr(history_ddp.dist, "all_reduce",
                                lambda t, op=None: t.add_(torch.from_numpy(extra)))
            scale = trainer.global_minibatch(part)
            terms = trainer.minibatch_loss(part)
            trainer.advantage_moments = None
            ((scale / 2) * terms["policy_total"]).backward()
            ((scale / 2) * terms["value_total"]).backward()
        return [p.grad.detach().clone() for p in params]

    emulated = gradient(halves)
    for p in params:
        p.grad = None
    terms = trainer.minibatch_loss(rows)
    terms["policy_total"].backward()
    terms["value_total"].backward()
    reference = [p.grad.detach().clone() for p in params]
    for a, b in zip(emulated, reference):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    # Without the flag each rank normalizes its own half: a different gradient.
    trainer.config = small_config(num_envs=6, response_mode=response_mode)
    local = gradient(halves)
    assert any(not torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(local, reference))


def test_launcher_runs_ranks_and_checkpoints_rank_zero(tmp_path):
    from train.history_ddp import main
    output = tmp_path / "run"
    code = main(["--output", str(output), "--world-size", "2", "--ddp-global-minibatch",
                 "--num-envs", "3", "--steps-per-update", "90", "--width", "32", "--layers", "1",
                 "--heads", "4", "--updates", "2", "--minibatch-matches", "1",
                 "--snapshot-updates", "1", "--seed", "5", "--torch-threads", "1"])
    assert code == 0
    assert (output / "latest.pt").exists() and (output / "update-000002.pt").exists()
    assert not (output / "rank-1" / "latest.pt").exists()
    lines = [__import__("json").loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    other = (output / "rank-1" / "metrics.jsonl").read_text().splitlines()
    assert [l["update"] for l in lines] == [1, 2] and len(other) == 2
    assert lines[-1]["global_step_decisions"] > lines[-1]["step_decisions"]
    manifest = __import__("json").loads((output / "manifest.json").read_text())
    assert manifest["config"]["ddp_global_minibatch"] is True


def test_launcher_sigterm_stops_all_ranks_and_saves(tmp_path):
    import subprocess
    import sys
    import time
    output = tmp_path / "run"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(["python", "oracle", "."]))
    process = subprocess.Popen(
        [sys.executable, "-m", "train.history_ddp", "--output", str(output), "--world-size", "2",
         "--num-envs", "2", "--steps-per-update", "40", "--width", "32", "--layers", "1",
         "--heads", "4", "--updates", "1000", "--minibatch-matches", "1", "--seed", "9",
         "--torch-threads", "1", "--checkpoint-updates", "1000"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 300
    metrics = output / "metrics.jsonl"
    while time.time() < deadline and not (metrics.exists() and metrics.read_text().count("\n") >= 1):
        time.sleep(0.2)
    process.send_signal(__import__("signal").SIGTERM)
    _, stderr = process.communicate(timeout=300)
    assert process.returncode == 0, stderr.decode()[-2000:]
    rank0 = metrics.read_text().splitlines()
    rank1 = (output / "rank-1" / "metrics.jsonl").read_text().splitlines()
    assert len(rank0) == len(rank1) < 1000
    assert (output / "latest.pt").exists()


def test_resume_overrides_change_layout_and_are_recorded(tmp_path):
    from train.history_ppo import parse_resume_overrides
    first = HistoryTrainer(small_config(), tmp_path / "a")
    first.update()
    path = first.save(tmp_path / "a.pt")
    with pytest.raises(ValueError):
        HistoryTrainer(small_config(), tmp_path / "b", resume=path, resume_overrides={"lr": 1.0})
    with pytest.raises(ValueError):
        parse_resume_overrides(["entropy=0.1"])
    overrides = parse_resume_overrides(["num_envs=2", "minibatch-matches=1",
                                        "ddp_global_minibatch=true"])
    assert overrides == dict(num_envs=2, minibatch_matches=1, ddp_global_minibatch=True)
    second = HistoryTrainer(small_config(), tmp_path / "b", resume=path, resume_overrides=overrides)
    assert second.config.num_envs == 2 and second.env.num_envs == 2
    assert second.config_changes == [dict(at_update=1, changes=dict(
        ddp_global_minibatch=[False, True], minibatch_matches=[2, 1], num_envs=[4, 2]))]
    second.update()
    third = HistoryTrainer(small_config(), tmp_path / "c", resume=second.save(tmp_path / "b.pt"))
    assert third.config.num_envs == 2 and len(third.config_changes) == 1


def test_launcher_continues_single_process_lineage_with_global_counters(tmp_path):
    import json
    from train.history_ddp import main
    base = HistoryTrainer(small_config(num_envs=4), tmp_path / "base")
    base.update()
    path = base.save(tmp_path / "base.pt")
    before = dict(base.progress)
    output = tmp_path / "run"
    code = main(["--output", str(output), "--world-size", "2", "--resume", str(path),
                 "--updates", "3", "--resume-set", "num_envs=2",
                 "--resume-set", "minibatch_matches=1",
                 "--resume-set", "ddp_global_minibatch=true", "--torch-threads", "1"])
    assert code == 0
    lines = [json.loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    other = [json.loads(l) for l in (output / "rank-1" / "metrics.jsonl").read_text().splitlines()]
    assert [l["update"] for l in lines] == [2, 3]
    steps = sum(a["step_decisions"] + b["step_decisions"] for a, b in zip(lines, other))
    assert lines[-1]["decisions"] == other[-1]["decisions"] == before["decisions"] + steps
    payload = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
    assert payload["progress"]["decisions"] == lines[-1]["decisions"]
    assert payload["lineage"] == base.lineage
    assert payload["config"]["num_envs"] == 2 and payload["config"]["ddp_global_minibatch"]
    assert payload["config_changes"][0]["changes"]["num_envs"] == [4, 2]


def test_spread_gpus_assigns_ranks_round_robin_and_keeps_explicit_index():
    from train.history_ddp import rank_cuda_index
    assert [rank_cuda_index("cuda", r, True, 2) for r in range(4)] == [0, 1, 0, 1]
    assert [rank_cuda_index("cuda", r, True, 1) for r in range(3)] == [0, 0, 0]
    assert [rank_cuda_index("cuda", r, False, 2) for r in range(2)] == [None, None]
    assert [rank_cuda_index("cuda:1", r, True, 2) for r in range(2)] == [1, 1]
    assert [rank_cuda_index("cpu", r, True, 2) for r in range(2)] == [None, None]
    from train.history_ddp import build_parser
    assert build_parser().parse_args(["--output", "x", "--spread-gpus"]).spread_gpus is True
    assert build_parser().parse_args(["--output", "x"]).ddp_backend == "gloo"
    assert build_parser().parse_args(["--output", "x", "--ddp-backend", "nccl"]).ddp_backend == "nccl"


def test_validate_nccl_devices_requires_distinct_cuda_device_per_rank():
    from train.history_ddp import main, validate_nccl_devices
    assert validate_nccl_devices("cuda", 2, True, 2) == [0, 1]
    assert validate_nccl_devices("cuda", 2, True, 4) == [0, 1]
    assert validate_nccl_devices("cuda", 1, False, 1) == [0]
    assert validate_nccl_devices("cuda:1", 1, False, 2) == [1]
    # CPU or missing GPUs.
    with pytest.raises(ValueError, match="CUDA"):
        validate_nccl_devices("cpu", 2, True, 2)
    with pytest.raises(ValueError, match="visible CUDA"):
        validate_nccl_devices("cuda", 2, True, 0)
    # Fewer GPUs than ranks.
    with pytest.raises(ValueError, match="visible CUDA"):
        validate_nccl_devices("cuda", 4, True, 2)
    # world_size == gpu_count is NOT enough when both ranks land on GPU 0 or 1.
    with pytest.raises(ValueError, match="distinct CUDA"):
        validate_nccl_devices("cuda", 2, False, 2)
    with pytest.raises(ValueError, match="distinct CUDA"):
        validate_nccl_devices("cuda:0", 2, True, 2)
    with pytest.raises(ValueError, match="distinct CUDA"):
        validate_nccl_devices("cuda:1", 2, True, 2)
    # Out-of-range explicit index.
    with pytest.raises(ValueError, match="invalid CUDA device"):
        validate_nccl_devices("cuda:2", 1, False, 2)
    # CLI pre-spawn guard rejects CPU / invalid NCCL setup immediately.
    with pytest.raises(SystemExit):
        main(["--output", "x", "--world-size", "2", "--ddp-backend", "nccl", "--device", "cpu"])


def test_nccl_runtime_duplicate_device_guard_and_gradient_routing(tmp_path, monkeypatch):
    import train.history_ddp as history_ddp
    with pytest.raises(ValueError, match="ddp_backend"):
        HistoryDDPTrainer(small_config(), tmp_path / "bad-backend", ddp_backend="mpi")
    with pytest.raises(ValueError, match="CUDA device"):
        HistoryDDPTrainer(small_config(), tmp_path / "cpu-nccl", device="cpu", ddp_backend="nccl")

    # Simulate a 2-rank init where both ranks report GPU 0: must fail before new_group("nccl").
    new_group_calls: list[dict] = []
    monkeypatch.setattr(history_ddp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(history_ddp.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(history_ddp.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(history_ddp.torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(history_ddp.dist, "new_group",
                        lambda **kw: new_group_calls.append(kw) or "nccl-group")

    def fake_all_gather_dup(out, obj):
        out[:] = [0, 0]

    monkeypatch.setattr(history_ddp.dist, "all_gather_object", fake_all_gather_dup)
    orig_super_init = history_ddp.HistoryTrainer.__init__

    def cpu_super_init(self, config, output, device="cpu", **kw):
        orig_super_init(self, config, output, device="cpu", **kw)
        self.device = torch.device("cuda")

    monkeypatch.setattr(history_ddp.HistoryTrainer, "__init__", cpu_super_init)
    with pytest.raises(ValueError, match="distinct CUDA"):
        HistoryDDPTrainer(small_config(), tmp_path / "dup-gpu", device="cuda",
                          rank=0, world_size=2, ddp_backend="nccl")
    assert not new_group_calls

    # Distinct devices create the dedicated NCCL gradient group and log ddp_backend.
    monkeypatch.setattr(history_ddp.dist, "all_gather_object",
                        lambda out, obj: out.__setitem__(slice(None), [0, 1]))
    monkeypatch.setattr(history_ddp.dist, "broadcast_object_list", lambda shared, src=0: None)
    monkeypatch.setattr(history_ddp.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    trainer = HistoryDDPTrainer(small_config(), tmp_path / "ok-nccl", device="cuda",
                                rank=0, world_size=2, ddp_backend="nccl")
    assert new_group_calls == [{"backend": "nccl"}]
    assert trainer.grad_group == "nccl-group"
    events = [__import__("json").loads(line)
              for line in (tmp_path / "ok-nccl" / "population.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "ddp" and e.get("ddp_backend") == "nccl" for e in events)

    # Now test reduce_gradients routing: count uses default Gloo group, bulk flat uses grad_group.
    calls: list[tuple[tuple[int, ...], object]] = []
    params = trainer.parameters_all()

    # Case 1: count == 0 skips NCCL all_reduce and leaves gradients untouched.
    for p in params:
        p.grad = torch.full_like(p, 7.0)
    monkeypatch.setattr(history_ddp.dist, "all_reduce",
                        lambda t, op=None, group=None: calls.append((tuple(t.shape), group)))
    assert trainer.reduce_gradients(real=False) == 0
    assert calls == [((1,), None)]
    assert float(params[0].grad.flatten()[0]) == 7.0

    # Case 2: real=True with simulated second rank contributing 3.0 -> average of (1.0, 3.0) = 2.0.
    calls.clear()
    for p in params:
        p.grad = torch.full_like(p, 1.0)

    def fake_all_reduce_two(t, op=None, group=None):
        calls.append((tuple(t.shape), group))
        if group is None:
            t.add_(1)          # other rank also real -> count = 2
        else:
            t.add_(3.0)        # other rank gradient = 3.0

    monkeypatch.setattr(history_ddp.dist, "all_reduce", fake_all_reduce_two)
    assert trainer.reduce_gradients(real=True) == 2
    assert len(calls) == 2 and calls[0] == ((1,), None) and calls[1][1] == "nccl-group"
    assert all(torch.equal(p.grad, torch.full_like(p, 2.0)) for p in params)

    # Case 3: real=False while other rank had real=True with grad 5.0 -> count = 1, receives 5.0.
    calls.clear()
    for p in params:
        p.grad = torch.full_like(p, 99.0)  # must be ignored since real=False

    def fake_all_reduce_one(t, op=None, group=None):
        calls.append((tuple(t.shape), group))
        if group is None:
            t.add_(1)          # local 0 + other 1 = 1
        else:
            assert torch.equal(t, torch.zeros_like(t))
            t.add_(5.0)

    monkeypatch.setattr(history_ddp.dist, "all_reduce", fake_all_reduce_one)
    assert trainer.reduce_gradients(real=False) == 1
    assert len(calls) == 2 and calls[0][1] is None and calls[1][1] == "nccl-group"
    assert all(torch.equal(p.grad, torch.full_like(p, 5.0)) for p in params)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs at least two CUDA GPUs")
def test_launcher_two_ranks_nccl_backend_cuda(tmp_path):
    import json
    from train.history_ddp import main
    output = tmp_path / "run-nccl"
    code = main(["--output", str(output), "--world-size", "2", "--device", "cuda",
                 "--spread-gpus", "--ddp-backend", "nccl", "--ddp-global-minibatch",
                 "--num-envs", "3", "--steps-per-update", "90", "--width", "32", "--layers", "1",
                 "--heads", "4", "--updates", "2", "--minibatch-matches", "1",
                 "--snapshot-updates", "1", "--seed", "5", "--torch-threads", "1"])
    assert code == 0
    lines = [json.loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    assert [l["update"] for l in lines] == [1, 2]
    assert all(l["ddp_backend"] == "nccl" for l in lines)
    assert all(l["global_update_seconds"] > 0 and l["global_update_decisions_per_sec"] > 0
               for l in lines)
