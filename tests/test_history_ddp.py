"""Data-parallel history PPO: one rank is the base trainer; ranks stay identical,
average real-minibatch gradients, learn, and collect different trajectories."""
import json
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers import torch_mode
from tests.support.models import small_config
from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryTrainer


def test_single_rank_matches_base_trainer(tmp_path):
    with torch_mode(deterministic=True):
        base = HistoryTrainer(small_config(), tmp_path / "base")
        ddp = HistoryDDPTrainer(small_config(), tmp_path / "ddp", rank=0, world_size=1)
        for _ in range(2):
            a, b = base.update(), ddp.update()
            assert a["update_samples"] == b["update_samples"]
            assert a["policy_loss"] == b["policy_loss"]
        for p, q in zip(base.actor.state_dict().values(), ddp.actor.state_dict().values()):
            assert torch.equal(p, q)


def _resume_one_lineage(first, rank, root):
    """Rank 0 saves; every rank resumes the same lineage and takes one more update."""
    path = os.path.join(root, "latest.pt")
    if rank == 0:
        first.save(path)
    dist.barrier()
    before = dict(first.progress)
    second = HistoryDDPTrainer(small_config(updates=4), os.path.join(root, f"b-{rank}"), rank=rank,
                               world_size=dist.get_world_size(), resume=path)
    resumed_progress = dict(second.progress)
    line = second.update()
    return dict(same_lineage=second.lineage == first.lineage,
                updates_before=before["updates"], updates_resumed=resumed_progress["updates"],
                update_after=line["update"],
                resumed_checksum=float(sum(p.detach().double().sum() for p in second.parameters_all())),
                resumed_snapshots=sorted(m["sha256"] for m in second.population.metadata.values()))


def _worker(rank, world, port, root, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        trainer = HistoryDDPTrainer(small_config(), os.path.join(root, f"rank-{rank}"),
                                    rank=rank, world_size=world)
        manifest = json.loads((trainer.output / "manifest.json").read_text())
        assert manifest["distributed"] == dict(rank=rank, world_size=world, ddp_backend="gloo")
        # Gradient averaging over ranks that had a real minibatch.
        params = trainer.parameters_all()
        for p in params:
            p.grad = torch.full_like(p, float(rank + 1))
        count = trainer.reduce_gradients(real=True)
        averaged = float(params[0].grad.flatten()[0])
        initial = [p.detach().clone() for p in trainer.actor.parameters()]
        lines = [trainer.update() for _ in range(2)]
        changed = any(not torch.equal(a, b) for a, b in zip(initial, trainer.actor.parameters()))
        checksum = float(sum(p.detach().double().sum() for p in trainer.parameters_all()))
        first_obs = trainer.buffer.compact()["obs"][:1].copy()
        snapshots = sorted(trainer.population.metadata[i]["sha256"] for i in trainer.population.metadata)
        queue.put(dict(rank=rank, count=count, averaged=averaged, changed=changed,
                       checksum=checksum, lineage=trainer.lineage,
                       global_samples=lines[-1]["global_update_samples"],
                       samples=lines[-1]["update_samples"], first_obs=first_obs,
                       snapshots=snapshots, minibatches=[l["minibatches"] for l in lines],
                       global_update_seconds=lines[-1]["global_update_seconds"],
                       global_update_dps=lines[-1]["global_update_decisions_per_sec"],
                       ddp_backend=lines[-1]["ddp_backend"], **_resume_one_lineage(trainer, rank, root)))
        # Both ranks must detect divergence in either direction and invalid sums.
        with torch.no_grad():
            for value in (float(rank), -float(rank), float("nan") if rank else 0.0, float("inf")):
                params[-1].fill_(value)
                with pytest.raises(RuntimeError, match="parameter checksum mismatch"):
                    trainer.check_synchronized()
    finally:
        dist.destroy_process_group()


def test_two_ranks_stay_synchronized_learn_and_resume_one_lineage(tmp_path):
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
    for rank in range(2):
        for segment, first_event in (("rank", "start"), ("b", "resume")):
            path = tmp_path / f"{segment}-{rank}" / "population.jsonl"
            events = [json.loads(row) for row in path.read_text().splitlines()]
            assert events[0]["event"] == first_event
            assert {event["lineage"] for event in events} == {a["lineage"]}
    assert a["snapshots"] == b["snapshots"] and a["snapshots"]
    assert a["minibatches"] == b["minibatches"]
    assert a["global_samples"] == b["global_samples"] == a["samples"] + b["samples"]
    assert a["global_update_seconds"] == b["global_update_seconds"] > 0
    assert a["global_update_dps"] == b["global_update_dps"] > 0
    assert a["ddp_backend"] == b["ddp_backend"] == "gloo"
    # Different environments and seat RNG per rank.
    assert not np.array_equal(a["first_obs"], b["first_obs"])
    # Resume: one lineage, the same counters and weights on every rank.
    assert a["same_lineage"] and b["same_lineage"]
    assert a["updates_resumed"] == b["updates_resumed"] == a["updates_before"] == 2
    assert a["update_after"] == b["update_after"] == 3
    assert a["resumed_checksum"] == b["resumed_checksum"]
    assert a["resumed_snapshots"] == b["resumed_snapshots"] and a["resumed_snapshots"]


def test_parameter_checksums_use_one_fp64_collective(tmp_path, monkeypatch):
    trainer = HistoryDDPTrainer(small_config(), tmp_path)
    sums = torch.stack([p.detach().double().sum() for p in trainer.parameters_all()])
    calls = []

    def reduce(bounds, op):
        assert op == dist.ReduceOp.MAX and bounds.dtype == torch.float64
        calls.append(bounds.clone())

    monkeypatch.setattr(dist, "all_reduce", reduce)
    trainer.check_synchronized()
    assert len(calls) == 1
    assert torch.equal(calls[0], torch.stack((sums, -sums)))


def test_cuda_index_accepts_bare_cuda():
    from train.history_ddp import cuda_index
    assert cuda_index("cpu") is None and cuda_index("cuda") is None
    assert cuda_index("cuda:1") == 1


def test_advantage_reduction_once_per_epoch(tmp_path, monkeypatch):
    """An unequal final step, rank padding and an empty epoch keep their own moments."""
    trainer = HistoryDDPTrainer(small_config(ddp_global_minibatch=True), tmp_path)
    trainer.world_size = 2
    trainer.buffer.advantage = np.array([3., -1., 5.], np.float32)
    batches = [np.array([0, 1]), np.array([2])]
    monkeypatch.setattr(trainer, "minibatches", lambda: iter(batches))
    calls = []

    def reduce(tensor, op=None):
        calls.append(tuple(tensor.shape))
        if op == dist.ReduceOp.MAX:
            if int(tensor):
                tensor.fill_(3)
        else:
            # Other rank has [1], [7, 9] and [11] in its three steps.
            tensor += tensor.new_tensor([[1, 1, 1, 1], [2, 16, 130, 1], [1, 11, 121, 1]])

    monkeypatch.setattr(dist, "all_reduce", reduce)
    steps = list(trainer.epoch_batches(3))
    assert len(steps) == 3
    for (rows, totals), mean, scale in zip(steps, [1., 7., None], [4 / 3, 2 / 3, 1.]):
        trainer.advantage_moments = None
        assert trainer.global_minibatch(rows, totals) == scale
        assert trainer.advantage_moments == (None if mean is None else (mean, 2.))
    assert calls == [(1,), (3, 4)]
    assert list(trainer.epoch_batches(0)) == []
    assert calls[-1:] == [(1,)]


@pytest.mark.parametrize("response_mode", ["auxiliary"])
def test_global_minibatch_matches_one_union_minibatch(tmp_path, monkeypatch, response_mode):
    """Two rank minibatches with ddp_global_minibatch give the gradient of one
    minibatch over their union (emulated in one process: the all-reduce adds
    the other half's statistics, the gradient average divides by two), with and
    without match microbatches."""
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
            # Match microbatches keep the cross-rank advantage moments set above.
            trainer._accumulate_chunks(part, scale / 2)
            trainer.advantage_moments = None
        return [p.grad.detach().clone() for p in params]

    emulated = gradient(halves)
    trainer.config = small_config(ddp_global_minibatch=True, num_envs=6, response_mode=response_mode,
                                  microbatch_matches=1)
    microbatched = gradient(halves)
    trainer.config = config
    for p in params:
        p.grad = None
    terms = trainer.minibatch_loss(rows)
    terms["policy_total"].backward()
    terms["value_total"].backward()
    reference = [p.grad.detach().clone() for p in params]
    for a, m, b in zip(emulated, microbatched, reference):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(m, b, rtol=1e-4, atol=1e-6)
    # Without the flag each rank normalizes its own half: a different gradient.
    trainer.config = small_config(num_envs=6, response_mode=response_mode)
    local = gradient(halves)
    assert any(not torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(local, reference))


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
    deadline = time.monotonic() + 300
    metrics = output / "metrics.jsonl"
    while process.poll() is None and time.monotonic() < deadline:
        if metrics.exists() and "\n" in metrics.read_text():
            break
        time.sleep(0.2)
    process.terminate()
    _, stderr = process.communicate(timeout=300)
    assert process.returncode == 0, stderr.decode()[-2000:]
    rank0 = metrics.read_text().splitlines()
    rank1 = (output / "rank-1" / "metrics.jsonl").read_text().splitlines()
    assert 0 < len(rank0) == len(rank1) < 1000
    saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
    assert saved["progress"]["updates"] == len(rank0)
    assert saved["progress"]["decisions"] == json.loads(rank0[-1])["decisions"]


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


def test_launcher_continues_single_process_lineage_with_global_counters(tmp_path, capfd):
    """The launcher runs two ranks, checkpoints on rank 0 only, and continues a
    single-process lineage with global counters."""
    import json

    from train.history_ddp import main
    base = HistoryTrainer(small_config(num_envs=4), tmp_path / "base")
    base.update()
    path = base.save(tmp_path / "base.pt")
    before = dict(base.progress)
    output = tmp_path / "run"
    code = main(["--output", str(output), "--world-size", "2", "--resume", str(path),
                 "--updates", "3", "--num-envs", "64", "--resume-set", "num_envs=2",
                 "--resume-set", "minibatch_matches=1",
                 "--resume-set", "ddp_global_minibatch=true", "--torch-threads", "1"])
    assert code == 0
    assert capfd.readouterr().err.count("--num-envs=64 ignored (effective=2)") == 1
    lines = [json.loads(l) for l in (output / "metrics.jsonl").read_text().splitlines()]
    other = [json.loads(l) for l in (output / "rank-1" / "metrics.jsonl").read_text().splitlines()]
    assert [l["update"] for l in lines] == [2, 3] and len(other) == 2
    assert (output / "latest.pt").exists() and not (output / "rank-1" / "latest.pt").exists()
    assert lines[-1]["global_step_decisions"] > lines[-1]["step_decisions"]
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
    assert build_parser().parse_args(["--output", "x", "--ddp-backend", "ipc"]).ddp_backend == "ipc"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--output", "x", "--ddp-backend", "nccl"])

def test_ipc_records_the_requested_transport_only_for_multiple_devices(monkeypatch):
    from types import SimpleNamespace

    trainer = HistoryDDPTrainer.__new__(HistoryDDPTrainer)
    trainer.rank, trainer.world_size, trainer.ddp_backend = 0, 8, "ipc"
    trainer.shared_reducer = SimpleNamespace(leaders=[0])
    monkeypatch.setenv("NCCL_SHM_USE_CUDA_MEMCPY", "1")
    assert "nccl_version" not in trainer.distributed_settings()
    trainer.shared_reducer.leaders.append(1)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 28, 9))
    record = trainer.distributed_settings()
    assert record["gpu_leaders"] == [0, 1] and record["nccl_version"] == (2, 28, 9)
    assert record["nccl_shm_use_cuda_memcpy"] == "1"
    monkeypatch.delenv("NCCL_SHM_USE_CUDA_MEMCPY")
    assert trainer.distributed_settings()["nccl_shm_use_cuda_memcpy"] is None
