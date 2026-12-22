"""GPU gradient averaging for ranks that share GPUs (train.history_shared_reduce)."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_shared_reduce import SharedGpuReducer, _sum_local, plan_groups


def test_plan_groups_orders_ranks_and_picks_the_lowest_as_leader():
    groups, leaders = plan_groups([0, 1, 0, 1, 0, 1, 0, 1])
    assert groups == {0: [0, 2, 4, 6], 1: [1, 3, 5, 7]}
    assert leaders == [0, 1]
    groups, leaders = plan_groups([1, 1, 0])
    assert groups == {1: [0, 1], 0: [2]} and leaders == [0, 2]


@pytest.mark.parametrize("pressure,after,expected", [
    (False, 99, set()),
    (True, 21, {2}),
    (True, 20, {0, 2}),
    (True, 4, {0, 2}),
])
def test_trim_on_one_gpu_keeps_collectives_in_step(monkeypatch, pressure, after, expected):
    devices = [0, 1, 0, 1]
    # Rank 0 sees pressure. Rank 2 has more idle allocator memory.
    reports = [[20 if pressure else 21, 100, 3], [67, 100, 4],
               [21, 100, 7], [68, 100, 5]]
    reads = [[-1], [-1], [after], [-1]]
    for rank, index in enumerate(devices):
        reducer = object.__new__(SharedGpuReducer)
        reducer.device = torch.device("cuda", index)
        reducer.rank, reducer.world_size = rank, len(devices)
        reducer.groups, _ = plan_groups(devices)
        calls = []
        readings = iter([reports[rank][:2], [after, 100]])
        replies = iter([reports, reads])

        def gather(outputs, tensor):
            reply = next(replies)
            assert tensor.tolist() == reply[rank]
            for row, out in zip(reply, outputs, strict=True):
                out.copy_(torch.tensor(row))
            calls.append("gather")

        monkeypatch.setattr(dist, "all_gather", gather)
        monkeypatch.setattr(dist, "barrier", lambda: calls.append("barrier"))
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: next(readings))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 9)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device:
                            9 if "release" in calls else 9 + reports[rank][2])
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("release"))
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
        row = reducer.trim_allocator()
        assert row["first_rank"] == (2 if index == 0 and pressure else None)
        assert row["free_after_first"] == (after if index == 0 and pressure else None)
        assert row["skipped"] == (rank not in expected)
        assert row["fallback"] == (index == 0 and len(expected) == 2)
        assert row["reserved_after"] == (9 if rank in expected else row["reserved_before"])
        assert calls.count("release") == calls.count("sync") == int(rank in expected)
        assert [c for c in calls if c in ("gather", "barrier")] == (
            ["gather"] * (1 + int(pressure)) + ["barrier"] * int(len(expected) == 2))


def test_ipc_backend_is_offered_and_needs_cuda(tmp_path):
    from train.history_ddp import DDP_BACKENDS, HistoryDDPTrainer, build_parser
    assert "ipc" in DDP_BACKENDS
    assert build_parser().parse_args(["--output", "x", "--ddp-backend", "ipc"]).ddp_backend == "ipc"
    with pytest.raises(ValueError, match="requires a CUDA device"):
        from tests.test_history_ddp import small_config
        HistoryDDPTrainer(small_config(), tmp_path / "cpu-ipc", device="cpu", ddp_backend="ipc")


def test_fused_sum_opt_in_and_resume():
    from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
    from train.history_ddp import build_parser
    assert "ddp_fused_local_sum" not in config_dict(HistoryPPOConfig())
    opts = ["--output", "x", "--ddp-fused-local-sum"]
    assert build_parser().parse_args(opts).ddp_fused_local_sum
    assert parse_resume_overrides(["ddp_fused_local_sum=true"]) == {"ddp_fused_local_sum": True}


@pytest.mark.parametrize("local", [1, 2, 3, 4, 5])
def test_local_sum_bit_pattern_tail_and_inputs(local):
    device = "cpu"
    if local in (3, 4):
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip("triton")
        device = "cuda"
    generator = torch.Generator().manual_seed(local + 273)
    for size in (1, 2047, 2048, 2049, 100003):
        original = torch.randn((local, size), generator=generator)
        if size > 1:
            original[:, 0] = torch.tensor([2.**30, 1., -2.**30, 3., -7.])[:local]
            original[:, 1] = -0.
            original[:, 2] = 1.e-42
        values = [x.to(device).clone() for x in original]
        ref = torch.empty_like(values[0])
        out = torch.empty_like(ref)
        _sum_local(ref, values[0], values[1:], False)
        _sum_local(out, values[0], values[1:], True)
        assert torch.equal(ref.view(torch.int32), out.view(torch.int32))
        assert torch.equal(torch.stack(values).cpu().view(torch.int32), original.view(torch.int32))


def _worker(rank, world, port, devices, numel, out, fused):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.cuda.set_device(devices[rank])
        device = torch.device("cuda", devices[rank])
        reducer = SharedGpuReducer(numel, device, rank, world, fused_local_sum=fused)
        results = []
        for step in range(3):
            g = torch.Generator().manual_seed(1000 * step + rank)
            local = torch.randn(numel, generator=g)
            results.append(reducer.reduce(local.to(device)).cpu())
        out[rank] = torch.stack(results)
        # The same storage now holds two gradients and the active-rank count.
        params = [torch.nn.Parameter(torch.empty(250, 400, device=device)),
                  torch.nn.Parameter(torch.empty(2, device=device))]
        assert sum(p.numel() for p in params) + 1 == numel
        for active in (world, world - 1, 0, 1, world):
            # Use a non-contiguous gradient, one missing gradient and stale
            # gradients on the inactive ranks (all of which must be ignored).
            params[0].grad = torch.full((400, 250), float(rank + 1), device=device).t()
            params[1].grad = None if rank else torch.tensor([6., -6.], device=device)
            assert reducer.average_gradients(params, rank < active) == active
            if not active:
                continue
            first, second = (p.grad for p in params)
            assert (first == (active + 1) / 2).all()
            assert torch.equal(second, torch.tensor([6., -6.], device=device) / active)
            first.mul_(rank + 1)
            torch.cuda.synchronize()
            dist.barrier()
            assert (first == (active + 1) / 2 * (rank + 1)).all()
        del first, second
        for p in params:
            p.grad = None
        # Exercise actual Gloo ordering and CUDA reclamation between two
        # reductions. Force the pressure reading without exhausting the device.
        if fused:
            from unittest.mock import patch
            for free in (15, 21):
                with patch.object(torch.cuda, "mem_get_info", return_value=(free, 100)):
                    record = reducer.trim_allocator()
                assert record["skipped"] == (free == 21)
                assert record["fallback"] == (free == 15)
                flat = torch.ones(numel, device=device)
                assert (reducer.reduce(flat) == world).all()
        reducer.close()
        assert not reducer.peers and reducer.leader_sum is None
        assert reducer.buffer is reducer.accumulator is reducer.grad_views is None

    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_four_ranks_on_one_gpu_agree_bitwise_and_match_the_host_sum(spread, capfd, fused):
    if fused:
        pytest.importorskip("triton")
    if spread and torch.cuda.device_count() < 2:
        pytest.skip("needs multiple GPUs")
    gpus = torch.cuda.device_count() if spread else 1
    world = 4
    devices = [r % gpus for r in range(world)]
    numel = 100_003
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    manager = mp.get_context("spawn").Manager()
    out = manager.dict()
    mp.start_processes(_worker, args=(world, port, devices, numel, out, fused), nprocs=world,
                       start_method="spawn")
    assert "Producer process has been terminated before all shared CUDA tensors released" not in capfd.readouterr().err
    first = out[0]
    for rank in range(1, world):
        assert torch.equal(out[rank], first), f"rank {rank} differs from rank 0"
    for step in range(3):
        want = sum(torch.randn(numel, generator=torch.Generator().manual_seed(1000 * step + r))
                   .double() for r in range(world))
        assert torch.allclose(first[step].double(), want, rtol=0, atol=1e-5)
