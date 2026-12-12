"""GPU gradient averaging for ranks that share GPUs (train.history_shared_reduce)."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_shared_reduce import SharedGpuReducer, plan_groups


def test_plan_groups_orders_ranks_and_picks_the_lowest_as_leader():
    groups, leaders = plan_groups([0, 1, 0, 1, 0, 1, 0, 1])
    assert groups == {0: [0, 2, 4, 6], 1: [1, 3, 5, 7]}
    assert leaders == [0, 1]
    groups, leaders = plan_groups([1, 1, 0])
    assert groups == {1: [0, 1], 0: [2]} and leaders == [0, 2]


def test_ipc_backend_is_offered_and_needs_cuda(tmp_path):
    from train.history_ddp import DDP_BACKENDS, HistoryDDPTrainer, build_parser
    assert "ipc" in DDP_BACKENDS
    assert build_parser().parse_args(["--output", "x", "--ddp-backend", "ipc"]).ddp_backend == "ipc"
    with pytest.raises(ValueError, match="requires a CUDA device"):
        from tests.test_history_ddp import small_config
        HistoryDDPTrainer(small_config(), tmp_path / "cpu-ipc", device="cpu", ddp_backend="ipc")


def _worker(rank, world, port, devices, numel, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.cuda.set_device(devices[rank])
        device = torch.device("cuda", devices[rank])
        reducer = SharedGpuReducer(numel, device, rank, world)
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
        reducer.close()
        assert not reducer.peers and reducer.leader_sum is None
        assert reducer.buffer is reducer.accumulator is reducer.grad_views is None

    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("spread", [False, True])
def test_four_ranks_on_one_gpu_agree_bitwise_and_match_the_host_sum(spread, capfd):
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
    mp.start_processes(_worker, args=(world, port, devices, numel, out), nprocs=world,
                       start_method="spawn")
    assert "Producer process has been terminated before all shared CUDA tensors released" not in capfd.readouterr().err
    first = out[0]
    for rank in range(1, world):
        assert torch.equal(out[rank], first), f"rank {rank} differs from rank 0"
    for step in range(3):
        want = sum(torch.randn(numel, generator=torch.Generator().manual_seed(1000 * step + r))
                   .double() for r in range(world))
        assert torch.allclose(first[step].double(), want, rtol=0, atol=1e-5)
