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
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_four_ranks_on_one_gpu_agree_bitwise_and_match_the_host_sum():
    gpus = torch.cuda.device_count()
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
    first = out[0]
    for rank in range(1, world):
        assert torch.equal(out[rank], first), f"rank {rank} differs from rank 0"
    for step in range(3):
        want = sum(torch.randn(numel, generator=torch.Generator().manual_seed(1000 * step + r))
                   .double() for r in range(world))
        assert torch.allclose(first[step].double(), want, rtol=0, atol=1e-5)
