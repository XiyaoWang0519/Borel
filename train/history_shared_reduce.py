"""Gradient averaging for data-parallel ranks that share GPUs, on the GPUs.

The default ``gloo`` backend copies every rank's flat gradient to host memory,
sums it there and copies it back, once per minibatch step. With several ranks
per GPU (``--world-size 8 --spread-gpus`` on two cards) that host round trip
was about 37% of the learn phase (docs/topics/speed.md).

``SharedGpuReducer`` keeps the sum on the devices:

1. every rank copies its flat gradient into a buffer it shares with the other
   ranks on the same GPU through CUDA IPC;
2. the lowest rank on each GPU (its leader) adds the buffers of that GPU in
   rank order into an accumulator;
3. the leaders all-reduce their accumulators over NCCL (one leader per GPU, so
   NCCL's one-device-per-rank rule holds);
4. every rank copies the leader's accumulator of its own GPU.

Every rank ends with the same bits: one leader computes each GPU's partial sum
in a fixed order, NCCL hands every leader the same reduced values, and the
others copy them. Against the host sum only the FP32 order of the additions
differs. Ordering between processes uses the default (gloo) group's barrier
after each side has synchronized its device.

The IPC buffers are allocated with expandable segments switched off for the
allocation, since IPC handles need ordinary cudaMalloc blocks.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor


def plan_groups(devices: list[int]) -> tuple[dict[int, list[int]], list[int]]:
    """Ranks per device (ascending) and the leaders (lowest rank per device, ascending)."""
    groups: dict[int, list[int]] = {}
    for rank, device in enumerate(devices):
        groups.setdefault(int(device), []).append(rank)
    leaders = sorted(ranks[0] for ranks in groups.values())
    return groups, leaders


def _ipc_buffer(numel: int, device: torch.device) -> torch.Tensor:
    """A zeroed FP32 buffer in an ordinary (non-expandable) allocator segment."""
    settings = getattr(torch.cuda.memory, "_set_allocator_settings", None)
    if settings is not None:
        settings("expandable_segments:False")
    try:
        return torch.zeros(numel, dtype=torch.float32, device=device)
    finally:
        if settings is not None:
            settings("expandable_segments:True" if _expandable_requested() else
                     "expandable_segments:False")


def _expandable_requested() -> bool:
    import os
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") + "," + os.environ.get(
        "PYTORCH_ALLOC_CONF", "")
    return "expandable_segments:true" in conf.replace(" ", "").lower()


def _open(handle: Any) -> torch.Tensor:
    rebuild, args = handle
    return rebuild(*args)


class SharedGpuReducer:
    """Sum one flat FP32 vector per rank across all ranks without a host copy.

    Every rank of the default process group must construct it (it creates an
    NCCL subgroup of the leaders, a collective call) with the same ``numel``.
    """

    def __init__(self, numel: int, device: torch.device, rank: int, world_size: int) -> None:
        if device.type != "cuda":
            raise ValueError("the shared GPU reducer needs CUDA ranks")
        self.device = torch.device("cuda", device.index if device.index is not None
                                   else torch.cuda.current_device())
        self.rank, self.world_size, self.numel = int(rank), int(world_size), int(numel)
        devices: list[Any] = [None] * self.world_size
        dist.all_gather_object(devices, (self.device.index, self.numel))
        if len({n for _, n in devices}) != 1:
            raise ValueError(f"ranks disagree on the gradient size: {devices}")
        self.groups, self.leaders = plan_groups([d for d, _ in devices])
        self.local = self.groups[self.device.index]
        self.leader = self.local[0]
        self.is_leader = self.rank == self.leader
        self.buffer = _ipc_buffer(self.numel, self.device)
        self.accumulator = _ipc_buffer(self.numel, self.device) if self.is_leader else None
        handles: list[Any] = [None] * self.world_size
        dist.all_gather_object(handles, (
            reduce_tensor(self.buffer),
            reduce_tensor(self.accumulator) if self.accumulator is not None else None))
        # Leaders read their device's buffers; the others read their leader's sum.
        self.peers = ([_open(handles[r][0]) for r in self.local[1:]] if self.is_leader else [])
        self.leader_sum = (self.accumulator if self.is_leader
                           else _open(handles[self.leader][1]))
        # new_group is collective over the default group: every rank calls it.
        self.leader_group = (dist.new_group(ranks=self.leaders, backend="nccl")
                             if len(self.leaders) > 1 else None)
        self._self_test()

    def reduce(self, flat: torch.Tensor) -> torch.Tensor:
        """The sum over ranks of ``flat`` (this rank's FP32 vector of ``numel``), as a new tensor."""
        if flat.dtype != torch.float32 or flat.numel() != self.numel or flat.device != self.device:
            raise ValueError("flat must be an FP32 vector of the agreed size on this rank's device")
        self.buffer.copy_(flat)
        torch.cuda.synchronize(self.device)
        dist.barrier()
        if self.is_leader:
            assert self.accumulator is not None
            self.accumulator.copy_(self.buffer)
            for peer in self.peers:
                self.accumulator.add_(peer)
            if self.leader_group is not None:
                dist.all_reduce(self.accumulator, group=self.leader_group)
            torch.cuda.synchronize(self.device)
        dist.barrier()
        result = self.leader_sum.clone()
        # The leader overwrites its sum only after the next step's first barrier,
        # which this rank reaches only once its copy has finished.
        torch.cuda.synchronize(self.device)
        return result

    def _self_test(self) -> None:
        probe = torch.full((self.numel,), float(self.rank + 1), dtype=torch.float32,
                           device=self.device)
        total = self.reduce(probe)
        want = float(self.world_size * (self.world_size + 1) // 2)
        if not bool((total == want).all()):
            raise RuntimeError(f"shared GPU reducer self-test failed on rank {self.rank}: "
                               f"got {total[:4].tolist()}, want {want}")
        self.buffer.zero_()
        if self.accumulator is not None:
            self.accumulator.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier()
