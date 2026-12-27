"""Gradient averaging for data-parallel ranks that share GPUs, on the GPUs.

The default ``gloo`` backend copies every rank's flat gradient to host memory,
sums it there and copies it back, once per minibatch step. With several ranks
per GPU (``--world-size 8 --spread-gpus`` on two cards) that host round trip
was about 37% of the learn phase (docs/topics/training-speed.md).

``SharedGpuReducer`` keeps the sum on the devices:

1. every rank packs its gradients directly into a buffer it shares with the other
   ranks on the same GPU through CUDA IPC;
2. the lowest rank on each GPU (its leader) adds the buffers of that GPU in
   rank order into an accumulator;
3. the leaders all-reduce their accumulators over NCCL (one leader per GPU, so
   NCCL's one-device-per-rank rule holds);
4. every rank divides the leader's sum back into its own buffer and uses
   disjoint views of that buffer as its gradients.

Every rank ends with the same bits: one leader computes each GPU's partial sum
in a fixed order, NCCL hands every leader the same reduced values, and the
others copy them. Against the host sum only the FP32 order of the additions
differs. Ordering between processes uses the default (gloo) group's barrier
after each side has synchronized its device.

The IPC buffers are allocated with expandable segments switched off for the
allocation, since IPC handles need ordinary cudaMalloc blocks.
"""
from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor

if find_spec("triton") is not None:
    import triton
    import triton.language as tl
else:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=["N"])
    def _sum_kernel(X0, X1, X2, X3, Y, N, FOUR: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offset < N
        # Parallelize across elements only. The last element counts active ranks.
        value = tl.load(X0 + offset, valid, 0.) + tl.load(X1 + offset, valid, 0.)
        value += tl.load(X2 + offset, valid, 0.)
        if FOUR:
            value += tl.load(X3 + offset, valid, 0.)
        tl.store(Y + offset, value, valid)


def _sum_local(out: torch.Tensor, own: torch.Tensor, peers: list[torch.Tensor],
               fused: bool) -> None:
    """Write the ordered sum to a private accumulator. All buffers are flat FP32."""
    if fused and len(peers) == 1:
        torch.add(own, peers[0], out=out)
    elif fused and len(peers) in (2, 3) and own.numel() < 2**31:
        if triton is None:
            raise RuntimeError("ddp_fused_local_sum requires Triton for three or four local ranks")
        with torch.cuda.device(own.device):
            _sum_kernel[(triton.cdiv(own.numel(), 2048),)](
                own, peers[0], peers[1], peers[-1], out, own.numel(), len(peers) == 3,
                2048, num_warps=8, num_stages=1, enable_fp_fusion=False)
    else:
        out.copy_(own)
        for peer in peers:
            out.add_(peer)


def plan_groups(devices: list[int]) -> tuple[dict[int, list[int]], list[int]]:
    """Ranks per device (ascending) and the leaders (lowest rank per device, ascending)."""
    groups: dict[int, list[int]] = {}
    for rank, device in enumerate(devices):
        groups.setdefault(int(device), []).append(rank)
    leaders = sorted(ranks[0] for ranks in groups.values())
    return groups, leaders


def _ipc_buffer(numel: int, device: torch.device) -> torch.Tensor:
    """A zeroed FP32 buffer in an ordinary (non-expandable) allocator segment."""
    settings = (getattr(torch._C, "_accelerator_setAllocatorSettings", None)
                or getattr(torch.cuda.memory, "_set_allocator_settings", None))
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

    def __init__(self, numel: int, device: torch.device, rank: int, world_size: int,
                 *, fused_local_sum: bool = False) -> None:
        if device.type != "cuda":
            raise ValueError("the shared GPU reducer needs CUDA ranks")
        self.device = torch.device("cuda", device.index if device.index is not None
                                   else torch.cuda.current_device())
        self.rank, self.world_size, self.numel = int(rank), int(world_size), int(numel)
        self.fused_local_sum = fused_local_sum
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
        # PyTorch initializes an IPC counter to one per export. The receiver
        # decrements it once. A shared sum therefore needs one handle per peer.
        handles: list[Any] = [None] * self.world_size
        if self.is_leader:
            outgoing = {r: reduce_tensor(self.accumulator) for r in self.local[1:]}
        else:
            outgoing = {self.leader: reduce_tensor(self.buffer)}
        dist.all_gather_object(handles, outgoing)
        self.peers = ([_open(handles[r][self.rank]) for r in self.local[1:]] if self.is_leader else [])
        self.leader_sum = (self.accumulator if self.is_leader
                           else _open(handles[self.leader][self.rank]))
        # new_group is collective over the default group: every rank calls it.
        self.leader_group = (dist.new_group(ranks=self.leaders, backend="nccl")
                             if len(self.leaders) > 1 else None)
        self.grad_views: list[torch.Tensor] | None = None
        self._self_test()

    def _gather_memory(self, *values: int) -> list[list[int]]:
        """Small CPU counters over the default Gloo group, in global rank order."""
        mine = torch.tensor(values, dtype=torch.int64, device="cpu")
        gathered = [torch.empty_like(mine) for _ in range(self.world_size)]
        dist.all_gather(gathered, mine)
        return [row.tolist() for row in gathered]

    def trim_allocator(self) -> dict[str, Any]:
        """Collective after the synchronized learner. Never evict live blocks.

        Use the most conservative free-space reading on each device. Reserved
        minus allocated is only an estimate of releasable bytes (split blocks,
        private graph pools). Check actual free space after the first release.
        Ranks with plenty of free memory must join all global collectives too.
        """
        device = self.device
        free, total = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device)
        allocated = torch.cuda.memory_allocated(device)
        samples = self._gather_memory(free, total, reserved - allocated)
        first = {
            gpu: max(peers, key=lambda r: samples[r][2])
            for gpu, peers in self.groups.items()
            if any(5 * samples[r][0] <= samples[r][1] for r in peers)
        }
        elected = first.get(device.index)
        release = self.rank == elected
        fallback = False
        after = None
        if first:
            if release:
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
            # Only the elected rank has observed its own completed trim.
            reads = self._gather_memory(torch.cuda.mem_get_info(device)[0] if release else -1)
            if elected is not None:
                after = reads[elected][0]
            failed = {r for r in first.values() if 5 * reads[r][0] <= samples[r][1]}
            fallback = elected in failed
            if fallback and not release:
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
                release = True
            if failed:
                dist.barrier()
        return dict(free_before=free, device_total=total, reserved_before=reserved,
                    allocated_before=allocated, reserved_after=torch.cuda.memory_reserved(device),
                    allocated_after=torch.cuda.memory_allocated(device), skipped=not release,
                    first_rank=elected, free_after_first=after, fallback=fallback)

    def reduce(self, flat: torch.Tensor) -> torch.Tensor:
        """The sum over ranks of ``flat`` (this rank's FP32 vector of ``numel``), as a new tensor."""
        if flat.dtype != torch.float32 or flat.numel() != self.numel or flat.device != self.device:
            raise ValueError("flat must be an FP32 vector of the agreed size on this rank's device")
        self.buffer.copy_(flat)
        return self._sum_buffers().clone()

    def average_gradients(self, params: list[torch.nn.Parameter], real: bool) -> int:
        """Average a fixed parameter list. Grad views expire at the next reduction."""
        if self.grad_views is None:
            parts = self.buffer[:-1].split([p.numel() for p in params])
            self.grad_views = [v.view_as(p) for v, p in zip(parts, params)]
        if real:
            torch._foreach_copy_(self.grad_views, [
                p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
            self.buffer[-1].fill_(1)
        else:
            self.buffer.zero_()
        total = self._sum_buffers()
        count = int(round(float(total[-1])))
        if count:
            # The second barrier releases our input buffer. Clipping the average
            # here cannot change the leader's sum or any other rank's gradients.
            torch.div(total[:-1], count, out=self.buffer[:-1])
            for p, grad in zip(params, self.grad_views):
                p.grad = grad
        return count

    def _sum_buffers(self) -> torch.Tensor:
        """Borrow this device's sum until the next call's first barrier."""
        torch.cuda.synchronize(self.device)
        dist.barrier()
        if self.is_leader:
            assert self.accumulator is not None
            _sum_local(self.accumulator, self.buffer, self.peers, self.fused_local_sum)
            if self.leader_group is not None:
                dist.all_reduce(self.accumulator, group=self.leader_group)
            torch.cuda.synchronize(self.device)
        dist.barrier()
        # Peers finish reading before entering the next first barrier (above).
        return self.leader_sum

    def close(self) -> None:
        """On normal shutdown, drop borrowed CUDA handles before any owner exits."""
        torch.cuda.synchronize(self.device)
        self.peers.clear()
        self.leader_sum = None
        dist.barrier()
        # All consumers have released their views. Drop the exported storage
        # now, before the CUDA IPC registry is destroyed at process shutdown.
        self.grad_views = self.buffer = self.accumulator = None
        torch.cuda.ipc_collect()

    def _self_test(self) -> None:
        probe = torch.full((self.numel,), float(self.rank + 1), dtype=torch.float32,
                           device=self.device)
        total = self.reduce(probe)
        want = float(self.world_size * (self.world_size + 1) // 2)
        if not bool((total == want).all()):
            raise RuntimeError(f"shared GPU reducer self-test failed on rank {self.rank}: "
                               f"got {total[:4].tolist()}, want {want}")
        # All ranks must finish reading the test sum before the leader clears it.
        dist.barrier()
        self.buffer.zero_()
        if self.accumulator is not None:
            self.accumulator.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier()
