"""One fused FP32 Adam update per physical device during synchronized PPO.

Every rank still performs its own backward, reduction, clipping and finite
check. The first optimizer step is local. Before the second step, compare
the live parameters and Adam state across local ranks. Temporarily bind
their tensors to the same device storage for the rest of this learn call.
Only the local leader writes it. Restore ordinary per-rank storage before
collection, snapshot construction, checkpointing or exit.
"""
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor

from train.history_shared_reduce import _ipc_buffer, _open

if TYPE_CHECKING:
    from collections.abc import Iterator
    from train.history_adam_graph import AdamStepGraph
    from train.history_shared_reduce import SharedGpuReducer


def _sizes(items: list[torch.Tensor]) -> list[int]:
    # Keep each matrix aligned, including matrices after a scalar counter.
    return [(p.numel() + 63) // 64 * 64 for p in items]


def _views(flat: torch.Tensor, items: list[torch.Tensor]) -> list[torch.Tensor]:
    return [v[:p.numel()].view_as(p) for v, p in zip(flat.split(_sizes(items)), items, strict=True)]


@torch.no_grad()
def _matches(flat: torch.Tensor, items: list[torch.Tensor], limit: int = 4 << 20) -> bool:
    """Compare the bits, including signed zeros. Use at most one chunk of extra memory."""
    sizes = _sizes(items)
    if not sizes or not min(sizes) or sum(sizes) != flat.numel():
        return False
    scratch = flat.new_zeros(min(max(limit, max(sizes)), flat.numel()))
    offset = i = 0
    while i < len(items):
        j, n = i, 0
        while j < len(items) and n + sizes[j] <= scratch.numel():
            n += sizes[j]
            j += 1
        target = scratch[:n].zero_()
        torch._foreach_copy_(_views(target, items[i:j]), items[i:j])
        if not torch.equal(target.view(torch.int32), flat[offset:offset+n].view(torch.int32)):
            return False
        offset += n
        i = j
    return offset == flat.numel()


class SharedAdam:
    """Device-local IPC replica. All synchronization points are collective."""

    def __init__(self, reducer: SharedGpuReducer) -> None:
        self.reducer = reducer
        self.flat: torch.Tensor | None = None
        self.views: list[torch.Tensor] = []
        self.items: list[torch.Tensor] = []
        self.original: list[torch.Tensor] = []
        self.received = self.shared = 0

    def _allocate(self, items: list[torch.Tensor]) -> None:
        size = sum(_sizes(items))
        r = self.reducer
        handles = [None] * r.world_size
        outgoing = {}
        if r.is_leader:
            self.flat = _ipc_buffer(size, r.device)
            torch.cuda.synchronize(r.device)
            # One export (and therefore one IPC counter) per importing peer.
            outgoing = {peer: reduce_tensor(self.flat) for peer in r.local[1:]}
        dist.all_gather_object(handles, outgoing)
        if not r.is_leader:
            self.flat = _open(handles[r.leader][r.rank])
        if self.flat is None or self.flat.numel() != size:
            raise RuntimeError("inconsistent shared Adam storage")
        self.views = _views(self.flat, items)

    def _state(self, graph: AdamStepGraph) -> list[torch.Tensor]:
        items = []
        for opt in graph.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    state = opt.state.get(p)
                    if p.grad is None or not state or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                        raise RuntimeError("shared Adam needs all averaged gradients and initialized state")
                    for x in (p, state["exp_avg"], state["exp_avg_sq"], state["step"]):
                        if (not x.is_contiguous() or x.dtype != torch.float32
                                or x.device != self.reducer.device):
                            raise RuntimeError("shared Adam requires dense FP32 state on this device")
                        items.append(x)
        return items

    @torch.no_grad()
    def _attach(self, graph: AdamStepGraph) -> None:
        if graph.graph is not None or not graph.fixed_grads:
            raise RuntimeError("shared Adam must bind before capture on stable IPC gradients")
        r = self.reducer
        items = self._state(graph)
        if self.flat is None:
            self._allocate(items)
        assert self.flat is not None
        if len(items) != len(self.views) or any(v.shape != x.shape for v, x in zip(self.views, items)):
            raise RuntimeError("shared Adam state layout changed")
        if r.is_leader:
            torch._foreach_copy_(self.views, items)
        torch.cuda.synchronize(r.device)
        dist.barrier()
        mismatch = not r.is_leader and not _matches(self.flat, items)
        bad = torch.tensor(int(mismatch), dtype=torch.int32)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise RuntimeError("parameters or Adam state differ before device sharing")
        self.items = items
        self.original = [p.detach() for p in items]
        for x, v in zip(self.items, self.views, strict=True):
            x.set_(v)

    def step(self, graph: AdamStepGraph) -> None:
        if not graph.warm:
            # Ordinary Adam creates moments for *every* averaged gradient.
            graph.step()
            return
        if not graph._unchanged():
            raise RuntimeError("shared Adam does not support optimizer hooks or changed settings")
        if not self.original:
            self._attach(graph)
        if self.reducer.is_leader:
            graph.step()
            torch.cuda.synchronize(self.reducer.device)
        else:
            self.received += 1
        # The next forward may not read a partially updated parameter.
        dist.barrier()
        self.shared += 1

    @torch.no_grad()
    def _restore(self, complete: bool) -> None:
        if not self.original:
            return
        try:
            if complete:
                torch._foreach_copy_(self.original, self.views)
        finally:
            # Rebind even on a local exception. Do not block on a failed peer
            # or copy a potentially incomplete step into checkpoint storage.
            for x, original in zip(self.items, self.original, strict=True):
                x.set_(original)
            self.original.clear()
            self.items.clear()
        if complete:
            torch.cuda.synchronize(self.reducer.device)
            dist.barrier()

    @contextlib.contextmanager
    def interval(self) -> Iterator[None]:
        self.received = self.shared = 0
        complete = False
        try:
            yield
            complete = True
        finally:
            self._restore(complete)

    def close(self) -> None:
        """Drop peer views before the exporting rank destroys the backing storage."""
        if self.original:
            raise RuntimeError("cannot close shared Adam inside a learning interval")
        torch.cuda.synchronize(self.reducer.device)
        self.views.clear()
        if not self.reducer.is_leader:
            self.flat = None
        dist.barrier()
        self.flat = None
        torch.cuda.ipc_collect()
