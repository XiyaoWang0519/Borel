"""Overlap the ordered IPC sum of candidate-router gradients with backprop.

The leader group still does a single reduction per element. The early slice
contains only complete, aligned parameters. It never includes the count.
The late slice contains every remaining parameter and the active-rank count.
Both are ready before clipping or stepping either network.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from collections.abc import Iterator

import torch
from torch import nn
import torch.distributed as dist

from train.history_shared_reduce import SharedGpuReducer, _sum_local


def _partition(actor: nn.Module, params: list[nn.Parameter]
               ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Move the router matrix interval first, preserving every offset modulo 256 bytes."""
    named = dict(actor.named_parameters())
    if (len(params) < len(named) or len({id(p) for p in params}) != len(params)
            or any(p is not q for p, q in zip(named.values(), params))):
        raise ValueError("expected actor parameters first, without duplicates")
    names = list(named)
    first = names.index("candidate_router.board_in_proj.weight")
    last = names.index("candidate_router.coda_norm.weight")
    early = params[first:last]
    if (not early or sum(p.numel() for p in params[:first]) % 64
            or sum(p.numel() for p in early) % 64):
        raise ValueError("ddp_overlap_router needs an aligned candidate-router interval")
    return early, params[:first] + params[last:]


class RouterGradientOverlap:
    """One in-flight local copy and inter-GPU sum, on the existing IPC buffers."""

    def __init__(self, reducer: SharedGpuReducer, actor: nn.Module, params: list[nn.Parameter]) -> None:
        if len(reducer.leaders) > 2:
            raise ValueError("ddp_overlap_router supports at most two GPU leaders")
        self.reducer = reducer
        self.early, self.late = _partition(actor, params)
        self.order = self.early + self.late
        if any(p.device != reducer.device or p.dtype != torch.float32 for p in self.order):
            raise ValueError("ddp_overlap_router requires local FP32 parameters")
        self.width = sum(p.numel() for p in self.early)
        parts = reducer.buffer[:-1].split([p.numel() for p in self.order])
        self.views = [v.view_as(p) for v, p in zip(parts, self.order, strict=True)]
        self.ready = torch.cuda.Event()
        self.stream = torch.cuda.Stream(device=reducer.device)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="router-sum")
        self.pending: Future[None] | None = None
        self.counts = dict(early=0, deferred=0, padding=0)

    @contextmanager
    def watch(self, *, accumulated: bool = False) -> Iterator[None]:
        """Publish only after every router leaf has accumulated its final contribution."""
        if self.pending is not None or (not accumulated and any(p.grad is not None for p in self.early)):
            raise RuntimeError("router gradients were not cleared before backward")
        caller = torch.cuda.current_stream(self.reducer.device)
        remaining = set(self.early)

        def ready(param: nn.Parameter) -> None:
            # A prior chunk can leave every .grad populated. Only callbacks
            # from this backward count. Missing or off-stream leaves defer.
            if torch.cuda.current_stream(self.reducer.device) == caller:
                remaining.discard(param)
                if not remaining and self.pending is None:
                    self._start(True, "early")

        hooks = [p.register_post_accumulate_grad_hook(ready) for p in self.early]
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def _start(self, real: bool, mode: str) -> None:
        if self.pending is not None:
            raise RuntimeError("previous router sum is still in flight")
        if real:
            torch._foreach_copy_(self.views[:len(self.early)], [
                p.grad if p.grad is not None else torch.zeros_like(p) for p in self.early])
        else:
            self.reducer.buffer[:self.width].zero_()
        self.ready.record(torch.cuda.current_stream(self.reducer.device))
        self.pending = self.worker.submit(self._transfer)
        self.counts[mode] += 1

    def _transfer(self) -> None:
        with torch.cuda.device(self.reducer.device), torch.cuda.stream(self.stream), torch.no_grad():
            self.ready.synchronize()
            # No other default-group collective until the main thread joins.
            dist.barrier()
            self._sum(slice(None, self.width))

    def _sum(self, span: slice) -> None:
        r = self.reducer
        if r.is_leader:
            out = r.accumulator[span]
            _sum_local(out, r.buffer[span], [p[span] for p in r.peers], r.fused_local_sum)
            if r.leader_group is not None:
                dist.all_reduce(out, group=r.leader_group)
            torch.cuda.current_stream(r.device).synchronize()

    @torch.no_grad()
    def average(self, real: bool) -> int:
        """On a padding rank contribute zeros to both collectives and no vote."""
        r = self.reducer
        if self.pending is None:
            self._start(real, "deferred" if real else "padding")
        elif not real:
            raise RuntimeError("real router gradients cannot be used for a padding step")
        if real:
            torch._foreach_copy_(self.views[len(self.early):], [
                p.grad if p.grad is not None else torch.zeros_like(p) for p in self.late])
            r.buffer[-1].fill_(1)
        else:
            r.buffer[self.width:].zero_()
        torch.cuda.current_stream(r.device).synchronize()
        self.pending.result()
        self.pending = None
        # All readers of the first slice are finished at the first barrier.
        # The second releases the remaining input buffers for local clipping.
        dist.barrier()
        self._sum(slice(self.width, None))
        dist.barrier()
        count = int(round(float(r.leader_sum[-1])))
        if count:
            torch.div(r.leader_sum[:-1], count, out=r.buffer[:-1])
            for p, grad in zip(self.order, self.views, strict=True):
                p.grad = grad
        return count

    def close(self) -> None:
        """Join the worker before releasing the underlying IPC storage."""
        self.worker.shutdown()
        if self.pending is not None:
            self.pending.result()
            raise RuntimeError("unconsumed router gradient sum")
        self.views.clear()
