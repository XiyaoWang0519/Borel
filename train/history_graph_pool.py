"""One serialized CUDA graph scratch pool for a collector and its optimizer."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock, get_ident
from typing import Iterator
from weakref import WeakSet

import torch


class GraphPool:
    """Bind lazily so CPU/eager trainers never initialize CUDA.

    All replays and copies out run on the first caller stream. Use the same
    side stream for every capture too: allocator free lists are stream-local.
    The collector and learner are single-owner objects, never shared by ranks.
    """

    _bind_lock = Lock()

    def __init__(self) -> None:
        self.stream = None
        self._live: WeakSet[torch.cuda.CUDAGraph] = WeakSet()

    def accepts(self, device: torch.device) -> bool:
        current = torch.cuda.current_stream(device)
        if self.stream is None:
            with self._bind_lock:
                if self.stream is None:
                    self.caller = current
                    self.owner = get_ident()
                    self.stream = torch.cuda.Stream(device=device)
        return self.owner == get_ident() and current == self.caller

    @contextmanager
    def capture_stream(self) -> Iterator[None]:
        self.stream.wait_stream(self.caller)
        try:
            with torch.cuda.stream(self.stream):
                yield
        finally:
            self.caller.wait_stream(self.stream)

    @contextmanager
    def record(self, graph: torch.cuda.CUDAGraph) -> Iterator[None]:
        # After the last graph dies the allocator can retire its pool before
        # freeing its segments. Reusing that id fails on e.g. PyTorch 2.11.
        if not self._live:
            self.handle = torch.cuda.graph_pool_handle()
        graph.capture_begin(pool=self.handle)
        try:
            yield
        finally:
            graph.capture_end()
        self._live.add(graph)
