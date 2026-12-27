"""Bounded replay of the completed public rounds in a merged cache.

Keep both weight span and rows per identity identical to eager. Only the
trailing, fully masked event positions are padded. Check a new combination
of span, rows and actual event length against eager before reusing it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from train.common import precision
from train.history_graph_pool import GraphPool
from train.history_round_summary import summarize_stacked
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_snapshot_weights import SnapshotHeads

LENGTH = 128
ROWS = 32
MAX_GRAPHS = 32


def _fits(span: int, repeats: int, length: int) -> bool:
    return (1 <= span <= 16 and 1 <= repeats <= 4 and span * repeats <= ROWS
            and 64 < length <= LENGTH)


class _Summaries:
    def __init__(self, memory: Tensor, length: int = LENGTH, *,
                 graph_pool: GraphPool | None = None) -> None:
        self.pool = graph_pool or GraphPool()
        self.output = memory.new_empty(ROWS, 4, memory.shape[-1])
        self.precision = precision.current()
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.memory = memory.new_zeros(ROWS, length, memory.shape[-1])
        self.lengths = memory.new_zeros(ROWS, dtype=torch.long)
        self.seats = memory.new_zeros(ROWS, length, dtype=torch.long)
        self.rounds = torch.zeros_like(self.lengths)
        self.graphs = {}
        self.checked: dict[tuple[int, int, int], bool] = {}

    def _body(self, heads: SnapshotHeads, span: int, repeats: int) -> Tensor:
        from train.history_snapshot_weights import SUMMARIZER_PREFIX

        values = {k[len(SUMMARIZER_PREFIX):]: v for k, v in heads.by_span[span].items()
                  if k.startswith(SUMMARIZER_PREFIX)}

        def grouped(x: Tensor) -> Tensor:
            return x[:span * repeats].view(span, repeats, *x.shape[1:])

        return summarize_stacked(values, grouped(self.memory), grouped(self.lengths),
                                 grouped(self.seats), grouped(self.rounds),
                                 heads=8, tokens=4, layers=2, slope=.01).flatten(0, 1)

    def _compute(self, heads: SnapshotHeads, span: int, repeats: int) -> Tensor | tuple[Tensor, ...]:
        return self._body(heads, span, repeats)

    def _destination(self, count: int) -> Tensor | tuple[Tensor, ...]:
        return self.output[:count]

    def _capture(self, heads: SnapshotHeads, span: int, repeats: int) -> None:
        graph = torch.cuda.CUDAGraph()
        output = self._destination(span * repeats)
        with self.pool.capture_stream():
            self._compute(heads, span, repeats)
            with self.pool.record(graph):
                result = self._compute(heads, span, repeats)
                if isinstance(output, Tensor):
                    output.copy_(result)
                else:
                    for dst, src in zip(output, result, strict=True):
                        dst.copy_(src.view_as(dst))
        self.graphs[span, repeats] = graph, output

    def run(self, heads: SnapshotHeads, index_host: np.ndarray, span: int, repeats: int,
            memory: Tensor, lengths: Tensor, seats: Tensor, rounds: Tensor) -> Tensor | None:
        if not self.pool.accepts(memory.device):
            return None
        t = memory.shape[1]
        if (self.checked.get((span, repeats, t)) is False
                or ((span, repeats) not in self.graphs and len(self.graphs) >= MAX_GRAPHS)):
            return None
        index, = upload_arrays((index_host,), memory.device)
        self.memory[:, :t].index_copy_(0, index, memory)
        self.lengths.index_copy_(0, index, lengths.long())
        self.seats[:, :t].index_copy_(0, index, seats.long())
        self.rounds.index_copy_(0, index, rounds.long())
        if (span, repeats) not in self.graphs:
            self._capture(heads, span, repeats)
            heads.summary_graph_captures += 1
        # No graph consumes another's output. Copy the active rows out on the
        # single caller stream before a different layout can reuse the pool.
        graph, output = self.graphs[span, repeats]
        graph.replay()
        heads.summary_graph_replays += 1
        result = output.index_select(0, index)
        for buf in (self.memory, self.lengths, self.seats, self.rounds):
            buf[:span * repeats].zero_()
        return result


def replay_summaries(heads: SnapshotHeads, index_host: np.ndarray, span: int, repeats: int,
                     memory: Tensor, lengths: Tensor, seats: Tensor, rounds: Tensor) -> Tensor | None:
    """Use eager outside the public FP32 geometry or on a different stream."""
    heads.summary_graph_attempts += 1
    cfg = heads.config
    if (not memory.is_cuda or memory.dtype != torch.float32 or torch.is_grad_enabled()
            or not _fits(span, repeats, memory.shape[1])
            or (cfg.width, cfg.heads, cfg.round_summary_tokens, cfg.round_summary_layers,
                cfg.max_rounds, cfg.negative_slope) != (128, 8, 4, 2, 16, .01)):
        return None
    with torch.cuda.device(memory.device):
        graph = heads.summary_graph
        if (graph is None or graph.precision != precision.current()
                or graph.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graph.deterministic != torch.are_deterministic_algorithms_enabled()):
            if not heads.graph_pool.accepts(memory.device):
                return None
            graph = heads.summary_graph = _Summaries(memory, graph_pool=heads.graph_pool)
        try:
            return graph.run(heads, index_host, span, repeats, memory, lengths, seats, rounds)
        except BaseException:
            heads.summary_graph = None
            raise
