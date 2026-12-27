"""Replay the merged private 15-rank reader on a single CUDA stream.

Only the weights, projection plans and scratch addresses are stable. Each call
gets new observations, slot ownership and row boundaries. No private result is
part of the history cache. Both paths use the ordinary rank attention body.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from train.common import precision
from train.history_graph_pool import GraphPool
from train.history_rank_encoder import RANKS, RANK_SLOTS, TOKENS, _stacked_body
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_snapshot_layout import MergedLayout
    from train.history_snapshot_weights import SnapshotHeads

ROWS = 128
GROUPS = 32
DENSE_SLOTS = 12


def _shapes(grouped: bool) -> tuple[tuple[int, int], ...]:
    return ((1, 16), (RANKS, 32), (TOKENS, 32)) if grouped else ((TOKENS, 32),)


def _capacity(repeat: int, block: int) -> int:
    return (repeat * ROWS + block - 1) // block + GROUPS + 1


def _tiles(slots: Sequence[int], bounds: list[tuple[int, int]], grouped: bool) -> np.ndarray:
    """No tile crosses an identity boundary. Give the dummy tail its own tiles."""
    ranges = list(zip(slots, bounds, strict=True))
    if bounds[-1][1] < ROWS:
        ranges.append((slots[0], (bounds[-1][1], ROWS)))
    packed = np.zeros((sum(_capacity(*s) for s in _shapes(grouped)), 3), np.int32)
    start = 0
    for repeat, block in _shapes(grouped):
        tiles = [(slot, row, end * repeat)
                 for slot, (begin, end) in ranges
                 for row in range(begin * repeat, end * repeat, block)]
        capacity = _capacity(repeat, block)
        if len(tiles) > capacity:
            raise ValueError("rank projection plan exceeds graph capacity")
        packed[start:start + len(tiles)] = tiles
        start += capacity
    return packed


def _fits(layout: MergedLayout, grouped: bool) -> bool:
    # Tiny dense batches can select a different cuBLAS reduction. Keep their
    # original math and avoid expanding small batches to a full graph.
    if not 96 <= len(layout.rows) <= ROWS or len(layout.group_rows) > GROUPS:
        return False
    return grouped or (layout.slots <= DENSE_SLOTS and layout.rows_per_slot >= 48
                       and layout.slots * layout.rows_per_slot >= 256)


class _RankGraph:
    def __init__(self, heads: SnapshotHeads, obs: Tensor, grouped: bool, *,
                 graph_pool: GraphPool | None = None) -> None:
        from train.history_grouped_router import _TileProjection

        self.grouped = grouped
        self.precision = precision.current()
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.device = obs.device
        self.pool = graph_pool or GraphPool()
        self.span = min(heads.capacity, DENSE_SLOTS)
        self.outputs = (obs.new_empty(ROWS, 1, 1024), obs.new_empty(ROWS, 1, RANK_SLOTS, 192))
        self.obs = obs.new_zeros(ROWS, obs.size(1))
        self.slot = torch.zeros(ROWS, dtype=torch.long, device=obs.device)
        self.pad = torch.zeros_like(self.slot)
        self.extra = torch.arange(ROWS, device=obs.device) + self.span * ROWS
        self.tiles = torch.empty((sum(_capacity(*s) for s in _shapes(grouped)), 3),
                                 dtype=torch.int32, device=obs.device)
        self.plans = {}
        start = 0
        for repeat, block in _shapes(grouped):
            end = start + _capacity(repeat, block)
            self.plans[repeat] = _TileProjection(self.tiles[start:end], block, self.tf32, padded=True)
            start = end
        self.graph = None

    def _body(self, heads: SnapshotHeads) -> tuple[Tensor, Tensor]:
        from train.history_grouped_router import _norm

        tensors, cfg = heads.tensors, heads.config

        def lin(x: Tensor, name: str) -> Tensor:
            w, b = tensors[f"rk.{name}_w"], tensors[f"rk.{name}_b"]
            repeat = x.shape[1]
            if repeat in self.plans:
                return self.plans[repeat](x, w.transpose(1, 2), b[:, 0])
            # Keep the boundary projections as batched GEMMs for dense layouts.
            # Spare decisions have distinct pad indices beyond the real slots.
            length = self.span * ROWS
            padded = x.new_zeros((length + ROWS, *x.shape[1:]))
            padded.index_copy_(0, self.pad, x)
            X = padded[:length].reshape(self.span, ROWS * repeat, -1)
            y = precision.baddbmm(b[:self.span], X, w[:self.span])
            return y.view(length, repeat, -1).index_select(0, self.pad.clamp_max(length - 1))

        def norm(x: Tensor, name: str) -> Tensor:
            w, b = tensors[f"rk.{name}_w"], tensors[f"rk.{name}_b"]
            if self.grouped:
                return _norm(x.contiguous(), w, b, self.slot, heads.eps)
            normed = F.layer_norm(x, (x.shape[-1],), eps=heads.eps)
            return torch.addcmul(b.index_select(0, self.slot), normed, w.index_select(0, self.slot))

        return _stacked_body(tensors, self.obs, ROWS, 1, self.slot, lin, norm,
                             cfg.private_rank_layers, cfg.private_rank_heads, cfg.negative_slope)

    def _capture(self, heads: SnapshotHeads) -> None:
        graph = torch.cuda.CUDAGraph()
        with self.pool.capture_stream():
            self._body(heads)
            with self.pool.record(graph):
                for dst, src in zip(self.outputs, self._body(heads), strict=True):
                    dst.copy_(src)
        self.graph = graph
        heads.rank_graph_captures += 1

    def run(self, heads, layout, slots, obs, pad):
        if not self.pool.accepts(obs.device):
            return None
        n, m = len(obs), layout.rows_per_slot
        plan, = upload_arrays((_tiles(slots, layout.group_rows, self.grouped),), obs.device)
        self.tiles.copy_(plan)
        self.obs[:n].copy_(obs)
        self.slot[:n].copy_(pad // m)
        if n < ROWS:
            self.slot[n:].fill_(slots[0])
        if not self.grouped:
            self.pad[:n].copy_(self.slot[:n] * ROWS + pad % m)
            if n < ROWS:
                self.pad[n:].copy_(self.extra[:ROWS - n])
        if self.graph is None:
            self._capture(heads)
        self.graph.replay()
        heads.rank_graph_replays += 1
        result = tuple(x[:n].clone() for x in self.outputs)
        for x in (self.obs, self.slot, self.pad, self.tiles, *self.outputs):
            x.zero_()
        return result


def replay_ranks(heads: SnapshotHeads, layout: MergedLayout, slots: Sequence[int],
                 obs: Tensor, pad: Tensor, grouped: bool) -> tuple[Tensor, Tensor] | None:
    """Fall back to the original implementation outside the tested Borel 2 geometry."""
    heads.rank_graph_attempts += 1
    cfg = heads.config
    if (torch.is_grad_enabled() or not obs.is_cuda or obs.dtype != torch.float32
            or not _fits(layout, grouped)
            or (cfg.private_rank_layers, cfg.private_rank_width,
                cfg.private_rank_heads, cfg.private_hidden) != (4, 192, 8, 1024)):
        return None
    with torch.cuda.device(obs.device):
        graph = heads.rank_graphs.get(grouped)
        if (graph is None or graph.precision != precision.current()
                or graph.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graph.deterministic != torch.are_deterministic_algorithms_enabled()):
            if not heads.graph_pool.accepts(obs.device):
                return None
            graph = _RankGraph(heads, obs, grouped, graph_pool=heads.graph_pool)
            heads.rank_graphs[grouped] = graph
        try:
            return graph.run(heads, layout, slots, obs, pad)
        except BaseException:
            del heads.rank_graphs[grouped]
            raise
