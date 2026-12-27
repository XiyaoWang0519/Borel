"""Read completed public rounds and store their projections outside the graph.

Pool growth can move every page. A graph only holds addresses in its own
scratch space and in the SnapshotHeads tables. The gather and scatter
always use the pool that exists for this particular wave of finished rounds.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from train.common import precision
from train.history_graph_pool import GraphPool
from train.history_summary_graph import ROWS, _Summaries
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_paged_cache import KVPagePool, PagedEntry, PagedHistoryCache
    from train.history_snapshot_weights import SnapshotHeads

MAX_GRAPHS = 48  # per padded event length
Shape = tuple[int, int, int]

if find_spec("triton") is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather(META, ROWS_IN_POOL, MEMORY, SEAT, X, LENGTHS, SEATS, ROUNDS, WIDTH: tl.constexpr):
        i = tl.program_id(0)
        t = tl.program_id(1) * 8 + tl.arange(0, 8)
        h = tl.arange(0, 128)
        length = tl.load(META + i * 6)
        page = tl.load(META + i * 6 + 2 + t // 64)
        row = page * 64 + t % 64
        keep = (t < length) & (page > 0) & (row < ROWS_IN_POOL)
        x = tl.load(MEMORY + row[:, None] * 128 + h[None, :], keep[:, None], 0.)
        seat = tl.load(SEAT + row, keep, 0)
        tl.store(X + (i * WIDTH + t[:, None]) * 128 + h[None, :], x)
        tl.store(SEATS + i * WIDTH + t, seat)
        if tl.program_id(1) == 0:
            tl.store(LENGTHS + i, tl.maximum(0, length - 1))
            tl.store(ROUNDS + i, tl.load(META + i * 6 + 1))

    @triton.jit
    def _store(META, ROWS_IN_POOL, X, DEC, GRID, MEMORY, DEC_KV, GRID_KV, SEAT, ROUND):
        i = tl.program_id(0)
        j = i // 4
        pos = i % 4
        length = tl.load(META + j * 6)
        rnd = tl.load(META + j * 6 + 1)
        page = tl.load(META + j * 6 + 5)
        row = page * 64 + rnd % 16 * 4 + pos
        if (length > 0) & (page > 0) & (row < ROWS_IN_POOL):
            h = tl.arange(0, 128)
            tl.store(MEMORY + row * 128 + h, tl.load(X + i * 128 + h))
            for u in tl.static_range(6):
                tl.store(DEC_KV + row * 768 + u * 128 + h, tl.load(DEC + i * 768 + u * 128 + h))
            g = tl.arange(0, 256)
            tl.store(GRID_KV + row * 256 + g, tl.load(GRID + i * 256 + g))
            tl.store(SEAT + row, pos + 1)
            tl.store(ROUND + row, rnd + 1)


def require_page_stack(device: torch.device) -> None:
    """Check launch support before per-shape bitwise validation."""
    from train.history_candidate_gate import require_gate_stack

    require_gate_stack(device, "rollout_summary_pages")


def _padded_length(span: int, repeats: int, length: int) -> int | None:
    if not (1 <= span <= 24 and 1 <= repeats and span * repeats <= ROWS and 64 < length <= 192):
        return None
    width = 128 if length <= 128 else 192
    if span == 1:
        # At one weight slot cuBLAS changes its FP32 reduction above 1440 rows.
        if repeats > 12 or repeats * length <= 1440 < repeats * width:
            return None
    elif repeats > 4 and not (span == 2 and repeats in (6, 8)):
        return None
    return width


def _describe(entries: list[PagedEntry], index: np.ndarray, count: int) -> np.ndarray:
    # Exactly three pages cover the largest eligible round. Empty slots and
    # trailing pages use page zero, which is never read or written.
    meta = np.zeros((count, 6), np.int32)
    for i, e in zip(index, entries, strict=True):
        meta[i] = (e.length, e.round, e.pages[0], e.pages[1] if e.length > 64 else 0,
                   e.pages[2] if e.length > 128 else 0, e.sum_pages[0])
    return meta


class _PageGraphs(_Summaries):
    def __init__(self, memory: Tensor, width: int, *, graph_pool: GraphPool | None = None) -> None:
        super().__init__(memory, width, graph_pool=graph_pool)
        self.decoder = memory.new_empty(ROWS * 4, 3, 2, 128)
        self.grid = memory.new_empty(ROWS * 4, 256)
        self.pending: dict[Shape, tuple[torch.cuda.Event, Tensor]] = {}

    def _destination(self, count: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.output[:count], self.decoder[:count * 4], self.grid[:count * 4]

    def _compute(self, heads: SnapshotHeads, span: int, repeats: int) -> tuple[Tensor, Tensor, Tensor]:
        from train.history_snapshot_batch import _linear, _norm

        x = super()._body(heads, span, repeats).reshape(span, repeats * 4, 128)
        layers = []
        for d in range(3):
            k, v = _linear(x, heads, f"d{d}_kv", span).chunk(2, dim=-1)
            y = _norm(k.reshape(span, -1, 16), heads, f"d{d}_kn", span, heads.eps)
            layers.append(torch.stack((y.reshape(-1, 128), v.reshape(-1, 128)), dim=1))
        return (x.contiguous(), torch.stack(layers, dim=1).contiguous(),
                _linear(x, heads, "bg.history_kv", span).contiguous())

    def ready(self, heads: SnapshotHeads, shape: Shape) -> bool:
        if shape in self.pending:
            event, verdict = self.pending[shape]
            if not event.query():
                return False  # the next wave need not wait for a host round trip
            self.checked[shape] = bool(verdict)
            del self.pending[shape]
            heads.summary_page_rejected += int(not self.checked[shape])
        return self.checked.get(shape) is not False


@dataclass
class PageRun:
    """Only valid until the next replay on the owning stream."""

    graphs: _PageGraphs
    shape: Shape
    index: np.ndarray
    meta: Tensor
    output: tuple[Tensor, Tensor, Tensor]
    verified: bool

    def write(self, pool: KVPagePool, heads: SnapshotHeads) -> None:
        """Commit an already checked shape directly into its current pages."""
        assert self.verified
        with torch.cuda.device(pool.device):
            _store[(len(self.meta) * 4,)](self.meta, len(pool.memory), *self.output, pool.memory,
                                         pool.decoder_kv, pool.grid_kv, pool.pos_seat, pool.pos_round)
        heads.summary_page_writes += 1

    def check(self, pool: KVPagePool, heads: SnapshotHeads, entries: list[PagedEntry]) -> None:
        """Compare the entire active projection to the unpadded writes. Keep those writes."""
        assert not self.verified
        src = (self.index[:, None] * 4 + np.arange(4)).reshape(-1)
        dst = [e.sum_pages[0] * 64 + (e.round % 16) * 4 + k for e in entries for k in range(4)]
        i, j = upload_arrays((src, np.asarray(dst, np.int64)), pool.device, pinned=True)
        matches = []
        for result, page in zip(self.output, (pool.memory, pool.decoder_kv, pool.grid_kv), strict=True):
            actual = result.view(-1, page[0].numel()).index_select(0, i)
            ref = page.index_select(0, j).flatten(1)
            matches.append((ref.view(torch.int32) == actual.view(torch.int32)).all())
        verdict = torch.empty((), dtype=torch.bool, pin_memory=True)
        verdict.copy_(torch.stack(matches).all(), non_blocking=True)
        self.graphs.pending[self.shape] = (self.graphs.pool.caller.record_event(), verdict)
        heads.summary_page_checks += 1


def prepare_pages(cache: PagedHistoryCache, heads: SnapshotHeads, entries: list[PagedEntry],
                  slots: list[int]) -> PageRun | None:
    """Replay the public computation or let the existing path handle the entire wave."""
    from train.history_snapshot_layout import _slot_layout

    heads.summary_page_attempts += 1
    pool, cfg = cache.pool, heads.config
    if (pool.device.type != "cuda" or pool.dtype != torch.float32 or torch.is_grad_enabled()
            or not heads.encoder or torch.is_autocast_enabled("cuda")
            or (pool.page_tokens, pool.width, pool.heads, pool.decoder_layers, pool.grid_width)
            != (64, 128, 8, 3, 128)
            or (cfg.max_rounds, cfg.round_summary_tokens, cfg.round_summary_layers, cfg.negative_slope)
            != (16, 4, 2, .01)):
        return None
    index, span, repeats = _slot_layout(slots)
    length = max(e.length for e in entries)
    shape = span, repeats, length
    width = _padded_length(*shape)
    if width is None or any(e.length < 1 or not 0 <= e.round < 255 for e in entries):
        return None
    with torch.cuda.device(pool.device):
        if torch.cuda.is_current_stream_capturing() or not heads.graph_pool.accepts(pool.device):
            return None
        graphs = heads.summary_page_graphs.get(width)
        if (graphs is None or graphs.precision != precision.current()
                or graphs.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graphs.deterministic != torch.are_deterministic_algorithms_enabled()):
            require_page_stack(pool.device)
            graphs = heads.summary_page_graphs[width] = _PageGraphs(
                pool.memory, width, graph_pool=heads.graph_pool)
        key = span, repeats
        if (not graphs.ready(heads, shape)
                or (key not in graphs.graphs and len(graphs.graphs) >= MAX_GRAPHS)):
            return None
        cache._reserve_summary_pages(entries)
        if len(pool.memory) * 768 >= 2**31:  # Triton uses 32-bit element offsets here
            return None
        count = span * repeats
        meta, = upload_arrays((_describe(entries, index, count),), pool.device, pinned=True)
        _gather[(count, width // 8)](meta, len(pool.memory), pool.memory, pool.pos_seat,
                                   graphs.memory, graphs.lengths, graphs.seats, graphs.rounds, width)
        if key not in graphs.graphs:
            try:
                graphs._capture(heads, span, repeats)
            except BaseException:
                heads.summary_page_graphs.pop(width, None)
                raise
            heads.summary_page_captures += 1
        graph, output = graphs.graphs[key]
        graph.replay()
        return PageRun(graphs, shape, index, meta, output, graphs.checked.get(shape, False))
