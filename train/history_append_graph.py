"""Bounded CUDA graph for compact append to the shared public page pool.

The ordinary path allocates pages, checks prefixes and computes write rows.
An invocation brings its own events, owner slots, page table, causal lengths
and public position metadata. This graph never sees private observations.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
import weakref

import numpy as np
import torch

from train.common import precision
from train.history_paged_attention import PagedAttentionLayout, paged_attention
from train.history_transfers import upload_arrays
from train.public_history import TOKEN_DIM

if TYPE_CHECKING:
    from train.history_paged_cache import KVPagePool, PagedHistoryCache
    from train.history_snapshot_weights import SnapshotHeads

EVENTS = 640
STREAMS = 160
QUERY = 64
SPAN = 256
GROUPS = 32
BLOCK = 32
TILES = EVENTS // BLOCK + GROUPS + 1


def _plan(slots: Sequence[int], counts: Sequence[int]) -> np.ndarray | None:
    """Match the ordinary compact path's runs of consecutive identities."""
    groups = []
    start = 0
    for owner, count in zip(slots, counts, strict=True):
        if groups and groups[-1][0] == owner:
            groups[-1] = (owner, groups[-1][1], start + count)
        else:
            groups.append((owner, start, start + count))
        start += count
    if len(groups) > GROUPS or start > EVENTS:
        return None
    if start < EVENTS:
        groups.append((slots[0], start, EVENTS))
    tiles = [(owner, i, end) for owner, begin, end in groups for i in range(begin, end, BLOCK)]
    result = np.zeros((TILES, 3), np.int32)
    result[:len(tiles)] = tiles
    return result


def _pack(slots, tokens, rounds, phases, table, starts, ends, batch, local,
          rows, position, metadata, page_size):
    count, streams = len(rows), len(starts)
    # Padding is a separate projection tile. Both page and query destinations
    # are set to -1 so repeated replays cannot modify another stream or page 0.
    fields = np.zeros((8, EVENTS), np.int64)
    fields[0] = slots[0]
    fields[0, :count] = np.asarray(slots, np.int64)[batch]
    fields[1, :count] = position
    fields[2:4, count:] = -1
    fields[2, :count] = batch * QUERY + local
    fields[3, :count] = rows
    fields[4, :count] = rounds[batch, local]
    fields[5, :count] = phases[batch, local]
    fields[6, :count], fields[7, :count] = metadata
    items = np.zeros((EVENTS, TOKEN_DIM), np.uint8)
    items[:count] = tokens[batch, local]
    bounds = np.zeros((2 + SPAN // page_size, STREAMS), np.int64)
    bounds[0, :streams], bounds[1, :streams] = starts, ends
    pages = bounds[2:].reshape(STREAMS, -1)
    pages[:streams, :table.shape[1]] = table
    return fields, items, bounds


class _AppendGraph:
    def __init__(self, pool: KVPagePool) -> None:
        from train.history_grouped_router import _TileProjection

        # A pool grows by replacing every storage, even for unchanged weights.
        self.memory = weakref.ref(pool.memory)
        self.caller = torch.cuda.current_stream(pool.device)
        self.precision = precision.current()
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.fields = torch.empty((8, EVENTS), device=pool.device, dtype=torch.long)
        self.tokens = torch.empty((EVENTS, TOKEN_DIM), device=pool.device, dtype=torch.uint8)
        self.bounds = torch.empty((2 + SPAN // pool.page_tokens, STREAMS),
                                  device=pool.device, dtype=torch.long)
        self.positions = pool.memory.new_zeros(SPAN, pool.width)
        self.tiles = torch.empty((TILES, 3), dtype=torch.int32, device=pool.device)
        self.project = _TileProjection(self.tiles, BLOCK, self.tf32, padded=True)
        self.graph = None

    def _body(self, heads: SnapshotHeads, pool: KVPagePool, layout: PagedAttentionLayout) -> None:
        from train.history_append_store import store_rows
        from train.history_grouped_router import _norm

        cfg, tensors = heads.config, heads.tensors
        owners, pos, qrows, dest, rounds, phases, seat, number = self.fields.unbind(0)
        H, W, P = cfg.heads, cfg.width, pool.page_tokens
        depth = W // H

        def linear(x, key, slope=-1.):
            return self.project(x, tensors[key + "_w"].transpose(1, 2),
                                tensors[key + "_b"][:, 0], slope)

        def norm(x, key):
            return _norm(x, tensors[key + "_w"], tensors[key + "_b"], owners, heads.eps)

        state = (linear(self.tokens.float(), "e_pub")
                 + tensors["e_round"][owners, rounds.clamp(0, cfg.max_rounds - 1)]
                 + tensors["e_phase"][owners, phases.clamp(0, 3)])
        state = torch.where((pos == 0)[:, None], tensors["e_bos"][owners], state)
        state = state + self.positions.index_select(0, pos)
        queries = state.new_zeros(STREAMS * QUERY, H, depth)
        q = queries.view(STREAMS, QUERY, H, depth).transpose(1, 2)
        stream, offset = qrows.clamp_min(0) // QUERY, qrows % QUERY
        for i, kv in enumerate(pool.kv):
            hidden = norm(state, f"e{i}_n1")
            qkv = linear(hidden, f"e{i}_in").view(EVENTS, 3, H, depth)
            store_rows(dest, qkv[:, 1:], kv, P)
            store_rows(qrows, qkv[:, 0], queries, 0)
            attended = paged_attention(q, kv, layout)
            out = attended.transpose(1, 2)[stream, offset].reshape(EVENTS, W)
            state = state + linear(out, f"e{i}_o")
            hidden = norm(state, f"e{i}_n2")
            hidden = linear(hidden, f"e{i}_l1", cfg.negative_slope)
            state = state + linear(hidden, f"e{i}_l2")
        state = norm(state, "e_out")
        store_rows(dest, state, pool.memory, P)
        for i in range(pool.decoder_layers):
            kv = linear(state, f"d{i}_kv")
            k, v = kv.view(EVENTS, 2, H, depth).unbind(1)
            k = norm(k, f"d{i}_kn")
            store_rows(dest, torch.stack((k, v), dim=1), pool.decoder_kv[:, i], P)
        store_rows(dest, linear(state, "bg.history_kv"), pool.grid_kv, P)
        store_rows(dest, seat.to(torch.uint8), pool.pos_seat, P)
        store_rows(dest, number.to(torch.uint8), pool.pos_round, P)

    def _capture(self, heads, pool, layout):
        stream = torch.cuda.Stream(device=pool.device)
        stream.wait_stream(self.caller)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            # The first pass precompiles on the same append. Each encoder layer
            # overwrites its own new K/V rows before any attention reads them.
            self._body(heads, pool, layout)
            graph.capture_begin()
            try:
                self._body(heads, pool, layout)
            finally:
                graph.capture_end()
        self.caller.wait_stream(stream)
        self.graph = graph
        heads.append_graph_captures += 1

    def run(self, heads, pool, positions, packed, tiles):
        if torch.cuda.current_stream(pool.device) != self.caller:
            return False
        uploaded = upload_arrays((*packed, tiles), pool.device)
        for dst, src in zip((self.fields, self.tokens, self.bounds, self.tiles), uploaded, strict=True):
            dst.copy_(src)
        self.positions[:len(positions)].copy_(positions)
        bounds = packed[-1]
        layout = PagedAttentionLayout.from_host(
            bounds[2:].reshape(STREAMS, -1), bounds[0], bounds[1],
            self.bounds[2:].view(STREAMS, -1), self.bounds[0], self.bounds[1],
            page_tokens=pool.page_tokens, span=SPAN, query_width=QUERY, pool_rows=len(pool.memory))
        if self.graph is None:
            self._capture(heads, pool, layout)
        self.graph.replay()
        heads.append_graph_replays += 1
        return True


def replay_append(heads: SnapshotHeads, cache: PagedHistoryCache, slots: list[int],
                  counts: list[int], capacity: int, span: int, tokens: np.ndarray,
                  rounds: np.ndarray, phases: np.ndarray, table: np.ndarray, starts: np.ndarray,
                  ends: np.ndarray, batch: np.ndarray, local: np.ndarray, rows: np.ndarray,
                  position: np.ndarray, metadata: tuple[np.ndarray, ...]) -> bool:
    """Reuse the same append geometry with a checked, freshly uploaded page map."""
    heads.append_graph_attempts += 1
    pool = cache.pool
    if (pool.device.type != "cuda" or pool.dtype != torch.float32
            or torch.is_grad_enabled()
            or cache.attention_backend != "triton" or pool.grid_kv is None
            or len(metadata) != 2 or pool.page_tokens != 64 or span > SPAN or capacity > SPAN
            or len(slots) > STREAMS or max(counts) > QUERY or len(rows) > EVENTS):
        return False
    tiles = _plan(slots, counts)
    if tiles is None:
        return False
    packed = _pack(slots, tokens, rounds, phases, table, starts, ends, batch, local,
                   rows, position, metadata, pool.page_tokens)
    with torch.cuda.device(pool.device):
        graph = heads.append_graph
        if (graph is None or graph.precision != precision.current()
                or graph.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graph.memory() is not pool.memory
                or graph.deterministic != torch.are_deterministic_algorithms_enabled()):
            graph = _AppendGraph(pool)
            heads.append_graph = graph
        try:
            positions, _ = cache._position_buffers(capacity)
            return graph.run(heads, pool, positions, packed, tiles)
        except BaseException:
            heads.append_graph = None
            raise
