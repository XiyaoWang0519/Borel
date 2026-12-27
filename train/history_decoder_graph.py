"""Bounded private decoder replay on the real rows of a merged Borel 2 step.

The public page pool is read-only here. Per-decision private inputs and
relative biases stay on this stream and are never appended to a history.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
import weakref

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from train.common import precision
from train.history_attention import private_sdpa
from train.history_decoder import (
    MAX_SUMMARY_ROUND, REL_SEAT_BUCKETS, _bias_indices, _compute_rel_buckets, _gather_attn_bias,
)
from train.history_graph_pool import GraphPool
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_snapshot_layout import MergedLayout
    from train.history_snapshot_weights import SnapshotHeads

ROWS = 128
LENGTH = 160
GROUPS = 32
_SHAPES = ((1, 16), (4, 32))


def pack_queries(values: dict[str, Tensor], layers: int) -> None:
    """Pack four projections at slot-write time. Keep their original fallback weights."""
    for layer in range(layers):
        for suffix in ("w", "b"):
            values[f"d{layer}_queries_{suffix}"] = torch.cat(
                [values[f"d{layer}_{key}_{suffix}"] for key in ("q", "rs", "rr", "rt")], -1)


def _capacity(repeat: int, block: int) -> int:
    return ROWS * repeat // block + GROUPS + 1


def _tiles(slots: Sequence[int], bounds: list[tuple[int, int]]) -> np.ndarray:
    """A tile reads exactly one identity's parameters, including on partial batches."""
    groups = list(zip(slots, bounds, strict=True))
    if bounds[-1][1] < ROWS:
        groups.append((slots[0], (bounds[-1][1], ROWS)))
    out = np.zeros((sum(_capacity(*s) for s in _SHAPES), 3), np.int32)
    start = 0
    for repeat, block in _SHAPES:
        tiles = [(slot, row, end * repeat) for slot, (begin, end) in groups
                 for row in range(begin * repeat, end * repeat, block)]
        out[start:start + len(tiles)] = tiles
        start += _capacity(repeat, block)
    return out


class _DecoderGraph:
    def __init__(self, pool: Tensor, *, graph_pool: GraphPool | None = None) -> None:
        from train.history_grouped_router import _TileProjection

        self.device = pool.device
        self.pool = graph_pool or GraphPool()
        self.precision = precision.current()
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.kv = weakref.ref(pool)
        self.output = pool.new_empty(ROWS, 1024)
        self.address = pool.data_ptr()
        self.private = pool.new_zeros((ROWS, 1, 1024))
        self.meta = torch.zeros((4, ROWS), dtype=torch.long, device=self.device)
        self.owner, self.seat, self.round, self.prefix = self.meta.unbind(0)
        self.positions = self.meta.new_zeros((2, ROWS, LENGTH))
        self.pages = self.meta.new_empty((ROWS, LENGTH))
        self.tiles = self.meta.new_zeros((sum(_capacity(*s) for s in _SHAPES), 3), dtype=torch.int32)
        self.plans = {}
        start = 0
        for repeat, block in _SHAPES:
            end = start + _capacity(repeat, block)
            self.plans[repeat] = _TileProjection(self.tiles[start:end], block, self.tf32, padded=True)
            start = end
        self.graph = None

    def _body(self, heads: SnapshotHeads, pool: Tensor) -> Tensor:
        from train.history_snapshot_weights import step_buckets

        t, cfg = heads.tensors, heads.config
        slots, h, width = cfg.private_query_slots, cfg.heads, cfg.width
        depth, slope = width // h, cfg.negative_slope
        owner = self.owner

        def norm(x: Tensor, name: str) -> Tensor:
            a = F.layer_norm(x, (x.shape[-1],), eps=heads.eps)
            return torch.addcmul(t[name + "_b"][owner], a, t[name + "_w"][owner])

        def linear(x: Tensor, name: str, activation: float = -1.) -> Tensor:
            w, b = t[name + "_w"], t[name + "_b"]
            return self.plans[x.shape[1]](x, w.transpose(1, 2), b, activation)

        query = linear(self.private, "pq") + t["seat"][owner, self.seat][:, None]
        qround = t["d_qround"][owner, self.round.clamp(0, cfg.max_rounds - 1)]
        base = norm(query + t["d_rb"][owner], "n1") + qround[:, None]
        z = z0 = base + t["d_slots"][owner]
        buckets = _compute_rel_buckets(
            self.positions[0], self.positions[1], self.prefix[:, None], self.seat[:, None],
            self.round.clamp(0, MAX_SUMMARY_ROUND)[:, None], cfg.max_rounds, True)
        indices = _bias_indices(*(v[:, None].expand(-1, slots, LENGTH) for v in buckets), h)
        dims = [width, h * REL_SEAT_BUCKETS, h * (cfg.max_rounds + 1), h * step_buckets(cfg)]
        for i in range(cfg.private_decoder_layers):
            name = f"d{i}_"
            packed = pool[:, i].index_select(0, self.pages.flatten())
            key, value = packed.view(ROWS, LENGTH, 2, h, depth).unbind(2)
            projections = linear(norm(z, name + "qln"), name + "queries")
            q, *biases = projections.split(dims, dim=-1)
            q = norm(q.reshape(ROWS, slots * h, depth), name + "qn")
            bias = _gather_attn_bias(
                *(v.view(ROWS, slots, h, -1).transpose(1, 2) for v in biases), indices)
            # Each real decision has at least BOS at position zero.
            out = private_sdpa(
                q.view(ROWS, slots, h, depth).transpose(1, 2), key.transpose(1, 2),
                value.transpose(1, 2), attn_mask=bias)
            z = z + linear(out.transpose(1, 2).reshape(ROWS, slots, width), name + "o")
            hidden = linear(norm(z, name + "fln"), name + "f0", slope)
            z = z + linear(hidden, name + "f1")

        base = base + linear((z - z0).reshape(ROWS, 1, slots * width), "d_sproj")
        state = norm(base + linear(linear(base, "f0", slope), "f1"), "n2")
        combined = norm(torch.cat((self.private, state), dim=-1), "tn")
        hidden = linear(combined, "t0", slope)
        return norm(self.private + linear(hidden, "t1"), "sn")[:, 0]

    def _capture(self, heads: SnapshotHeads, pool: Tensor) -> None:
        graph = torch.cuda.CUDAGraph()
        with self.pool.capture_stream():
            self._body(heads, pool)
            with self.pool.record(graph):
                self.output.copy_(self._body(heads, pool))
        self.graph = graph
        heads.decoder_graph_captures += 1

    def run(self, heads, layout, slots, fields, private, ps, pr, kv):
        if not self.pool.accepts(private.device):
            return None
        n, length = len(layout.rows), kv.size
        pad = fields["row_pad"]
        self.private[:n, 0].copy_(private.flatten(0, 1).index_select(0, pad))
        self.owner[:n].copy_(pad // layout.rows_per_slot)
        if n < ROWS:
            self.owner[n:].fill_(slots[0])
        self.round[:n].copy_(fields["round_index"])
        self.seat[:n].copy_(fields["seat"])
        self.prefix[:n].copy_(fields["eff_prefix"]).clamp_max_(length - 1)
        self.positions[0, :n, :length].copy_(ps)
        self.positions[1, :n, :length].copy_(pr)
        # Never gather an unused or recycled page for a padded token.
        rows = kv.rows.view(n, length)
        self.pages[:n].copy_(rows[:, :1])
        self.pages[:n, :length].copy_(rows)
        if n < ROWS:
            self.pages[n:].copy_(rows[:1, :1])
        tiles, = upload_arrays((_tiles(slots, layout.group_rows),), self.device)
        self.tiles.copy_(tiles)
        if self.graph is None:
            self._capture(heads, kv.pool.decoder_kv)
        self.graph.replay()
        heads.decoder_graph_replays += 1
        result = private.new_zeros(private.shape)
        result.flatten(0, 1).index_copy_(0, pad, self.output[:n])
        for x in (self.private, self.meta, self.positions, self.pages, self.tiles, self.output):
            x.zero_()
        return result


def replay_decoder(heads: SnapshotHeads, layout: MergedLayout, slots: Sequence[int],
                   fields: dict[str, Tensor], private: Tensor, pos_seat: Tensor | None,
                   pos_round: Tensor | None, kv) -> Tensor | None:
    """Only the deployed, multi-slot, paged shape uses compact projection math."""
    from train.history_paged_cache import PagedDecoderKV

    heads.decoder_graph_attempts += 1
    cfg = heads.config
    n = len(layout.rows)
    if (torch.is_grad_enabled() or not private.is_cuda or private.dtype != torch.float32
            or not layout.identity_streams
            or not 96 <= n <= ROWS or not 2 <= layout.slots <= GROUPS
            or layout.rows_per_slot < 40 or len(slots) > GROUPS
            or not isinstance(kv, PagedDecoderKV) or kv.streams != n
            or len(kv) != cfg.private_decoder_layers or not 1 <= kv.size <= LENGTH
            or pos_seat is None or pos_round is None or pos_seat.shape != (n, kv.size)
            or pos_round.shape != pos_seat.shape or fields.get("round_index") is None
            or fields.get("eff_prefix") is None
            or (cfg.width, cfg.heads, cfg.max_rounds, cfg.round_summary_tokens,
                cfg.private_query_slots, cfg.private_hidden, cfg.trunk_hidden, cfg.negative_slope)
            != (128, 8, 16, 4, 4, 1024, 2048, .01)):
        return None
    pool = kv.pool.decoder_kv
    with torch.cuda.device(private.device):
        graph = heads.decoder_graph
        if (graph is None or graph.precision != precision.current()
                or graph.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graph.kv() is not pool or graph.address != pool.data_ptr()
                or graph.deterministic != torch.are_deterministic_algorithms_enabled()):
            if not heads.graph_pool.accepts(private.device):
                return None
            graph = _DecoderGraph(pool, graph_pool=heads.graph_pool)
            heads.decoder_graph = graph
        try:
            return graph.run(heads, layout, slots, fields, private, pos_seat, pos_round, kv)
        except BaseException:
            heads.decoder_graph = None
            raise
