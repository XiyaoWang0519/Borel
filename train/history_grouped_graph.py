"""Bounded CUDA replay for the private part of merged Borel 2 collection.

All slots use the existing stacked parameter tensors. A table resize discards
the graph. Every invocation supplies fresh decisions, ragged spans and slot
maps, and returns just the real logits. Sampling stays outside the capture.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from train.common import precision
from train.history_candidates import afterstate_features
from train.history_graph_pool import GraphPool
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_snapshot_layout import MergedLayout
    from train.history_snapshot_weights import SnapshotHeads

ROWS = 128
CANDIDATES = 8192
SHORT_CANDIDATES = 5120
LENGTH = 256
GROUPS = 32
MAX_GRAPHS = 16
MAX_SHORT_GRAPHS = 8

# (tokens per decision, tile size). Zero denotes tiles over actual candidates.
_SHAPES = ((1, 16), (8, 32), (15, 32), (60, 32), (68, 32), (0, 64))
_WIDE_SHAPES = (*_SHAPES, (0, 128))


def _capacity(repeat: int, block: int) -> int:
    size = ROWS * repeat if repeat else CANDIDATES
    return (size + block - 1) // block + GROUPS


def _make_tiles(slots, layout, shapes=_SHAPES) -> np.ndarray:
    """A disjoint tiling per identity. Stop zero skips inactive programs."""
    result = np.zeros((sum(_capacity(*s) for s in shapes), 3), np.int32)
    base = 0
    for repeat, block in shapes:
        bounds = layout.group_rows if repeat else layout.group_cands
        scale = repeat or 1
        tiles = [(slot, i, end * scale)
                 for slot, (start, end) in zip(slots, bounds, strict=True)
                 for i in range(start * scale, end * scale, block)]
        limit = _capacity(repeat, block)
        if len(tiles) > limit:
            raise ValueError("grouped projection plan exceeds its CUDA graph capacity")
        if tiles:
            result[base:base + len(tiles)] = tiles
        base += limit
    return result


class _RouterGraph:
    """All row counts and both candidate capacities reuse the same staging buffers."""

    def __init__(self, fields, state, ranks, grid_kv, four_warps, tiled_feedback=False,
                 grouped_tiles=False, review_shared=False, fused_readout=False,
                 fused_residual=False, live_norm=False, split_report=False, *,
                 graph_pool: GraphPool | None = None):
        self.four_warps = four_warps
        self.review_shared = review_shared
        self.tiled_feedback = tiled_feedback
        self.split_report = split_report
        self.grouped_tiles = grouped_tiles
        self.fused_readout = fused_readout
        self.fused_residual = fused_residual
        self.live_norm = live_norm
        if fused_residual:
            from train.history_candidate_gate import require_gate_stack
            require_gate_stack(state.device, "rollout_fused_residual")
        self.shapes = _WIDE_SHAPES if grouped_tiles else _SHAPES
        self.precision = precision.current()
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.device = state.device
        self.tiles = torch.empty((sum(_capacity(*s) for s in self.shapes), 3),
                                 dtype=torch.int32, device=self.device)
        self.state = state.new_zeros(ROWS, state.size(-1))
        self.score_terms = None
        self.ranks = ranks.new_zeros(ROWS, *ranks.shape[1:])
        self.kv = tuple(x.new_zeros(ROWS, LENGTH, x.size(-1)) for x in grid_kv)
        self.positions = torch.zeros(ROWS, LENGTH, dtype=torch.int32, device=self.device)
        self.fields = {}
        for key in ("obs", "cand", "cand_row", "eff_prefix", "seat"):
            x = fields[key]
            n = CANDIDATES if key in ("cand", "cand_row") else ROWS
            self.fields[key] = x.new_zeros(n, *x.shape[1:])
        self.fields["stream"] = torch.arange(ROWS, device=self.device)
        self.row_slot = self.fields["seat"].new_zeros(ROWS, dtype=torch.long)
        self.offsets = torch.zeros(ROWS + 1, device=self.device, dtype=torch.long)
        self.boundaries = torch.arange(ROWS + 1, device=self.device)
        self.pool = graph_pool or GraphPool()
        self.bias = state.new_empty(CANDIDATES)
        self.graphs = {}
        self.short_graphs = {}
        self.replays = 0

    def _inputs(self, slots, layout, fields, state, ranks, grid_kv, positions):
        n, c = len(layout.rows), len(fields["cand_row"])
        plan, = upload_arrays((_make_tiles(slots, layout, self.shapes),), self.device)
        self.tiles.copy_(plan)
        pad = fields["row_pad"]
        self.state[:n].copy_(state.flatten(0, 1).index_select(0, pad))
        self.ranks[:n].copy_(ranks)
        self.row_slot[:n].copy_(pad // layout.rows_per_slot)
        for key in ("obs", "cand", "cand_row", "eff_prefix", "seat"):
            self.fields[key][:len(fields[key])].copy_(fields[key])
        self.offsets.copy_(torch.searchsorted(fields["cand_row"], self.boundaries))
        # Prefix masks in the history kernel must still stop at the actual length.
        size = positions.size(1)
        self.fields["eff_prefix"][:n].clamp_max_(size - 1)
        self.positions[:n, :size].copy_(positions)
        for dst, src in zip(self.kv, grid_kv, strict=True):
            dst[:n, :size].copy_(src)
        return c

    def _body(self, params, cfg, eps, layout, capacity, readout, shared_router):
        from train.history_grouped_router import _grouped_body, _TileProjection
        from train.history_snapshot_batch import _merged_grid_exchange, _merged_grid_init

        plans, base = {}, 0
        for repeat, block in self.shapes:
            limit = _capacity(repeat, block)
            plans[repeat, block] = _TileProjection(
                self.tiles[base:base + limit], block, tf32=self.tf32, padded=True,
                wide_board=self.grouped_tiles and repeat == cfg.candidate_router_slots)
            base += limit
        cand = plans[0, 128 if self.grouped_tiles else 64]
        # Batch size can change the cuBLAS algorithm used by board attention.
        # Only the candidate axis may be padded. No padding participates in a span.
        n = len(layout.rows)
        fields = {k: v[:capacity] if k in ("cand", "cand_row") else v[:n]
                  for k, v in self.fields.items()}
        row_slot = self.row_slot[:n]
        gate = params["bg.write_gate"][row_slot, None]

        def prepare(state, linear, norm):
            state, ranks, ctx = _merged_grid_init(
                cfg, layout, fields, state, self.ranks[:n], tuple(x[:n] for x in self.kv),
                self.positions[:n],
                linear, norm, use_triton=True)
            exchange = _merged_grid_exchange(
                cfg, ctx, gate, linear, norm, use_triton=True, four_warps=self.four_warps,
                shared=self.review_shared)
            return state, ranks, exchange

        actions = afterstate_features(fields["obs"], fields["cand"], fields["cand_row"],
                                      include_action=True)
        return _grouped_body(params, cfg, eps, fields, self.state[:n], actions, None,
                             row_slot, self.offsets[:n + 1], plans, cand, prepare, self.tiled_feedback,
                             score_terms=self.score_terms[:capacity], readout=readout,
                             shared_router=shared_router, fused_residual=self.fused_residual,
                             live_norm=self.live_norm, split_report=self.split_report)

    def _capture(self, heads, layout, capacity):
        from train.history_grouped_router import fused_rank_readout, rank_readout

        # The gather and sum may use a different reduction tree on another
        # PyTorch/CUDA stack. Check the full tensor outside graph capture.
        readout = rank_readout

        def verify(*args):
            nonlocal readout
            ref = rank_readout(*args)
            trial = fused_rank_readout(*args)
            heads.readout_checks += 1
            if torch.equal(ref.view(torch.int32), trial.view(torch.int32)):
                readout = fused_rank_readout
            else:
                heads.readout_rejected += 1
            return ref

        graph = torch.cuda.CUDAGraph()
        if self.score_terms is None:
            self.score_terms = self.state.new_empty(CANDIDATES, heads.config.candidate_router_width)
        output = self.bias[:capacity]
        with self.pool.capture_stream():
            # Exercise the exact fixed strides and launch options before capture.
            self._body(heads.tensors, heads.config, heads.eps, layout, capacity,
                       verify if self.fused_readout else rank_readout, heads.shared_router)
            with self.pool.record(graph):
                output.copy_(self._body(heads.tensors, heads.config, heads.eps, layout, capacity,
                                        readout, heads.shared_router))
        heads.graph_captures += 1
        return graph, output, readout is fused_rank_readout

    def run(self, heads, layout, slots, fields, state, ranks, grid_kv, positions, short_graph):
        if not self.pool.accepts(state.device):
            return None
        n = len(layout.rows)
        # Share one pool and input storage. The extra captures never evict
        # regular ones and the exact row count stays part of both keys.
        short = (short_graph and len(fields["cand_row"]) <= SHORT_CANDIDATES
                 and (n in self.short_graphs or len(self.short_graphs) < MAX_SHORT_GRAPHS))
        graphs = self.short_graphs if short else self.graphs
        if not short and n not in graphs and len(graphs) >= MAX_GRAPHS:
            return None
        c = self._inputs(slots, layout, fields, state, ranks, grid_kv, positions)
        if n not in graphs:
            graphs[n] = self._capture(heads, layout, SHORT_CANDIDATES if short else CANDIDATES)
            heads.short_graph_captures += int(short)
        # Graphs share no persistent results. The single caller stream serializes
        # replay and the copy out before any other graph can reuse this pool.
        graph, output, fused = graphs[n]
        graph.replay()
        self.replays += 1
        heads.graph_replays += 1
        heads.short_graph_replays += int(short)
        heads.readout_replays += int(fused)
        # PyTorch can select a different FP32 reduction tree on a few real
        # candidates than on a full graph. Sum before the bias, as in eager.
        result = self.score_terms[:c].sum(-1, keepdim=True).squeeze(-1) + output[:c]
        self.score_terms.zero_()
        output.zero_()
        # No private hand, choice or per-decision representation is a cache entry.
        # Padding reads only zeros, even after a change of live policy or row count.
        for x in (self.state, self.ranks, self.row_slot, self.offsets, self.tiles):
            x.zero_()
        for name, x in self.fields.items():
            if name != "stream":
                x.zero_()
        return result


def replay_grouped(heads: SnapshotHeads, layout: MergedLayout, slots: Sequence[int],
                   fields: dict[str, Tensor], state: Tensor, ranks: Tensor,
                   grid_kv: tuple[Tensor, Tensor], positions: Tensor,
                   four_warps: bool, tiled_feedback: bool = False,
                   grouped_tiles: bool = False, review_shared: bool = False,
                   short_graph: bool = False, fused_readout: bool = False, *,
                   fused_residual: bool = False, live_norm: bool = False,
                   split_report: bool = False) -> Tensor | None:
    """Return None for layouts handled by the ordinary grouped forward."""
    heads.graph_attempts += 1
    if (torch.is_grad_enabled() or not state.is_cuda or state.dtype != torch.float32
            or heads.config.grid_width > 128
            or not layout.identity_streams or len(slots) > GROUPS
            or not 0 < len(layout.rows) <= ROWS or not 0 < len(fields["cand_row"]) <= CANDIDATES
            or not 0 < positions.size(1) <= LENGTH):
        return None
    with torch.cuda.device(state.device):
        graph = heads.router_graph
        if (graph is None or graph.precision != precision.current()
                or graph.tf32 != bool(torch.backends.cuda.matmul.allow_tf32)
                or graph.four_warps != four_warps
                or graph.review_shared != review_shared
                or graph.tiled_feedback != tiled_feedback
                or graph.split_report != split_report
                or graph.grouped_tiles != grouped_tiles
                or graph.fused_readout != fused_readout
                or graph.fused_residual != fused_residual or graph.live_norm != live_norm
                or graph.deterministic != torch.are_deterministic_algorithms_enabled()):
            if not heads.graph_pool.accepts(state.device):
                return None
            graph = _RouterGraph(fields, state, ranks, grid_kv, four_warps, tiled_feedback,
                                 grouped_tiles, review_shared, fused_readout, fused_residual, live_norm,
                                 split_report=split_report, graph_pool=heads.graph_pool)
            heads.router_graph = graph
        try:
            return graph.run(heads, layout, slots, fields, state, ranks, grid_kv, positions, short_graph)
        except BaseException:
            heads.router_graph = None
            raise
