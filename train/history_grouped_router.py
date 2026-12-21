"""Grouped projections for real candidates, decisions and events with stacked FP32 weights.

Only imported for rollout_grouped_router. TF32 follows the CUDA matmul setting.
Slots are independent policies and can have very different numbers of rows.
A tile never crosses a slot boundary. No extra weight copies are needed.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
import triton
import triton.language as tl

from train.history_candidate_router import _round_forward, _router_forward
from train.history_rank_encoder import extract_cand_rank_weights
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_model import HistoryPolicyConfig
    from train.history_snapshot_batch import MergedLayout


@triton.jit
def _tf32(x):
    # tl.dot can truncate FP32 inputs to TF32. Explicitly round both operands
    # first, keeping the FP32 exponent and accumulating in FP32.
    return tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;", constraints="=r,f", args=[x],
        dtype=tl.int32, is_pure=True, pack=1,
    ).to(tl.float32, bitcast=True)


@triton.jit
def _linear(X, W, B, Tiles, Out, K: tl.constexpr, N: tl.constexpr,
            SWK: tl.constexpr, SWN: tl.constexpr, SLOPE: tl.constexpr,
            USE_TF32: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    block = 3 * tl.program_id(0)
    slot = tl.load(Tiles + block)
    row = tl.load(Tiles + block + 1) + tl.arange(0, BM)
    stop = tl.load(Tiles + block + 2)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        x = tl.load(X + row[:, None] * K + k[None, :],
                    (row[:, None] < stop) & (k[None, :] < K), other=0.)
        w = tl.load(W + slot * K * N + k[:, None] * SWK + col[None, :] * SWN,
                    (k[:, None] < K) & (col[None, :] < N), other=0.)
        if USE_TF32:
            acc = tl.dot(_tf32(x), _tf32(w), acc, input_precision="tf32")
        else:
            acc = tl.dot(x, w, acc, input_precision="ieee")
    bias = tl.load(B + slot * N + col, col < N, other=0.)
    y = acc + bias[None, :]
    if SLOPE >= 0.:
        y = tl.where(y >= 0., y, y * SLOPE)
    tl.store(Out + row[:, None] * N + col[None, :], y,
             (row[:, None] < stop) & (col[None, :] < N))


class _Projection:
    """Reuse one tile map for every linear layer with the same slot boundaries."""

    def __init__(self, slots: Sequence[int], bounds: list[tuple[int, int]], device: torch.device,
                 block: int, repeat: int = 1, tf32: bool | None = None) -> None:
        tiles = [(slot, i, end * repeat) for slot, (begin, end) in zip(slots, bounds, strict=True)
                 for i in range(begin * repeat, end * repeat, block)]
        self.tiles, = upload_arrays((np.asarray(tiles, np.int32),), device)
        self.block = block
        self.tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if tf32 is None else tf32

    def __call__(self, x: Tensor, w: Tensor, b: Tensor, slope: float = -1.) -> Tensor:
        x = x.contiguous()
        k, n = w.shape[-1], w.shape[1]
        assert x.shape[-1] == k and w.stride(0) == k * n and b.is_contiguous()
        y = x.new_empty((*x.shape[:-1], n))
        width = 128 if self.block == 64 else 64
        with torch.cuda.device(x.device):
            _linear[(len(self.tiles), triton.cdiv(n, width))](
                x, w, b, self.tiles, y, k, n, w.stride(2), w.stride(1), slope,
                self.tf32, self.block, width, 32,
                num_warps=4 if self.block == 64 else 2, num_stages=3,
                enable_fp_fusion=bool(self.tf32))
        return y


@triton.jit
def _affine_norm(X, W, B, Owners, Out, VECTORS, D: tl.constexpr,
                 PER_ROW: tl.constexpr, GROUP: tl.constexpr, STRIDE: tl.constexpr,
                 EPS: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    owner = tl.load(Owners + i // PER_ROW, i < VECTORS, other=0)
    # Each Q/K slice may skip the other projections between sets of heads.
    base = (i // GROUP) * STRIDE + (i % GROUP) * D
    valid = (i[:, None] < VECTORS) & (d[None, :] < D)
    x = tl.load(X + base[:, None] + d[None, :], valid, other=0.)
    offset = owner[:, None] * D + d[None, :]
    scale = tl.load(W + offset, valid, other=0.)
    bias = tl.load(B + offset, valid, other=0.)
    mean = tl.sum(x, axis=1) / D
    centered = tl.where(d[None, :] < D, x - mean[:, None], 0.)
    var = tl.sum(centered * centered, axis=1) / D
    norm = centered * tl.rsqrt(var[:, None] + EPS)
    tl.store(Out + i[:, None] * D + d[None, :], norm * scale + bias, valid)


def _norm(x: Tensor, w: Tensor, b: Tensor, index: Tensor, eps: float) -> Tensor:
    d = x.shape[-1]
    group = x.shape[-2] if x.ndim > 2 else 1
    vectors = x.numel() // d
    src = x.view(-1, group, d)
    assert src.stride(-1) == 1 and (group == 1 or src.stride(-2) == d)
    assert w.is_contiguous() and b.is_contiguous() and index.is_contiguous()
    bd = triton.next_power_of_2(d)
    bm = max(1, 2048 // bd)
    y = x.new_empty(x.shape)
    with torch.cuda.device(x.device):
        _affine_norm[(triton.cdiv(vectors, bm),)](
            src, w, b, index, y, vectors, d, vectors // len(x), group, src.stride(0),
            eps, bm, bd, num_warps=4,
            enable_fp_fusion=bool(torch.backends.cuda.matmul.allow_tf32))
    return y


def grouped_logits(params: dict[str, Tensor], cfg: HistoryPolicyConfig, eps: float,
                   layout: MergedLayout, slots: Sequence[int], fields: dict[str, Tensor],
                   state: Tensor, actions: Tensor, addon: Tensor | None, *,
                   prepare_grid=None) -> Tensor:
    """Reuse the actor's router math, selecting the appropriate policy in each layer."""
    pad, rows = fields["row_pad"], fields["cand_row"]
    if not len(rows):
        return state.new_empty(0)
    state = state.flatten(0, 1).index_select(0, pad)
    row_slot = pad // layout.rows_per_slot
    cand_slot = row_slot.index_select(0, rows)
    offsets = torch.searchsorted(rows, torch.arange(len(pad) + 1, device=rows.device))
    tokens, width = cfg.candidate_router_slots, cfg.candidate_router_width
    row = _Projection(slots, layout.group_rows, state.device, 16)
    board = _Projection(slots, layout.group_rows, state.device, 32, repeat=tokens)
    cand = _Projection(slots, layout.group_cands, state.device, 64)
    exchange = None
    if cfg.grid_layers and prepare_grid is None:
        raise ValueError("grouped belief grid requires its history and rank inputs")
    if prepare_grid is not None:
        # Advisor reads, writes and history review share the board's eight-token plan.
        plans = {1: row, tokens: board}
        plans.update({r: _Projection(slots, layout.group_rows, state.device, 32, repeat=r)
                      for r in (15, 60, 68)})

        def grid_linear(x, name):
            w, b = params[name + "_w"], params[name + "_b"]
            return plans[x.numel() // (len(x) * x.shape[-1])](
                x, w.transpose(1, 2), b[:, 0])

        def grid_norm(x, name):
            return _norm(x.contiguous(), params[name + "_w"][:, 0], params[name + "_b"][:, 0],
                         row_slot, eps)

        state, ranks, exchange = prepare_grid(state, grid_linear, grid_norm)
        projected = grid_linear(ranks, "rr.proj")
        top, weights, has_cards = extract_cand_rank_weights(fields["cand"].float())
        context = (projected[rows[:, None], top] * weights[..., None]).sum(dim=1)
        normed = _norm(context, params["rr.norm_w"], params["rr.norm_b"], cand_slot, eps)
        addon = params["rr.gate"][cand_slot] * normed * has_cards
    slope = cfg.negative_slope
    for name in ("a0", "a1"):
        actions = cand(actions, params[name + "_w"].transpose(1, 2), params[name + "_b"][:, 0], slope)

    def layer(prefix: str):
        def apply(name: str, x: Tensor) -> Tensor:
            key = prefix + name
            if name in ("board_ffn", "cand_ffn", "score_head"):
                proj = board if name == "board_ffn" else cand
                y = proj(x, params[key + ".0.weight"], params[key + ".0.bias"], slope)
                w, b = params[key + ".2.weight"], params[key + ".2.bias"]
                if name == "score_head":
                    # One output per candidate. Keep the final dot product in FP32.
                    score = (y * w[:, 0].index_select(0, cand_slot)).sum(-1, keepdim=True)
                    return score + b.index_select(0, cand_slot)
                return proj(y, w, b)
            w, b = params[key + ".weight"], params[key + ".bias"]
            if w.ndim == 2:
                is_x = name.startswith("ln_x") or name in ("k_norm_x", "q_norm_x", "coda_norm")
                return _norm(x, w, b, cand_slot if is_x else row_slot, eps)
            if name in ("board_in_proj", "state_to_cand"):
                return row(x, w, b)
            proj = cand if name.endswith("_x") or name == "cand_in_proj" else board
            return proj(x, w, b)
        return apply

    def step(t, *args, **kwargs):
        return _round_forward(layer(f"cr.rounds.{t}."), *args, width=width, slots=tokens,
                              heads=cfg.candidate_router_heads, **kwargs)

    return _router_forward(
        layer("cr."), step, state, actions, rows, width=width, slots=tokens,
        heads=cfg.candidate_router_heads, rounds=cfg.candidate_router_rounds,
        g_b=params["cr.g_b"].index_select(0, row_slot).transpose(0, 1),
        g_x=params["cr.g_x"].index_select(0, cand_slot).transpose(0, 1),
        offsets=offsets, use_triton=True, return_features=False, cand_addon=addon,
        exchange=exchange)
