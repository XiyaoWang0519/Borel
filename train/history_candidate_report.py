"""Parallel report scores with the same online FP32 reduction as _report_fwd.

Only the fixed 8-slot, 8-head, depth-48 route uses these kernels. Long
decisions deposit independent 64-column score tiles in a ragged workspace.
The second pass consumes them in candidate order. Short decisions finish
in one block and never touch the workspace.
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit
def _halves(x, half: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(x, (8, 2, half)), (0, 2, 1)))
    return a + b


@triton.jit
def _denominator(p):
    # Reproduce the four-warp baseline sum in one warp. The first addition
    # is between neighbours, followed by distances 32, 16, 8, 4, 2.
    a, b = tl.split(tl.reshape(p, (8, 32, 2)))
    x = _halves(a + b, 16)
    x = _halves(x, 8)
    x = _halves(x, 4)
    x = _halves(x, 2)
    return tl.reshape(_halves(x, 1), (8,))


@triton.jit(do_not_specialize=["N", "C"])
def _scores(Q, K, V, OFFSETS, ROWS, OUT, LSE, SCORES, MAXIMA, N, C,
            SCALE: tl.constexpr, SAVE_LSE: tl.constexpr, SV: tl.constexpr):
    pid = tl.program_id(0) // 8
    h = tl.program_id(0) % 8
    # One block per decision plus one for each aligned 64th candidate.
    # The latter anchors enumerate the *extra* chunks of the anchor's
    # decision. An unused last anchor of a decision does no work.
    i = pid
    anchor = -1
    if pid >= N:
        anchor = (pid - N + 1) * 64 - 1
        live = tl.minimum(C, tl.load(OFFSETS + N).to(tl.int32))
        if anchor >= live:
            return
        i = tl.load(ROWS + anchor).to(tl.int32)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    part = tl.where(pid < N, 0, (anchor - start) // 64 + 1)
    first = start + part * 64
    if first >= end and pid >= N:
        return
    m = tl.arange(0, 8)
    d = tl.arange(0, 64)
    j = tl.arange(0, 64)
    loc = (i * 8 + m) * 8 + h
    index = loc[:, None] * 48 + d[None, :]
    valid = d < 48
    if first >= end:
        tl.store(OUT + index, tl.zeros((8, 64), tl.float32), valid[None, :])
        if SAVE_LSE:
            tl.store(LSE + loc, tl.zeros((8,), tl.float32))
        return
    col = first + j
    mask = (col[:, None] < end) & valid[None, :]
    q = tl.load(Q + index, valid[None, :], 0.)
    k = tl.load(K + col[:, None] * 384 + h * 48 + d[None, :], mask, 0.)
    scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
    scores = tl.where(col[None, :] < end, scores, -float("inf"))
    maximum = tl.max(scores, 1)
    if end - start > 64:
        # i + floor(start / 64) reserves at least ceil(length / 64) tiles
        # before the next decision. No scan or host-side sorting is needed.
        dst = ((i + start // 64 + part) * 8 + h) * 8 + m
        tl.store(SCORES + dst[:, None] * 64 + j[None, :], scores)
        tl.store(MAXIMA + dst, maximum)
        return
    v = tl.load(V + col[:, None] * SV + h * 48 + d[None, :], mask, 0.)
    prob = tl.exp(scores - maximum[:, None])
    total = tl.sum(prob, 1)
    value = tl.dot(prob, v, input_precision="ieee")
    tl.store(OUT + index, value / total[:, None], valid[None, :])
    if SAVE_LSE:
        tl.store(LSE + loc, maximum + tl.log(total))


@triton.jit
def _combine(OFFSETS, OUT, LSE, V, SCORES, MAXIMA, SAVE_LSE: tl.constexpr, SV: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // 24
    h = pid // 3 % 8
    block = pid % 3
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    if end - start <= 64:
        return
    base = i + start // 64
    m = tl.arange(0, 8)
    d = block * 16 + tl.arange(0, 16)
    maximum = tl.full((8,), -float("inf"), tl.float32)
    denom = tl.zeros((8,), tl.float32)
    acc = tl.zeros((8, 16), tl.float32)
    for part in range(0, tl.cdiv(end - start, 64)):
        j = tl.arange(0, 64)
        k = start + part * 64 + j
        loc = ((base + part) * 8 + h) * 8 + m
        scores = tl.load(SCORES + loc[:, None] * 64 + j[None, :])
        v = tl.load(V + k[:, None] * SV + h * 48 + d[None, :], k[:, None] < end, 0.)
        current = tl.maximum(maximum, tl.load(MAXIMA + loc))
        p = tl.exp(scores - current[:, None])
        corr = tl.exp(maximum - current)
        acc = tl.dot(p, v, acc * corr[:, None], input_precision="ieee")
        denom = denom * corr + _denominator(p)
        maximum = current
    out = (i * 8 + m) * 8 + h
    tl.store(OUT + out[:, None] * 48 + d[None, :], acc / denom[:, None])
    if SAVE_LSE:
        if block == 0:
            tl.store(LSE + out, maximum + tl.log(denom))


def split_report(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor, rows: Tensor,
                 out: Tensor, lse: Tensor, save_lse: bool) -> bool:
    """Called on the active device. Decline layouts outside the measured envelope."""
    n, c = q.size(0), k.size(0)
    if (not 0 < n <= 1024 or not 0 < c <= 131072 or q.shape[1:] != (8, 8, 48)
            or k.shape != (c, 8, 48) or v.shape != k.shape or not q.is_contiguous()
            or not k.is_contiguous() or v.stride() not in ((384, 48, 1), (768, 48, 1))
            or any(t.dtype != torch.float32 or t.device != q.device for t in (q, k, v))
            or rows.shape != (c,) or rows.dtype not in (torch.int64, torch.int32)
            or not rows.is_contiguous() or rows.device != q.device):
        return False
    count = n + c // 64
    scores = q.new_empty((count, 8, 8, 64))
    maxima = q.new_empty((count, 8, 8))
    _scores[(count * 8,)](q, k, v, offsets, rows, out, lse, scores, maxima, n, c,
                           48 ** -.5, save_lse, v.stride(0),
                           num_warps=4, num_stages=1, enable_fp_fusion=False)
    _combine[(n * 24,)](offsets, out, lse, v, scores, maxima, save_lse, v.stride(0),
                         num_warps=1, num_stages=1, enable_fp_fusion=False)
    return True
