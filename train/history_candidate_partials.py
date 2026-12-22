"""FP32 router backward for eight slots, eight heads and depth 48.

Independent candidates can finish in parallel. Only the gradients flowing
to the shared board depend on all legal actions. Store their coefficients
in candidate order, then keep the original blocks of 64 and increasing
block order for that reduction. No atomic operations or host counts.
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "C", "SQ", "SK", "SV", "SQ1", "SK1", "SV1"])
def _candidate_grad(
    Q, K, V, O, DO, LSE, OFFSETS, ROWS, DQ, DK, DV, DS, P,
    N, C, SQ, SK, SV, SQ1, SK1, SV1,
    SCALE: tl.constexpr, BLOCK: tl.constexpr, REPORT: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    i = tile.to(tl.int64)
    # The first tile of each decision and one possible successor per full
    # block. Use live bounds here as well as in the original feedback graph.
    anchor = (tile - N + 1) * BLOCK - 1
    if tile >= N:
        if anchor >= tl.load(OFFSETS + N):
            return
        i = tl.load(ROWS + anchor).to(tl.int64)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    if tile >= N:
        start += ((anchor - start) // BLOCK + 1) * BLOCK
    if start >= end:
        return

    j = start + tl.arange(0, BLOCK)
    m = tl.arange(0, 16)
    d = tl.arange(0, 64)
    cm = (j[:, None] < end) & (d[None, :] < 48)
    bm = (m[:, None] < 8) & (d[None, :] < 48)
    col = h * 48 + d[None, :]
    cand = j[:, None] * 384 + col
    board = (i * 8 + m[:, None]) * 384 + col
    aux = (h * C + j[:, None]) * 8 + m[None, :]
    valid = (j[:, None] < end) & (m[None, :] < 8)
    j64 = j[:, None].to(tl.int64)
    m64 = m[:, None].to(tl.int64)
    if REPORT:
        q = tl.load(Q + i * SQ + m64 * SQ1 + col, bm, 0.)
        k = tl.load(K + j64 * SK + col, cm, 0.)
        v = tl.load(V + j64 * SV + col, cm, 0.)
        o = tl.load(O + board, bm, 0.)
        do = tl.load(DO + board, bm, 0.)
        lse = tl.load(LSE + (i * 8 + m) * 8 + h, m < 8, 0.)
        mask = tl.trans(valid)
    else:
        q = tl.load(Q + j64 * SQ + col, cm, 0.)
        k = tl.load(K + i * SK + m64 * SK1 + col, bm, 0.)
        v = tl.load(V + i * SV + m64 * SV1 + col, bm, 0.)
        o = tl.load(O + cand, cm, 0.)
        do = tl.load(DO + cand, cm, 0.)
        lse = tl.load(LSE + j * 8 + h, j < end, 0.)
        mask = valid

    delta = tl.sum(do * o, axis=1)
    score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
    p = tl.where(mask, tl.exp(score - lse[:, None]), 0.)
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    ds = p * (dp - delta[:, None])
    if REPORT:
        dk = tl.dot(tl.trans(ds), q, input_precision="ieee") * SCALE
        dv = tl.dot(tl.trans(p), do, input_precision="ieee")
        tl.store(DK + cand, dk, cm)
        tl.store(DV + cand, dv, cm)
        tl.store(DS + aux, tl.trans(ds), valid)
    else:
        dq = tl.dot(ds, k, input_precision="ieee") * SCALE
        tl.store(DQ + cand, dq, cm)
        tl.store(DS + aux, ds, valid)
        tl.store(P + aux, p, valid)


@triton.jit(do_not_specialize=["C", "SX"])
def _board_grad(
    X, DO, DS, P, OFFSETS, DX, DV, C, SX,
    SCALE: tl.constexpr, BD: tl.constexpr, REPORT: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    d = tl.program_id(2) * BD + tl.arange(0, BD)
    m = tl.arange(0, 16)
    dx = tl.zeros((16, BD), tl.float32)
    dv = tl.zeros((16, BD), tl.float32)
    for base in range(start, end, 64):
        j = base + tl.arange(0, 64)
        valid = (j[:, None] < end) & (m[None, :] < 8)
        aux = (h * C + j[:, None]) * 8 + m[None, :]
        ds = tl.load(DS + aux, valid, 0.)
        mask = (j[:, None] < end) & (d[None, :] < 48)
        col = h * 48 + d[None, :]
        x = tl.load(X + j[:, None].to(tl.int64) * SX + col, mask, 0.)
        dx += tl.dot(tl.trans(ds), x, input_precision="ieee")
        if not REPORT:
            p = tl.load(P + aux, valid, 0.)
            do = tl.load(DO + j[:, None] * 384 + col, mask, 0.)
            dv += tl.dot(tl.trans(p), do, input_precision="ieee")
    addr = (i * 8 + m[:, None]) * 384 + h * 48 + d[None, :]
    live = (m[:, None] < 8) & (d[None, :] < 48)
    tl.store(DX + addr, dx * SCALE, live)
    if not REPORT:
        tl.store(DV + addr, dv, live)


def split_backward(q: Tensor, k: Tensor, v: Tensor, out: Tensor, do: Tensor,
                   lse: Tensor, offsets: Tensor, rows: Tensor, dq: Tensor, dk: Tensor,
                   dv: Tensor, *, report: bool) -> None:
    """Use the checked strides and contiguous gradient buffers of the original path."""
    board, x, dx = (q, k, dq) if report else (k, q, dk)
    n, c = board.shape[0], x.shape[0]
    ds = q.new_empty((8, c, 8))
    p = None if report else torch.empty_like(ds)
    block = 16
    bd = 16 if report else 32
    scale = 48 ** -0.5
    with torch.cuda.device(q.device):
        _candidate_grad[(n + c // block, 8)](
            q, k, v, out, do, lse, offsets, rows, dq, dk, dv, ds, p,
            n, c, q.stride(0), k.stride(0), v.stride(0), q.stride(1), k.stride(1), v.stride(1),
            scale, block, report, num_warps=1, num_stages=1, enable_fp_fusion=False,
        )
        _board_grad[(n, 8, triton.cdiv(48, bd))](
            x, do, ds, p, offsets, dx, dv, c, x.stride(0), scale, bd, report,
            num_warps=1 if bd == 16 else 2, num_stages=1, enable_fp_fusion=False,
        )
