"""Tiled online softmax for private attention, including flat ragged move banks.

One program owns a query tile. Save row maxima and inverse masses separately:
even a large common bias must not erase the log normalizer in backward.
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit
def _attention(Q, K, V, Mask, Starts, Counts, Visible, Out, Stats, Grad, DQ, DK, DV, DB,
               N, L, Base, SM0, SM1, SM2, SM3,
               H: tl.constexpr, D: tl.constexpr, BOARD: tl.constexpr,
               BALANCE: tl.constexpr, BOOL: tl.constexpr, BF16: tl.constexpr,
               BACK: tl.constexpr, M: tl.constexpr, T: tl.constexpr, W: tl.constexpr):
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, W)
    row = bh * N + i
    qi = row[:, None] * D + d[None, :]
    valid = (i[:, None] < N) & (d[None, :] < D)
    q = tl.load(Q + qi, valid, 0.)
    length = L
    if BOARD:
        start = tl.load(Starts + b)
        count = tl.load(Counts + b)
        length = L + count
        if BALANCE:
            past = tl.load(Visible + b)
            board_bias = -tl.log(BOARD * 1.)
            past_bias = -tl.log(tl.maximum(past, 1).to(tl.float32))
            move_bias = -tl.log(count.to(tl.float32))
    if BACK:
        do = tl.load(Grad + qi, valid, 0.)
        delta = tl.sum(do * tl.load(Out + qi, valid, 0.), 1)
        peak = tl.load(Stats + 2 * row, i < N, 0.)
        inv = tl.load(Stats + 2 * row + 1, i < N, 0.)
    else:
        peak = tl.full((M,), -float("inf"), tl.float32)
        mass = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, W), tl.float32)
    for lo in range(0, length, T):
        j = lo + tl.arange(0, T)
        pos = b * L + j
        if BOARD:
            pos = tl.where(j < L, pos, Base + start + j - L)
        ki = (pos[:, None] * H + h) * D + d[None, :]
        ok = (j[:, None] < length) & (d[None, :] < D)
        k = tl.load(K + ki, ok, 0.)
        v = tl.load(V + ki, ok, 0.)
        if BF16:
            s = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16)))
        else:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        s *= D ** -0.5
        if BOARD:
            in_past = (j >= BOARD) & (j < L)
            seen = tl.load(Mask + b * (L - BOARD) + j - BOARD, in_past, 0)
            if BALANCE:
                s += tl.where(j < BOARD, board_bias, tl.where(j < L, past_bias, move_bias))[None, :]
            s = tl.where(((~in_past) | (seen != 0))[None, :], s, -float("inf"))
        else:
            mi = b * SM0 + h * SM1 + i[:, None] * SM2 + j[None, :] * SM3
            mask = tl.load(Mask + mi, (i[:, None] < N) & (j[None, :] < L), 0)
            if BOOL:
                s = tl.where(mask != 0, s, -float("inf"))
            else:
                s += mask
        s = tl.where((i[:, None] < N) & (j[None, :] < length), s, -float("inf"))
        if BACK:
            p = tl.exp(s - peak[:, None]) * inv[:, None]
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            if DB is not None:
                tl.store(DB + row[:, None] * L + j[None, :], ds,
                         (i[:, None] < N) & (j[None, :] < L))
            ds *= D ** -0.5
            acc += tl.dot(ds, k, input_precision="ieee")
            dk = tl.dot(tl.trans(ds), q, input_precision="ieee")
            dv = tl.dot(tl.trans(p), do, input_precision="ieee")
            tl.atomic_add(DK + ki, dk, ok)
            tl.atomic_add(DV + ki, dv, ok)
        else:
            high = tl.maximum(peak, tl.max(s, 1))
            safe = tl.where(high == -float("inf"), 0., high)
            scale = tl.exp(peak - safe)
            p = tl.exp(s - safe[:, None])
            mass = mass * scale + tl.sum(p, 1)
            acc = acc * scale[:, None] + tl.dot(p, v, input_precision="ieee")
            peak = high
    if BACK:
        tl.store(DQ + qi, acc, valid)
    else:
        inv = 1. / tl.where(mass == 0., 1., mass)
        tl.store(Out + qi, acc * inv[:, None], valid)
        tl.store(Stats + 2 * row, tl.where(mass == 0., 0., peak), i < N)
        tl.store(Stats + 2 * row + 1, inv, i < N)


def _launch(tensors, length, board, balance, bf16, grad=None, db=None):
    q, k, v, mask, *_ = tensors
    b, h, n, d = q.shape
    strides = (0,) * 4 if board else mask.stride()
    args = (n, length, b * length, *strides, h, d, board, balance, mask.dtype == torch.bool, bf16)
    grid = (triton.cdiv(n, 32), b * h)
    width = max(16, triton.next_power_of_2(d))
    dq = dk = dv = None
    if grad is not None:
        grad = grad.contiguous()
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
    with torch.cuda.device(q.device):
        _attention[grid](*tensors, grad, dq, dk, dv, db, *args,
                         grad is not None, 32, 32, width, num_stages=1)
    return dq, dk, dv


class _Tiled(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, starts, counts, visible, length, board, balance, bf16):
        out = torch.empty_like(q)
        stats = q.new_empty(*q.shape[:-1], 2)
        ctx.args = length, board, balance, bf16
        tensors = q, k, v, mask, starts, counts, visible, out, stats
        _launch(tensors, *ctx.args)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, mask, *_ = ctx.saved_tensors
        db = q.new_empty(mask.shape) if ctx.needs_input_grad[3] else None
        dq, dk, dv = _launch(ctx.saved_tensors, *ctx.args, grad, db)
        return dq, dk, dv, db, None, None, None, None, None, None, None


def _apply(*args):
    if torch.compiler.is_compiling():
        from train.common.compiled_attention import tiled
        return tiled(*args)[0]
    return _Tiled.apply(*args)


def masked(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, bf16: bool) -> Tensor:
    b, h, n, d = q.shape
    length = k.size(2)
    def pack(x):
        return x.transpose(1, 2).contiguous().view(-1, h, d)
    return _apply(q.contiguous(), pack(k), pack(v), mask.expand(b, h, n, length),
                        None, None, None, length, 0, False, bf16)


def ragged(q: Tensor, memory: Tensor, moves: Tensor, visible: Tensor, starts: Tensor,
           counts: Tensor, balance: bool, bf16: bool) -> Tensor:
    _, h, board, d = q.shape
    bank = torch.cat((memory.flatten(0, 1), moves))
    k, v = bank.view(-1, 2, h, d).unbind(1)
    return _apply(q.contiguous(), k.contiguous(), v.contiguous(), visible.contiguous(),
                        starts.contiguous(), counts.contiguous(), visible.sum(1), memory.size(1),
                        board, balance, bf16)
