"""Fused Triton kernels for CandidateBoardRouter report and feedback.

Replaces the eager ``[sum_C, M, H, d]`` 4D tensor expansion and global
``scatter_reduce``/``index_add`` with tiled register-resident online softmax
(report: ``M`` board slots attending over ragged candidate spans) and tiled
fixed-key attention (feedback: ragged candidates attending over ``M`` board
slots).

By default both forward and backward use IEEE FP32 ``tl.dot`` with ``enable_fp_fusion=False``,
never touch PyTorch masked efficient SDPA, and perform zero global atomic adds
(deterministic across runs).
"""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl

from train.common import precision

MAX_SLOTS = 64
MAX_DEPTH = 128


def _prep_3d(t: Tensor) -> tuple[Tensor, int]:
    """Ensure inner ``(heads, depth)`` is contiguous without copying sliced rows."""
    _, heads, depth = t.shape
    if t.stride(1) == depth and t.stride(2) == 1:
        return t, t.stride(0)
    t = t.contiguous()
    return t, heads * depth


def _prep_4d(t: Tensor) -> tuple[Tensor, int, int]:
    """Ensure inner ``(heads, depth)`` is contiguous without copying sliced slots."""
    _, slots, heads, depth = t.shape
    if t.stride(2) == depth and t.stride(3) == 1:
        return t, t.stride(0), t.stride(1)
    t = t.contiguous()
    return t, slots * heads * depth, heads * depth


@triton.jit(do_not_specialize=["N", "C", "SQ0", "SQ1", "SK0", "SV0"])
def _report_fwd(
    Q, K, V, OFFSETS, OUT, LSE,
    N, C, SQ0, SQ1, SK0, SV0,
    SLOTS: tl.constexpr, HEADS: tl.constexpr, DEPTH: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr, BF16: tl.constexpr, SAVE_LSE: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    m = tl.arange(0, BLOCK_M)
    dk = tl.arange(0, BLOCK_D)
    valid_m = m < SLOTS
    valid_d = dk < DEPTH
    m64 = m[:, None].to(tl.int64)
    d64 = dk[None, :].to(tl.int64)
    out_off = ((i * SLOTS + m64) * HEADS + h) * DEPTH + d64
    qb_mask = valid_m[:, None] & valid_d[None, :]
    if start >= end:
        tl.store(OUT + out_off, tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32), mask=qb_mask)
        if SAVE_LSE:
            lse_off = (i * SLOTS + m.to(tl.int64)) * HEADS + h
            tl.store(LSE + lse_off, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=valid_m)
        return
    q_off = i * SQ0 + m64 * SQ1 + h * DEPTH + d64
    q = tl.load(Q + q_off, mask=qb_mask, other=0.0)
    maximum = tl.where(valid_m, float("-inf"), 0.0)
    denom = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    c_arange = tl.arange(0, BLOCK_C)
    for c_start in range(start, end, BLOCK_C):
        j = c_start + c_arange
        valid_c = j < end
        j64 = j[:, None].to(tl.int64)
        k_off = j64 * SK0 + h * DEPTH + d64
        v_off = j64 * SV0 + h * DEPTH + d64
        kv_mask = valid_c[:, None] & valid_d[None, :]
        k = tl.load(K + k_off, mask=kv_mask, other=0.0)
        v = tl.load(V + v_off, mask=kv_mask, other=0.0)
        if BF16:
            score = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * SCALE
        else:
            score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        score = tl.where(valid_m[:, None] & valid_c[None, :], score, float("-inf"))
        next_max = tl.where(valid_m, tl.maximum(maximum, tl.max(score, axis=1)), 0.0)
        correction = tl.where(valid_m, tl.exp(maximum - next_max), 0.0)
        prob = tl.exp(score - next_max[:, None])
        if BF16:
            acc = acc * correction[:, None] + tl.dot(prob.to(tl.bfloat16), v.to(tl.bfloat16))
        else:
            acc = acc * correction[:, None] + tl.dot(prob, v, input_precision="ieee")
        denom = denom * correction + tl.sum(prob, axis=1)
        maximum = next_max
    divisor = tl.where(valid_m, denom, 1.0)
    out = acc / divisor[:, None]
    tl.store(OUT + out_off, out, mask=qb_mask)
    if SAVE_LSE:
        lse = tl.where(valid_m, maximum + tl.log(divisor), 0.0)
        lse_off = (i * SLOTS + m.to(tl.int64)) * HEADS + h
        tl.store(LSE + lse_off, lse, mask=valid_m)


@triton.jit(do_not_specialize=["N", "C", "SQ0", "SQ1", "SK0", "SV0"])
def _report_bwd(
    Q, K, V, O, DO, LSE, OFFSETS, DQ, DK, DV,
    N, C, SQ0, SQ1, SK0, SV0,
    SLOTS: tl.constexpr, HEADS: tl.constexpr, DEPTH: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr, BF16: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    m = tl.arange(0, BLOCK_M)
    dk = tl.arange(0, BLOCK_D)
    valid_m = m < SLOTS
    valid_d = dk < DEPTH
    m64 = m[:, None].to(tl.int64)
    d64 = dk[None, :].to(tl.int64)
    out_off = ((i * SLOTS + m64) * HEADS + h) * DEPTH + d64
    qb_mask = valid_m[:, None] & valid_d[None, :]
    if start >= end:
        tl.store(DQ + out_off, tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32), mask=qb_mask)
        return
    q_off = i * SQ0 + m64 * SQ1 + h * DEPTH + d64
    q = tl.load(Q + q_off, mask=qb_mask, other=0.0)
    o = tl.load(O + out_off, mask=qb_mask, other=0.0)
    do = tl.load(DO + out_off, mask=qb_mask, other=0.0)
    lse_off = (i * SLOTS + m.to(tl.int64)) * HEADS + h
    lse = tl.load(LSE + lse_off, mask=valid_m, other=0.0)
    delta = tl.sum(do * o, axis=1)
    dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    c_arange = tl.arange(0, BLOCK_C)
    for c_start in range(start, end, BLOCK_C):
        j = c_start + c_arange
        valid_c = j < end
        j64 = j[:, None].to(tl.int64)
        k_off = j64 * SK0 + h * DEPTH + d64
        v_off = j64 * SV0 + h * DEPTH + d64
        grad_kv_off = (j64 * HEADS + h) * DEPTH + d64
        kv_mask = valid_c[:, None] & valid_d[None, :]
        k = tl.load(K + k_off, mask=kv_mask, other=0.0)
        v = tl.load(V + v_off, mask=kv_mask, other=0.0)
        if BF16:
            score = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * SCALE
        else:
            score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        p = tl.where(valid_m[:, None] & valid_c[None, :], tl.exp(score - lse[:, None]), 0.0)
        dv = tl.dot(tl.trans(p), do, input_precision="ieee")
        tl.store(DV + grad_kv_off, dv, mask=kv_mask)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dk_tile = tl.dot(tl.trans(ds), q, input_precision="ieee") * SCALE
        tl.store(DK + grad_kv_off, dk_tile, mask=kv_mask)
        dq += tl.dot(ds, k, input_precision="ieee")
    tl.store(DQ + out_off, dq * SCALE, mask=qb_mask)


@triton.jit(do_not_specialize=["N", "C", "SQ0", "SK0", "SK1", "SV0", "SV1"])
def _feedback_fwd(
    Q, K, V, OFFSETS, OUT, LSE,
    N, C, SQ0, SK0, SK1, SV0, SV1,
    SLOTS: tl.constexpr, HEADS: tl.constexpr, DEPTH: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr, BF16: tl.constexpr, SAVE_LSE: tl.constexpr, ROWS=None,
):
    tile = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    i = tile
    if ROWS is not None:
        if tile >= N:
            # Every complete local block contains exactly one global index
            # divisible by BLOCK_C after adding one. It owns the *next* block
            # of the same decision. The first N programs own the first blocks.
            anchor = (tile - N + 1) * BLOCK_C - 1
            if anchor >= tl.load(OFFSETS + N):
                return
            i = tl.load(ROWS + anchor).to(tl.int64)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    if ROWS is not None:
        if tile >= N:
            anchor = ((tile - N + 1) * BLOCK_C - 1).to(tl.int32)
            start += ((anchor - start) // BLOCK_C + 1) * BLOCK_C
        end = tl.minimum(start + BLOCK_C, end)
    if start >= end:
        return
    m = tl.arange(0, BLOCK_M)
    dk = tl.arange(0, BLOCK_D)
    valid_m = m < SLOTS
    valid_d = dk < DEPTH
    m64 = m[:, None].to(tl.int64)
    d64 = dk[None, :].to(tl.int64)
    kb_mask = valid_m[:, None] & valid_d[None, :]
    k_off = i * SK0 + m64 * SK1 + h * DEPTH + d64
    v_off = i * SV0 + m64 * SV1 + h * DEPTH + d64
    k = tl.load(K + k_off, mask=kb_mask, other=0.0)
    v = tl.load(V + v_off, mask=kb_mask, other=0.0)
    c_arange = tl.arange(0, BLOCK_C)
    for c_start in range(start, end, BLOCK_C):
        j = c_start + c_arange
        valid_c = j < end
        j64 = j[:, None].to(tl.int64)
        q_off = j64 * SQ0 + h * DEPTH + d64
        out_off = (j64 * HEADS + h) * DEPTH + d64
        q_mask = valid_c[:, None] & valid_d[None, :]
        q = tl.load(Q + q_off, mask=q_mask, other=0.0)
        if BF16:
            score = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * SCALE
        else:
            score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        score = tl.where(valid_m[None, :], score, float("-inf"))
        row_max = tl.max(score, axis=1)
        e = tl.exp(score - row_max[:, None])
        denom = tl.sum(e, axis=1)
        p = e / denom[:, None]
        if BF16:
            out = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        else:
            out = tl.dot(p, v, input_precision="ieee")
        tl.store(OUT + out_off, out, mask=q_mask)
        if SAVE_LSE:
            lse = row_max + tl.log(denom)
            tl.store(LSE + j.to(tl.int64) * HEADS + h, lse, mask=valid_c)


@triton.jit(do_not_specialize=["N", "C", "SQ0", "SK0", "SK1", "SV0", "SV1"])
def _feedback_bwd(
    Q, K, V, O, DO, LSE, OFFSETS, DQ, DK, DV,
    N, C, SQ0, SK0, SK1, SV0, SV1,
    SLOTS: tl.constexpr, HEADS: tl.constexpr, DEPTH: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr, BF16: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    start = tl.load(OFFSETS + i).to(tl.int32)
    end = tl.load(OFFSETS + i + 1).to(tl.int32)
    m = tl.arange(0, BLOCK_M)
    dk = tl.arange(0, BLOCK_D)
    valid_m = m < SLOTS
    valid_d = dk < DEPTH
    m64 = m[:, None].to(tl.int64)
    d64 = dk[None, :].to(tl.int64)
    grad_kb_off = ((i * SLOTS + m64) * HEADS + h) * DEPTH + d64
    kb_mask = valid_m[:, None] & valid_d[None, :]
    if start >= end:
        zeros = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        tl.store(DK + grad_kb_off, zeros, mask=kb_mask)
        tl.store(DV + grad_kb_off, zeros, mask=kb_mask)
        return
    k_off = i * SK0 + m64 * SK1 + h * DEPTH + d64
    v_off = i * SV0 + m64 * SV1 + h * DEPTH + d64
    k = tl.load(K + k_off, mask=kb_mask, other=0.0)
    v = tl.load(V + v_off, mask=kb_mask, other=0.0)
    dk_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    c_arange = tl.arange(0, BLOCK_C)
    for c_start in range(start, end, BLOCK_C):
        j = c_start + c_arange
        valid_c = j < end
        j64 = j[:, None].to(tl.int64)
        q_off = j64 * SQ0 + h * DEPTH + d64
        out_off = (j64 * HEADS + h) * DEPTH + d64
        q_mask = valid_c[:, None] & valid_d[None, :]
        q = tl.load(Q + q_off, mask=q_mask, other=0.0)
        o = tl.load(O + out_off, mask=q_mask, other=0.0)
        do = tl.load(DO + out_off, mask=q_mask, other=0.0)
        lse = tl.load(LSE + j.to(tl.int64) * HEADS + h, mask=valid_c, other=0.0)
        delta = tl.sum(do * o, axis=1)
        if BF16:
            score = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * SCALE
        else:
            score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        p = tl.where(valid_c[:, None] & valid_m[None, :], tl.exp(score - lse[:, None]), 0.0)
        dv_acc += tl.dot(tl.trans(p), do, input_precision="ieee")
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds, k, input_precision="ieee") * SCALE
        tl.store(DQ + out_off, dq, mask=q_mask)
        dk_acc += tl.dot(tl.trans(ds), q, input_precision="ieee")
    tl.store(DK + grad_kb_off, dk_acc * SCALE, mask=kb_mask)
    tl.store(DV + grad_kb_off, dv_acc, mask=kb_mask)


def _block_sizes(slots: int, depth: int) -> tuple[int, int, int]:
    if not (1 <= slots <= MAX_SLOTS) or not (1 <= depth <= MAX_DEPTH):
        raise ValueError(
            f"Triton router attention requires 1 <= slots <= {MAX_SLOTS} and "
            f"1 <= depth <= {MAX_DEPTH}, got slots={slots}, depth={depth}"
        )
    block_m = max(16, triton.next_power_of_2(slots))
    block_d = max(16, triton.next_power_of_2(depth))
    block_c = 64
    return block_m, block_c, block_d


def _launch_report_fwd(q_b: Tensor, k_x: Tensor, v_x: Tensor, offsets: Tensor,
                       save_lse: bool, split_rows: Tensor | None = None
                       ) -> tuple[Tensor, Tensor | None]:
    n, slots, heads, depth = q_b.shape
    c = k_x.shape[0]
    if c >= 2**31:
        raise ValueError("candidate count must fit signed int32")
    out = torch.empty((n, slots, heads, depth), dtype=torch.float32, device=q_b.device)
    if n == 0 or c == 0:
        out.zero_()
        lse = q_b.new_zeros((n, slots, heads)) if save_lse else None
        return out, lse
    q_b, sq0, sq1 = _prep_4d(q_b)
    k_x, sk0 = _prep_3d(k_x)
    v_x, sv0 = _prep_3d(v_x)
    lse = torch.empty((n, slots, heads), dtype=torch.float32, device=q_b.device) if save_lse else q_b
    block_m, block_c, block_d = _block_sizes(slots, depth)
    with torch.cuda.device(q_b.device):
        if split_rows is not None and not precision.current().amp_bf16:
            from train.history_candidate_report import split_report
            if split_report(q_b, k_x, v_x, offsets, split_rows, out, lse, save_lse):
                return out, lse if save_lse else None
        _report_fwd[(n, heads)](
            q_b, k_x, v_x, offsets, out, lse,
            n, c, sq0, sq1, sk0, sv0,
            SLOTS=slots, HEADS=heads, DEPTH=depth, SCALE=depth ** -0.5,
            BLOCK_M=block_m, BLOCK_C=block_c, BLOCK_D=block_d, BF16=precision.current().amp_bf16,
            SAVE_LSE=save_lse,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    return out, (lse if save_lse else None)


def _launch_feedback_fwd(q_x: Tensor, k_b: Tensor, v_b: Tensor, offsets: Tensor,
                         save_lse: bool, rows: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    n, slots, heads, depth = k_b.shape
    c = q_x.shape[0]
    if c >= 2**31:
        raise ValueError("candidate count must fit signed int32")
    out = torch.empty((c, heads, depth), dtype=torch.float32, device=q_x.device)
    if n == 0 or c == 0:
        out.zero_()
        lse = q_x.new_zeros((c, heads)) if save_lse else None
        return out, lse
    q_x, sq0 = _prep_3d(q_x)
    k_b, sk0, sk1 = _prep_4d(k_b)
    v_b, sv0, sv1 = _prep_4d(v_b)
    lse = torch.empty((c, heads), dtype=torch.float32, device=q_x.device) if save_lse else q_x
    block_m, block_c, block_d = _block_sizes(slots, depth)
    programs, warps = n, 4
    if rows is not None:
        if rows.device != q_x.device or rows.shape != (c,) or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("tiled feedback needs one decision index per candidate on the same device")
        if (slots, heads, depth) == (8, 8, 48) and c < 2**31 - 32:
            rows = rows.contiguous()
            block_c, warps = 16, 1
            programs += c // block_c
        else:
            rows = None
    with torch.cuda.device(q_x.device):
        _feedback_fwd[(programs, heads)](
            q_x, k_b, v_b, offsets, out, lse,
            n, c, sq0, sk0, sk1, sv0, sv1,
            SLOTS=slots, HEADS=heads, DEPTH=depth, SCALE=depth ** -0.5,
            BLOCK_M=block_m, BLOCK_C=block_c, BLOCK_D=block_d, BF16=precision.current().amp_bf16,
            SAVE_LSE=save_lse, ROWS=rows,
            num_warps=warps, num_stages=1, enable_fp_fusion=False,
        )
    return out, (lse if save_lse else None)


def _backward_rows(rows: Tensor | None, board: Tensor, candidates: Tensor) -> Tensor | None:
    if rows is None:
        return None
    c = candidates.shape[0]
    if rows.device != board.device or rows.shape != (c,) or rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("split backward needs one decision index per candidate on the same device")
    # Feedback holds two [heads, candidates, slots] arrays. Cap at 64 MiB.
    if board.shape[1:] != (8, 8, 48) or c > 131072:
        return None
    return rows.contiguous()


class _TritonReportAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_b: Tensor, k_x: Tensor, v_x: Tensor, offsets: Tensor,
                backward_rows: Tensor | None, split_rows: Tensor | None) -> Tensor:
        q_b, sq0, sq1 = _prep_4d(q_b)
        k_x, sk0 = _prep_3d(k_x)
        v_x, sv0 = _prep_3d(v_x)
        offsets = offsets.to(dtype=torch.int64).contiguous()
        out, lse = _launch_report_fwd(q_b, k_x, v_x, offsets, save_lse=True, split_rows=split_rows)
        assert lse is not None
        ctx.save_for_backward(q_b, k_x, v_x, out, lse, offsets,
                              _backward_rows(backward_rows, q_b, k_x))
        ctx.bf16 = precision.current().amp_bf16
        ctx.strides = (sq0, sq1, sk0, sv0)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        q_b, k_x, v_x, out, lse, offsets, rows = ctx.saved_tensors
        grads = _launch_report_bwd(q_b, k_x, v_x, out, lse, offsets, rows,
                                    grad_out, ctx.strides, ctx.bf16)
        return *grads, None, None, None


def _launch_report_bwd(q_b, k_x, v_x, out, lse, offsets, rows, grad_out, strides, bf16):
    sq0, sq1, sk0, sv0 = strides
    n, slots, heads, depth = q_b.shape
    c = k_x.shape[0]
    if n == 0 or c == 0:
        return torch.zeros_like(q_b), torch.zeros_like(k_x), torch.zeros_like(v_x)
    do = grad_out.contiguous()
    dq = torch.empty((n, slots, heads, depth), dtype=torch.float32, device=q_b.device)
    dk = torch.empty((c, heads, depth), dtype=torch.float32, device=k_x.device)
    dv = torch.empty((c, heads, depth), dtype=torch.float32, device=v_x.device)
    if rows is not None and not bf16:
        from train.history_candidate_partials import split_backward
        split_backward(q_b, k_x, v_x, out, do, lse, offsets, rows, dq, dk, dv, report=True)
        return dq, dk, dv
    block_m, block_c, block_d = _block_sizes(slots, depth)
    with torch.cuda.device(q_b.device):
        _report_bwd[(n, heads)](
            q_b, k_x, v_x, out, do, lse, offsets, dq, dk, dv,
            n, c, sq0, sq1, sk0, sv0,
            SLOTS=slots, HEADS=heads, DEPTH=depth, SCALE=depth ** -0.5,
            BLOCK_M=block_m, BLOCK_C=block_c, BLOCK_D=block_d, BF16=bf16,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    return dq, dk, dv


class _TritonFeedbackAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_x: Tensor, k_b: Tensor, v_b: Tensor, offsets: Tensor,
                rows: Tensor | None, backward_rows: Tensor | None) -> Tensor:
        q_x, sq0 = _prep_3d(q_x)
        k_b, sk0, sk1 = _prep_4d(k_b)
        v_b, sv0, sv1 = _prep_4d(v_b)
        offsets = offsets.to(dtype=torch.int64).contiguous()
        out, lse = _launch_feedback_fwd(q_x, k_b, v_b, offsets, save_lse=True, rows=rows)
        assert lse is not None
        ctx.save_for_backward(q_x, k_b, v_b, out, lse, offsets,
                              _backward_rows(backward_rows, k_b, q_x))
        ctx.bf16 = precision.current().amp_bf16
        ctx.strides = (sq0, sk0, sk1, sv0, sv1)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        q_x, k_b, v_b, out, lse, offsets, rows = ctx.saved_tensors
        grads = _launch_feedback_bwd(q_x, k_b, v_b, out, lse, offsets, rows,
                                    grad_out, ctx.strides, ctx.bf16)
        return *grads, None, None, None


def _launch_feedback_bwd(q_x, k_b, v_b, out, lse, offsets, rows, grad_out, strides, bf16):
    sq0, sk0, sk1, sv0, sv1 = strides
    n, slots, heads, depth = k_b.shape
    c = q_x.shape[0]
    if n == 0 or c == 0:
        return torch.zeros_like(q_x), torch.zeros_like(k_b), torch.zeros_like(v_b)
    do = grad_out.contiguous()
    dq = torch.empty((c, heads, depth), dtype=torch.float32, device=q_x.device)
    dk = torch.empty((n, slots, heads, depth), dtype=torch.float32, device=k_b.device)
    dv = torch.empty((n, slots, heads, depth), dtype=torch.float32, device=v_b.device)
    if rows is not None and not bf16:
        from train.history_candidate_partials import split_backward
        split_backward(q_x, k_b, v_b, out, do, lse, offsets, rows, dq, dk, dv, report=False)
        return dq, dk, dv
    block_m, block_c, block_d = _block_sizes(slots, depth)
    with torch.cuda.device(q_x.device):
        _feedback_bwd[(n, heads)](
            q_x, k_b, v_b, out, do, lse, offsets, dq, dk, dv,
            n, c, sq0, sk0, sk1, sv0, sv1,
            SLOTS=slots, HEADS=heads, DEPTH=depth, SCALE=depth ** -0.5,
            BLOCK_M=block_m, BLOCK_C=block_c, BLOCK_D=block_d, BF16=bf16,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    return dq, dk, dv


def triton_report_attention(q_b: Tensor, k_x: Tensor, v_x: Tensor, offsets: Tensor,
                            backward_rows: Tensor | None = None, *,
                            split_rows: Tensor | None = None) -> Tensor:
    """Fused FP32 report attention ``[n, M, H, d]`` from contiguous decision spans."""
    if torch.is_grad_enabled() and (q_b.requires_grad or k_x.requires_grad or v_x.requires_grad):
        return _TritonReportAttention.apply(q_b, k_x, v_x, offsets, backward_rows, split_rows)
    out, _ = _launch_report_fwd(
        q_b, k_x, v_x, offsets.to(dtype=torch.int64).contiguous(), save_lse=False, split_rows=split_rows,
    )
    return out


def triton_feedback_attention(q_x: Tensor, k_b: Tensor, v_b: Tensor, offsets: Tensor,
                              rows: Tensor | None = None,
                              backward_rows: Tensor | None = None) -> Tensor:
    """Fused FP32 feedback attention ``[c, H, d]`` from contiguous decision spans."""
    if torch.is_grad_enabled() and (q_x.requires_grad or k_b.requires_grad or v_b.requires_grad):
        return _TritonFeedbackAttention.apply(q_x, k_b, v_b, offsets, rows, backward_rows)
    out, _ = _launch_feedback_fwd(
        q_x, k_b, v_b, offsets.to(dtype=torch.int64).contiguous(), save_lse=False, rows=rows,
    )
    return out
