"""IEEE FP32 BeliefGrid attention with deterministic, context-owned KV gradients."""
from __future__ import annotations

from importlib.util import find_spec

import torch
from torch import Tensor

if find_spec("triton") is not None:
    import triton
    import triton.language as tl
else:
    triton = None

MAX_DEPTH = 128
BLOCK_Q = 16
BLOCK_S = 16


def require_grid_triton(device: torch.device, dtype: torch.dtype) -> None:
    if device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("Triton grid attention requires NVIDIA CUDA")
    if dtype != torch.float32:
        raise ValueError("Triton grid attention requires FP32")
    if triton is None:
        raise RuntimeError("Triton grid attention requires Triton")


# Keep the module importable for validation and CPU-only callers.
if triton is not None:
    @triton.jit
    def _load_kv(K, V, c, s, d, valid, KS0, VS0, D: tl.constexpr,
                 KS: tl.constexpr, VS: tl.constexpr):
        mask = valid[:, None] & (d[None, :] < D)
        ko = c * KS0 + s[:, None].to(tl.int64) * KS[0] + d[None, :] * KS[1]
        vo = c * VS0 + s[:, None].to(tl.int64) * VS[0] + d[None, :] * VS[1]
        return tl.load(K + ko, mask, 0.), tl.load(V + vo, mask, 0.)


    @triton.jit
    def _relative(POS, c, s, seat, valid, PS0, PS1: tl.constexpr):
        pos = tl.load(POS + c * PS0 + s.to(tl.int64) * PS1, valid, 0).to(tl.int32)
        return (pos - 1 - seat) & 3


    @triton.jit
    def _init_mask(r, s, relative):
        return (s[None, :] == 0) | (r[:, None] >= 4) | (r[:, None] == relative[None, :])


    @triton.jit(do_not_specialize=["S", "KS0", "VS0", "PS0"])
    def _grid_fwd(
        Q, K, V, POS, MATCH, PREFIX, SEAT, OUT, LSE, S, KS0, VS0, PS0,
        D: tl.constexpr, SCALE: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
        PS1: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr,
        REVIEW: tl.constexpr, SAVE_LSE: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        c = tl.load(MATCH + n).to(tl.int64)
        end = tl.minimum(tl.load(PREFIX + n).to(tl.int32) + 1, S)
        seat = tl.load(SEAT + n).to(tl.int32)
        r = tl.arange(0, BQ)
        d = tl.arange(0, BD)
        q_mask = (r[:, None] < 8) & (d[None, :] < D)
        q_row = n * 8 + r
        q = tl.load(Q + q_row[:, None] * D + d[None, :], q_mask, 0.)
        maximum = tl.full((BQ,), float("-inf"), tl.float32)
        denom = tl.zeros((BQ,), tl.float32)
        acc = tl.zeros((BQ, BD), tl.float32)
        for start in range(0, end, BS):
            s = start + tl.arange(0, BS)
            valid = s < end
            relative = _relative(POS, c, s, seat, valid, PS0, PS1)
            if REVIEW:
                owner = tl.program_id(1)
                visible = valid & ((s == 0) | (relative == owner))
            else:
                visible = valid
            k, v = _load_kv(K, V, c, s, d, visible, KS0, VS0, D, KS, VS)
            score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            allowed = (r[:, None] < 8) & visible[None, :]
            if not REVIEW:
                allowed = allowed & _init_mask(r, s, relative)
            score = tl.where(allowed, score, float("-inf"))
            next_max = tl.maximum(maximum, tl.max(score, 1))
            # BOS initializes every real row. Keep padded rows finite in the recurrence.
            m = tl.where(next_max == float("-inf"), 0., next_max)
            correction = tl.exp(maximum - m)
            prob = tl.exp(score - m[:, None])
            acc = acc * correction[:, None] + tl.dot(prob, v, input_precision="ieee")
            denom = denom * correction + tl.sum(prob, 1)
            maximum = next_max
        denom = tl.where(denom > 0., denom, 1.)
        if REVIEW:
            out_row = q_row * 4 + tl.program_id(1)
        else:
            out_row = q_row
        tl.store(OUT + out_row[:, None] * D + d[None, :], acc / denom[:, None], q_mask)
        if SAVE_LSE:
            tl.store(LSE + out_row, maximum + tl.log(denom), r < 8)


    @triton.jit
    def _tile_bwd(DO, LSE, DELTA, q_row, q, k, v, r, s, d, relative, valid,
                  START, D: tl.constexpr, SCALE: tl.constexpr, REVIEW: tl.constexpr,
                  NEED_DV: tl.constexpr):
        score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        allowed = (r[:, None] < 8) & valid[None, :]
        q_mask = (r[:, None] < 8) & (d[None, :] < D)
        if REVIEW:
            # Non-BOS columns load only the gradient and normalization of their seat.
            owner = tl.where(s == 0, 0, relative)
            row = q_row[:, None] * 4 + owner[None, :]
            lse = tl.load(LSE + row, allowed, 0.)
            delta = tl.load(DELTA + row, allowed, 0.)
            do = tl.load(DO + row[:, :, None] * D + d[None, None, :],
                         allowed[:, :, None] & (d[None, None, :] < D), 0.)
            prob = tl.exp(tl.where(allowed, score - lse, float("-inf")))
            dp = tl.sum(do * v[None, :, :], 2)
            ds = prob * (dp - delta)
            if NEED_DV:
                dv = tl.sum(prob[:, :, None] * do, 0)
            else:
                dv = tl.full(v.shape, 0., tl.float32)

            # The other three BOS contributions share the same K/V and score.
            if START == 0:
                extra = tl.arange(0, 4)
                extra_row = q_row[:, None] * 4 + extra[None, :]
                mask = (r[:, None] < 8) & (extra[None, :] > 0)
                extra_do = tl.load(DO + extra_row[:, :, None] * D + d[None, None, :],
                                   mask[:, :, None] & (d[None, None, :] < D), 0.)
                extra_lse = tl.load(LSE + extra_row, mask, 0.)
                extra_delta = tl.load(DELTA + extra_row, mask, 0.)
                bos_score = tl.sum(tl.where(s[None, :] == 0, score, 0.), 1)
                bos_value = tl.sum(tl.where(s[:, None] == 0, v, 0.), 0)
                extra_p = tl.exp(tl.where(mask, bos_score[:, None] - extra_lse, float("-inf")))
                extra_dp = tl.sum(extra_do * bos_value[None, None, :], 2)
                extra_ds = tl.sum(extra_p * (extra_dp - extra_delta), 1)
                ds += tl.where(s[None, :] == 0, extra_ds[:, None], 0.)
                if NEED_DV:
                    extra_dv = tl.sum(tl.sum(extra_p[:, :, None] * extra_do, 1), 0)
                    dv += tl.where(s[:, None] == 0, extra_dv[None, :], 0.)
        else:
            allowed = allowed & _init_mask(r, s, relative)
            lse = tl.load(LSE + q_row, r < 8, 0.)
            delta = tl.load(DELTA + q_row, r < 8, 0.)
            do = tl.load(DO + q_row[:, None] * D + d[None, :], q_mask, 0.)
            prob = tl.exp(tl.where(allowed, score - lse[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = prob * (dp - delta[:, None])
            if NEED_DV:
                dv = tl.dot(tl.trans(prob), do, input_precision="ieee")
            else:
                dv = tl.full(v.shape, 0., tl.float32)
        return ds, dv


    @triton.jit(do_not_specialize=["S", "KS0", "VS0", "PS0"])
    def _grid_dq(
        Q, K, V, POS, MATCH, PREFIX, SEAT, DO, LSE, DELTA, DQ, S, KS0, VS0, PS0,
        D: tl.constexpr, SCALE: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
        PS1: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr,
        REVIEW: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        c = tl.load(MATCH + n).to(tl.int64)
        end = tl.minimum(tl.load(PREFIX + n).to(tl.int32) + 1, S)
        seat = tl.load(SEAT + n).to(tl.int32)
        r = tl.arange(0, BQ)
        d = tl.arange(0, BD)
        q_row = n * 8 + r
        q_off = q_row[:, None] * D + d[None, :]
        q_mask = (r[:, None] < 8) & (d[None, :] < D)
        q = tl.load(Q + q_off, q_mask, 0.)
        dq = tl.zeros((BQ, BD), tl.float32)
        for start in range(0, end, BS):
            s = start + tl.arange(0, BS)
            valid = s < end
            k, v = _load_kv(K, V, c, s, d, valid, KS0, VS0, D, KS, VS)
            relative = _relative(POS, c, s, seat, valid, PS0, PS1)
            ds, _ = _tile_bwd(DO, LSE, DELTA, q_row, q, k, v, r, s, d, relative, valid,
                              start, D, SCALE, REVIEW, False)
            dq += tl.dot(ds, k, input_precision="ieee")
        tl.store(DQ + q_off, dq * SCALE, q_mask)


    @triton.jit(do_not_specialize=["S", "KS0", "VS0", "PS0"])
    def _grid_dkv(
        Q, K, V, POS, PREFIX, SEAT, OFFSETS, DECISIONS, DO, LSE, DELTA, DK, DV, S,
        KS0, VS0, PS0,
        D: tl.constexpr, SCALE: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
        PS1: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr,
        REVIEW: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        start = tl.program_id(1) * BS
        s = start + tl.arange(0, BS)
        r = tl.arange(0, BQ)
        d = tl.arange(0, BD)
        valid = s < S
        k, v = _load_kv(K, V, c, s, d, valid, KS0, VS0, D, KS, VS)
        first = tl.load(OFFSETS + c).to(tl.int32)
        last = tl.load(OFFSETS + c + 1).to(tl.int32)
        dk = tl.zeros((BS, BD), tl.float32)
        dv = tl.zeros((BS, BD), tl.float32)
        q_mask = (r[:, None] < 8) & (d[None, :] < D)
        for i in range(first, last):
            n = tl.load(DECISIONS + i).to(tl.int64)
            prefix = tl.load(PREFIX + n).to(tl.int32)
            if prefix >= start:
                seat = tl.load(SEAT + n).to(tl.int32)
                visible = valid & (s <= prefix)
                relative = _relative(POS, c, s, seat, visible, PS0, PS1)
                q_row = n * 8 + r
                q = tl.load(Q + q_row[:, None] * D + d[None, :], q_mask, 0.)
                ds, dv_tile = _tile_bwd(
                    DO, LSE, DELTA, q_row, q, k, tl.where(visible[:, None], v, 0.),
                    r, s, d, relative, visible, start, D, SCALE, REVIEW, True,
                )
                dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
                dv += dv_tile
        off = (c * S + s[:, None].to(tl.int64)) * D + d[None, :]
        mask = valid[:, None] & (d[None, :] < D)
        tl.store(DK + off, dk * SCALE, mask)
        tl.store(DV + off, dv, mask)


def _launch_options(keys: Tensor, values: Tensor, positions: Tensor, review: bool) -> dict:
    depth = keys.size(-1)
    return dict(D=depth, SCALE=depth ** -0.5, KS0=keys.stride(0), VS0=values.stride(0),
                PS0=positions.stride(0), KS=keys.stride()[1:], VS=values.stride()[1:],
                PS1=positions.stride(1), BQ=BLOCK_Q, BS=BLOCK_S,
                BD=max(16, triton.next_power_of_2(depth)), REVIEW=review,
                num_warps=8 if review and depth > 64 else 4, num_stages=1,
                enable_fp_fusion=False)


def _dkv_warps(device: torch.device, requested: int) -> int:
    # Triton 3.6 uses 80 KiB for wide review dK/dV with eight warps, 48 KiB with four.
    # Only this backward kernel exceeds the T4's 64 KiB limit.
    if requested != 8:
        return requested
    limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    return 4 if limit < 80 * 1024 else 8


def _forward(q, k, v, pos, match, prefix, seat, review, save_lse):
    shape = (*q.shape[:2], 4, q.size(-1)) if review else q.shape
    out = q.new_empty(shape)
    lse = q.new_empty(shape[:-1]) if save_lse else None
    if len(q):
        options = _launch_options(k, v, pos, review)
        with torch.cuda.device(q.device):
            _grid_fwd[(len(q), 4) if review else (len(q),)](
                q, k, v, pos, match, prefix, seat, out, lse if save_lse else out,
                k.size(1), SAVE_LSE=save_lse, **options,
            )
    return out, lse


def _save_forward(ctx, q, k, v, pos, match, prefix, seat, offsets, decisions, *, review):
    out, lse = _forward(q, k, v, pos, match, prefix, seat, review, save_lse=True)
    ctx.save_for_backward(q, k, v, pos, match, prefix, seat, offsets, decisions, out, lse)
    ctx.review = review
    return out


class _GridAttention(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        q, k, v, pos, match, prefix, seat, offsets, decisions, out, lse = ctx.saved_tensors
        if not len(q):
            return torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v), *(None,) * 6
        do = grad.contiguous()
        delta = (out * do).sum(-1)
        dq, dk, dv = torch.empty_like(q), k.new_empty(k.shape), v.new_empty(v.shape)
        size = k.size(1)
        options = _launch_options(k, v, pos, ctx.review)
        with torch.cuda.device(q.device):
            _grid_dq[(len(q),)](q, k, v, pos, match, prefix, seat, do, lse, delta, dq,
                                 size, **options)
            options["num_warps"] = _dkv_warps(q.device, options["num_warps"])
            _grid_dkv[(len(k), triton.cdiv(size, BLOCK_S))](
                q, k, v, pos, prefix, seat, offsets, decisions, do, lse, delta, dk, dv, size,
                **options,
            )
        return dq, dk, dv, *(None,) * 6


class _GridInitAttention(_GridAttention):
    @staticmethod
    def forward(ctx, q, k, v, pos, match, prefix, seat, offsets, decisions):
        return _save_forward(ctx, q, k, v, pos, match, prefix, seat, offsets, decisions,
                             review=False)


class _GridReviewAttention(_GridAttention):
    @staticmethod
    def forward(ctx, q, k, v, pos, match, prefix, seat, offsets, decisions):
        return _save_forward(ctx, q, k, v, pos, match, prefix, seat, offsets, decisions,
                             review=True)


def _attend(q, k, v, pos, match, prefix, seat, offsets, decisions, *, review):
    require_grid_triton(q.device, q.dtype)
    if any(t.device != q.device for t in (k, v, pos, match, prefix, seat, offsets, decisions)):
        raise ValueError("Triton grid attention inputs must share a CUDA device")
    if k.dtype != torch.float32 or v.dtype != torch.float32:
        raise ValueError("Triton grid attention requires FP32 keys and values")
    if (q.ndim != 3 or q.size(1) != 8 or k.ndim != 3 or k.shape != v.shape
            or q.size(-1) != k.size(-1) or not 1 <= k.size(-1) <= MAX_DEPTH
            or not 1 <= k.size(1) < 2**31 or not 0 <= len(q) < 2**31
            or (len(q) and not len(k)) or pos.shape != k.shape[:2]):
        raise ValueError("Invalid Triton grid attention shapes")
    vectors = (match, prefix, seat, offsets, decisions)
    if (pos.dtype not in (torch.int32, torch.int64)
            or any(t.dtype not in (torch.int32, torch.int64) for t in vectors)
            or any(t.shape != (len(q),) for t in (match, prefix, seat, decisions))
            or offsets.shape != (len(k) + 1,)):
        raise ValueError("Invalid Triton grid attention metadata")
    q = q.contiguous()
    match, prefix, seat = (t.contiguous() for t in (match, prefix, seat))
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        op = _GridReviewAttention if review else _GridInitAttention
        return op.apply(q, k, v, pos, match, prefix, seat, offsets.contiguous(), decisions.contiguous())
    out, _ = _forward(q, k, v, pos, match, prefix, seat, review, save_lse=False)
    return out


def triton_grid_init_attend(queries: Tensor, keys: Tensor, values: Tensor, positions: Tensor,
                            match: Tensor, prefix: Tensor, seat: Tensor, ctx_offsets: Tensor,
                            ctx_dec_idx: Tensor) -> Tensor:
    """Eight readers over compact public contexts, returning ``[N, 8, D]``."""
    return _attend(queries, keys, values, positions, match, prefix, seat, ctx_offsets,
                   ctx_dec_idx, review=False)


def triton_grid_review_attend(queries: Tensor, keys: Tensor, values: Tensor, positions: Tensor,
                              match: Tensor, prefix: Tensor, seat: Tensor, ctx_offsets: Tensor,
                              ctx_dec_idx: Tensor) -> Tensor:
    """Eight advisors with four seat readouts, returning ``[N, 8, 4, D]``."""
    return _attend(queries, keys, values, positions, match, prefix, seat, ctx_offsets,
                   ctx_dec_idx, review=True)
