"""CUDA LayerNorm for the learner's narrow Q/K heads.

Split the two affine gradients over
independent row groups. For the selected shapes this follows the FP32 CUDA
reduction order in PyTorch 2.11 (layer_norm_kernel.cu). Each group consumes
runs of eight rows, then a balanced tree combines the 32 groups. Combining a
different set of rows per group can perturb small gradients before Adam.
The optional statistics and input gradient use four elements per lane and
the same butterfly as the aligned ATen path. All choices are independent.
"""
from __future__ import annotations

from importlib.util import find_spec

import torch
from torch import Tensor, nn


if find_spec("triton") is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _halves(x, rows: tl.constexpr, half: tl.constexpr):
        return tl.split(tl.permute(tl.reshape(x, (rows, 2, half)), (0, 2, 1)))

    @triton.jit
    def _merge_stats(mean, m2, count, R: tl.constexpr, HALF: tl.constexpr):
        # Pair distant lanes first. Widths 24 and 48 have an incomplete
        # upper half. Counting only active columns preserves the weights.
        ml, mh = _halves(mean, R, HALF)
        vl, vh = _halves(m2, R, HALF)
        cl, ch = _halves(count, R, HALF)
        total = cl + ch
        inv = tl.div_rn(tl.full((R, HALF), 1., tl.float32), total)
        delta = mh - ml
        low, high = cl * inv, ch * inv
        return tl.fma(high, mh, low * ml), tl.fma(delta * delta * ch, low, vl + vh), total

    @triton.jit(do_not_specialize=["N"])
    def _head_forward(X, W, B, Y, MEAN, INV, N, D: tl.constexpr, LANES: tl.constexpr,
                      R: tl.constexpr, EPS: tl.constexpr):
        r = tl.program_id(0) * R + tl.arange(0, R)
        c = tl.arange(0, LANES) * 4
        addr = r[:, None] * D + c[None, :]
        mask = (r[:, None] < N) & (c[None, :] < D)
        mean = tl.zeros((R, LANES), tl.float32)
        m2 = tl.zeros((R, LANES), tl.float32)
        count = tl.where(tl.broadcast_to(c[None, :], (R, LANES)) < D, 4., 0.)
        for j in tl.static_range(4):
            x = tl.load(X + addr + j, mask, 0.)
            delta = x - mean
            mean = tl.fma(delta, tl.full((R, LANES), 1. / (j + 1), tl.float32), mean)
            m2 = tl.fma(delta, x - mean, m2)
        if LANES == 16:
            m8, v8, c8 = _merge_stats(mean, m2, count, R, 8)
        if LANES == 8:
            m8, v8, c8 = mean, m2, count
        if LANES >= 8:
            m4, v4, c4 = _merge_stats(m8, v8, c8, R, 4)
        else:
            m4, v4, c4 = mean, m2, count
        m2x, v2, c2 = _merge_stats(m4, v4, c4, R, 2)
        mu, ss, size = _merge_stats(m2x, v2, c2, R, 1)
        inv = tl.rsqrt(tl.div_rn(ss, size) + EPS)
        tl.store(MEAN + r, tl.reshape(mu, (R,)), r < N)
        tl.store(INV + r, tl.reshape(inv, (R,)), r < N)
        for j in tl.static_range(4):
            x = tl.load(X + addr + j, mask, 0.)
            g = tl.load(W + c + j, c < D, 0.)[None, :]
            b = tl.load(B + c + j, c < D, 0.)[None, :]
            tl.store(Y + addr + j, tl.fma(g, (x - mu) * inv, b), mask)

    @triton.jit
    def _sum_lanes(a, R: tl.constexpr, LANES: tl.constexpr):
        # Pair distant lanes first. Zero lanes above LANES add no terms.
        if LANES == 16:
            x, y = _halves(a, R, 8)
            v = x + y
        if LANES == 8:
            v = a
        if LANES >= 8:
            p, q = _halves(v, R, 4)
            terms = p + q
        else:
            terms = a
        e, f = _halves(terms, R, 2)
        s, t = tl.split(e + f)
        return s + t

    @triton.jit(do_not_specialize=["N"])
    def _input_grad(X, DY, W, MEAN, INV, DX, N, D: tl.constexpr, LANES: tl.constexpr,
                    R: tl.constexpr):
        r = tl.program_id(0) * R + tl.arange(0, R)
        c = tl.arange(0, LANES) * 4
        addr = r[:, None] * D + c[None, :]
        valid = (r[:, None] < N) & (c[None, :] < D)
        mean = tl.load(MEAN + r, r < N, 0.)[:, None]
        inv = tl.load(INV + r, r < N, 0.)[:, None]
        a = tl.zeros((R, LANES), tl.float32)
        b = tl.zeros((R, LANES), tl.float32)
        for j in tl.static_range(4):
            g = tl.load(W + c + j, c < D, 0.)[None, :]
            delta = tl.load(X + addr + j, valid, 0.) - mean
            dy = tl.load(DY + addr + j, valid, 0.)
            h = dy * g
            a += h
            b = tl.fma(h * delta, inv, b)
        alpha = _sum_lanes(a, R, LANES)[:, None]
        beta = _sum_lanes(b, R, LANES)[:, None]
        for j in tl.static_range(4):
            g = tl.load(W + c + j, c < D, 0.)[None, :]
            delta = tl.load(X + addr + j, valid, 0.) - mean
            dy = tl.load(DY + addr + j, valid, 0.)
            y = tl.fma(D * g, dy, -(delta * inv) * beta)
            tl.store(DX + addr + j, (y - alpha) * ((1. / D) * inv), valid)

    @triton.jit(do_not_specialize=["rows"])
    def _partials(X, DY, MEAN, INV, PART, rows, D: tl.constexpr):
        group = tl.program_id(0)
        col = tl.program_id(1) * 32 + tl.arange(0, 32)
        scale = tl.full((32,), 0., tl.float32)
        bias = tl.full((32,), 0., tl.float32)
        # Unroll four disjoint loads per chain. The accumulator still sees
        # each product at its original point in the sequence.
        for base in range(0, rows, 1024):
            for tile in tl.static_range(4):
                for pos in tl.static_range(8):
                    row = base + 256 * tile + group * 8 + pos
                    valid = (row < rows) & (col < D)
                    x = tl.load(X + row * D + col, valid, 0.)
                    dy = tl.load(DY + row * D + col, valid, 0.)
                    mean = tl.load(MEAN + row, row < rows, 0.)
                    inv = tl.load(INV + row, row < rows, 0.)
                    scale = tl.fma(dy * (x - mean), inv, scale)
                    bias += dy
        tl.store(PART + group * D + col, scale, col < D)
        tl.store(PART + (32 + group) * D + col, bias, col < D)

    @triton.jit
    def _combine(x, half: tl.constexpr):
        lo, hi = tl.split(tl.permute(tl.reshape(x, (2, half, 32)), (1, 2, 0)))
        return lo + hi

    @triton.jit
    def _reduce(PART, OUT, D: tl.constexpr):
        col = tl.program_id(0) * 32 + tl.arange(0, 32)
        row = tl.program_id(1) * 32 + tl.arange(0, 32)
        x = tl.load(PART + row[:, None] * D + col[None, :], col[None, :] < D, 0.)
        # Pair lanes 16 apart first, down to adjacent lanes last.
        x16 = _combine(x, 16)
        x8 = _combine(x16, 8)
        x4 = _combine(x8, 4)
        x2 = _combine(x4, 2)
        result = tl.reshape(_combine(x2, 1), (32,))
        tl.store(OUT + tl.program_id(1) * D + col, result, col < D)
else:
    triton = None


class _ParallelNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor, eps: float,
                affine: bool, input_grad: bool, stats: bool) -> Tensor:
        if stats:
            # Retain the packed input used in forward so a QKV view only
            # needs to be packed once across forward and backward.
            x = x.contiguous()
        if stats and all(t.data_ptr() % 16 == 0 for t in (x, weight, bias)):
            depth = weight.numel()
            rows = x.numel() // depth
            out = torch.empty_like(x)
            mean = x.new_empty((*x.shape[:-1], 1))
            inv = torch.empty_like(mean)
            with torch.cuda.device(x.device):
                _head_forward[(triton.cdiv(rows, 16),)](
                    x, weight, bias, out, mean, inv, rows, depth,
                    triton.next_power_of_2(depth // 4), 16, eps,
                    num_warps=4, num_stages=1, enable_fp_fusion=False)
        else:
            out, mean, inv = torch.native_layer_norm(x, weight.shape, weight, bias, eps)
        ctx.affine = affine
        ctx.input_grad = input_grad
        ctx.save_for_backward(x, weight, bias, mean, inv)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor):
        x, weight, bias, mean, inv = ctx.saved_tensors
        x = x.contiguous()
        dy = grad.contiguous()
        depth = weight.numel()
        rows = x.numel() // depth
        use_input = ctx.input_grad and all(t.data_ptr() % 16 == 0 for t in (dy, x, weight))
        if not (use_input and ctx.affine):
            dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
                dy, x, weight.shape, mean, inv, weight, bias,
                (not use_input, not ctx.affine, not ctx.affine))
        if use_input:
            dx = torch.empty_like(x)
            with torch.cuda.device(x.device):
                _input_grad[(triton.cdiv(rows, 16),)](
                    x, dy, weight, mean, inv, dx, rows, depth, triton.next_power_of_2(depth // 4),
                    16, num_warps=4, num_stages=1, enable_fp_fusion=False)
        if not ctx.affine:
            return dx, dw, db, None, None, None, None
        groups = triton.cdiv(depth, 32)
        partial = x.new_empty((64, depth))
        result = x.new_empty((2, depth))
        with torch.cuda.device(x.device):
            _partials[(32, groups)](x, dy, mean, inv, partial, x.numel() // depth, depth,
                                    num_warps=1, num_stages=1, enable_fp_fusion=False)
            _reduce[(groups, 2)](partial, result, depth, num_warps=1, enable_fp_fusion=False)
        return dx, result[0], result[1], None, None, None, None


def head_norm(norm: nn.LayerNorm, x: Tensor, *, affine: bool = True, input_grad: bool = False,
              stats: bool = False) -> Tensor:
    """The short, wide, inference and non-FP32 paths keep the original layer."""
    if (not torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float32
            or any(t is None or t.dtype != torch.float32 or not t.is_contiguous()
                   for t in (norm.weight, norm.bias)) or norm.normalized_shape != (x.shape[-1],)
            or x.shape[-1] not in (16, 24, 32, 48)
            or not 8192 <= x.numel() // x.shape[-1] <= 2**22):
        return norm(x)
    affine = affine and x.numel() // x.shape[-1] <= 65536
    if not (affine or input_grad or stats):
        return norm(x)
    return _ParallelNorm.apply(x, norm.weight, norm.bias, norm.eps, affine, input_grad, stats)


def enable_parallel_norm(device: torch.device, *models: nn.Module, affine: bool = True,
                         input_grad: bool = False, stats: bool = False) -> None:
    """Opt the training modules in before any CUDA graph is captured."""
    from train.history_candidate_router import CandidateBoardRound
    from train.history_rank_encoder import RankFieldLayer

    if device.type != "cuda" or torch.version.hip or triton is None:
        raise ValueError("parallel LayerNorm requires NVIDIA CUDA and Triton")
    for model in models:
        for layer in model.modules():
            if isinstance(layer, (CandidateBoardRound, RankFieldLayer)):
                layer.parallel_head_norm = affine
                layer.fast_head_grad = input_grad
                layer.fast_head_stats = stats
