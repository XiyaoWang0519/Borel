"""Ordered FP32 products for the learner's 16-rank and eight-slot attention.

Keep PyTorch softmax, scale, bias and their derivatives. Only the two matrix
products and their four input gradients use these kernels. V is a view of
the original QKV projection. The output is written in token-major order.
The product order matches the deployment stack for the checked shapes.
"""
from __future__ import annotations

from importlib.util import find_spec

import torch
from torch import Tensor, nn

if find_spec("triton") is not None:
    import triton
    import triton.language as tl


    @triton.jit
    def _apply(A, X, Y, L: tl.constexpr, D: tl.constexpr, STEP: tl.constexpr,
               TRANS: tl.constexpr, C: tl.constexpr, DQ: tl.constexpr):
        # One program per decision and head. Forward consumes V interleaved
        # with Q,K, backward consumes dense head vectors.
        p = tl.program_id(0)
        b, h = p // 8, p % 8
        i = tl.arange(0, L)
        j = tl.arange(0, C)
        src = (b * L * 8 * STEP + h) * D
        dst = (b * L * 8 + h) * D
        groups: tl.constexpr = 2 if STEP == 3 else 1
        chunk: tl.constexpr = L // groups
        out = tl.full((L, C), 0., tl.float32)
        for g in tl.static_range(groups):
            acc = tl.full((L, C), 0., tl.float32)
            for k in tl.static_range(g * chunk, (g + 1) * chunk):
                if TRANS:
                    a = tl.load(A + p * L * L + i + k * L)
                else:
                    a = tl.load(A + p * L * L + i * L + k)
                x = tl.load(X + src + k * (8 * D * STEP) + j, j < D, 0.)
                if DQ:
                    # dQ rounds each product before the serial addition.
                    acc = acc + a[:, None] * x[None, :]
                else:
                    acc = tl.fma(tl.broadcast_to(a[:, None], (L, C)),
                                 tl.broadcast_to(x[None, :], (L, C)), acc)
            out = out + acc
        tl.store(Y + dst + i[:, None] * (8 * D) + j[None, :], out, j[None, :] < D)


    @triton.jit
    def _pair(X, Z, S, L: tl.constexpr, D: tl.constexpr, STEP: tl.constexpr):
        p = tl.program_id(0)
        b, h = p // 8, p % 8
        i = tl.arange(0, L)
        j = tl.arange(0, L)
        x0 = (b * L * 8 + h) * D
        z0 = (b * L * 8 * STEP + h) * D
        out = tl.full((L, L), 0., tl.float32)
        # QK uses two contiguous halves. dAttention uses sixteen interleaved
        # partial sums added left to right, including the 24-wide tail.
        groups: tl.constexpr = 16 if STEP == 3 else 2
        for g in tl.static_range(groups):
            acc = tl.full((L, L), 0., tl.float32)
            for t in tl.static_range((D + groups - 1) // groups):
                if STEP == 1 or g + t * 16 < D:
                    k = g + t * 16 if STEP == 3 else g * (D // 2) + t
                    x = tl.load(X + x0 + i * (8 * D) + k)
                    z = tl.load(Z + z0 + j * (8 * D * STEP) + k)
                    acc = tl.fma(tl.broadcast_to(x[:, None], (L, L)),
                                 tl.broadcast_to(z[None, :], (L, L)), acc)
            out = out + acc
        tl.store(S + p * L * L + i[:, None] * L + j[None, :], out)
else:
    triton = None


def _weighted(a: Tensor, x: Tensor, *, step: int, transpose: bool = False) -> Tensor:
    n, length, _, d = x.shape
    y = x.new_empty(x.shape)
    with torch.cuda.device(x.device):
        _apply[(8 * n,)](a, x, y, length, d, step, transpose, triton.next_power_of_2(d),
                         step == 1 and not transpose, num_warps=1, num_stages=1,
                         enable_fp_fusion=False)
    return y


def _scores(q: Tensor, k: Tensor, *, step: int) -> Tensor:
    n, length, heads, d = q.shape
    y = q.new_empty((n, heads, length, length))
    with torch.cuda.device(q.device):
        _pair[(8 * n,)](q, k, y, length, d, step, num_warps=1, num_stages=1,
                        enable_fp_fusion=False)
    return y


class _QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor) -> Tensor:
        ctx.save_for_backward(q, k)
        return _scores(q, k, step=1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        q, k = ctx.saved_tensors
        g = grad.contiguous()
        return _weighted(g, k, step=1), _weighted(g, q, step=1, transpose=True)


class _Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, v: Tensor) -> Tensor:
        ctx.save_for_backward(a, v)
        return _weighted(a, v, step=3)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        a, v = ctx.saved_tensors
        g = grad.contiguous()
        return _scores(g, v, step=3), _weighted(a, g, step=1, transpose=True)


def small_attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None) -> Tensor | None:
    """Accept token-major inputs from the live rank or board layers only."""
    if not torch.is_grad_enabled() or not q.is_cuda or q.ndim != 4:
        return None
    n, size, heads, d = q.shape
    if (heads != 8 or (size, d) not in ((16, 24), (16, 32), (8, 48))
            or not 128 <= n <= 512
            or k.shape != q.shape or v.shape != q.shape
            or not q.is_contiguous() or not k.is_contiguous()
            or v.stride() != (size * 3 * 8 * d, 3 * 8 * d, d, 1)
            or any(t.device != q.device or t.dtype != torch.float32 for t in (q, k, v))
            or (bias is not None and (bias.device != q.device or bias.dtype != torch.float32
                                      or bias.shape != (n, heads, size, size)))):
        return None
    scores = _QK.apply(q, k) * (d ** -0.5)
    if bias is not None:
        scores = scores + bias
    p = torch.softmax(scores, dim=-1)
    return _Value.apply(p, v).reshape(n, size, heads * d)


def enable_small_attention(device: torch.device, *models: nn.Module) -> None:
    """Install only on the verified FP32 stack. No parameters or buffers change."""
    from train.history_candidate_router import CandidateBoardRound
    from train.history_rank_encoder import RankFieldLayer

    if (device.type != "cuda" or triton is None or triton.__version__ != "3.6.0"
            or torch.__version__ != "2.11.0+cu128"
            or torch.cuda.get_device_name(device) not in ("NVIDIA L40S", "NVIDIA L4")):
        raise ValueError("learner_small_attention requires L40S or L4 with PyTorch 2.11.0+cu128 "
                         "and Triton 3.6.0")
    for model in models:
        for layer in model.modules():
            if isinstance(layer, (CandidateBoardRound, RankFieldLayer)):
                layer.small_attention = True
