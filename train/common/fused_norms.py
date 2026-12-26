"""FP32 row LayerNorm. Optional residual has a second, unnormalized consumer."""
import torch
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

WIDTHS = (128, 192, 256, 384, 512)

if triton is not None:
    @triton.jit
    def _forward(X, R, S, W, B, Y, Mean, Inv, EPS: tl.constexpr,
                 D: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        idx = row * D + col
        valid = col < D
        x = tl.load(X + idx, valid, 0.)
        if ADD:
            x += tl.load(R + idx, valid, 0.)
            tl.store(S + idx, x, valid)
        mean = tl.sum(x, 0) / D
        z = tl.where(valid, x - mean, 0.)
        inv = tl.rsqrt(tl.sum(z * z, 0) / D + EPS)
        w = tl.load(W + col, valid, 0.)
        b = tl.load(B + col, valid, 0.)
        tl.store(Y + idx, z * inv * w + b, valid)
        tl.store(Mean + row, mean)
        tl.store(Inv + row, inv)

    @triton.jit
    def _backward(X, W, Mean, Inv, DY, DS, DX, Partial, N,
                  D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr, ADD: tl.constexpr):
        group = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        row = group * ROWS + tl.arange(0, ROWS)
        idx = row[:, None] * D + col[None, :]
        valid = (row[:, None] < N) & (col[None, :] < D)
        mean = tl.load(Mean + row, row < N, 0.)
        inv = tl.load(Inv + row, row < N, 0.)
        x = tl.load(X + idx, valid, 0.)
        z = tl.where(valid, (x - mean[:, None]) * inv[:, None], 0.)
        dy = tl.load(DY + idx, valid, 0.)
        g = dy * tl.load(W + col, col < D, 0.)[None, :]
        a = tl.sum(g, 1) / D
        b = tl.sum(g * z, 1) / D
        dx = (g - a[:, None] - z * b[:, None]) * inv[:, None]
        if ADD:
            dx += tl.load(DS + idx, valid, 0.)
        tl.store(DX + idx, dx, valid)
        offset = group * (2 * D) + col
        tl.store(Partial + offset, tl.sum(dy * z, 0), col < D)
        tl.store(Partial + offset + D, tl.sum(dy, 0), col < D)

    @triton.jit
    def _reduce(P, Out, N, WIDTH: tl.constexpr):
        col = tl.program_id(0) * 16 + tl.arange(0, 16)
        acc = tl.full((64, 16), 0., tl.float32)
        for start in range(0, N, 64):
            row = start + tl.arange(0, 64)
            acc += tl.load(P + row[:, None] * WIDTH + col[None, :], row[:, None] < N, 0.)
        tl.store(Out + col, tl.sum(acc, 0))


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, bias, eps):
        d = x.size(-1)
        n = x.numel() // d
        y = torch.empty_like(x)
        s = torch.empty_like(x) if residual is not None else x
        mean = x.new_empty(n)
        inv = x.new_empty(n)
        with torch.cuda.device(x.device):
            _forward[(n,)](x, residual, s, weight, bias, y, mean, inv, eps, d,
                           triton.next_power_of_2(d), residual is not None, num_warps=2)
        ctx.save_for_backward(s, weight, mean, inv)
        ctx.set_materialize_grads(False)
        ctx.add = residual is not None
        return y, s if ctx.add else None

    @staticmethod
    def backward(ctx, dy, ds):
        if dy is None:
            return ds, ds, None, None, None
        x, weight, mean, inv = ctx.saved_tensors
        d, n = weight.numel(), mean.numel()
        rows = 16
        groups = triton.cdiv(n, rows)
        dx = torch.empty_like(x)
        partial = x.new_empty(groups, 2 * d)
        affine = x.new_empty(2 * d)
        with torch.cuda.device(x.device):
            _backward[(groups,)](x, weight, mean, inv, dy.contiguous(),
                                 None if ds is None else ds.contiguous(), dx, partial, n,
                                 d, triton.next_power_of_2(d), rows, ds is not None)
            _reduce[(2 * d // 16,)](partial, affine, groups, 2 * d)
        dw, db = affine.chunk(2)
        return dx, dx if ctx.add else None, dw, db, None


def supported(norm: nn.LayerNorm, x: Tensor) -> bool:
    return (triton is not None and x.is_cuda and not torch.version.hip
            and x.dtype == torch.float32 and x.is_contiguous() and 0 < x.numel() < 2**31
            and x.size(-1) in WIDTHS and norm.normalized_shape == (x.size(-1),)
            and all(t is not None and t.dtype == x.dtype and t.device == x.device
                    and t.is_contiguous() for t in (norm.weight, norm.bias)))


def layer_norm(norm: nn.LayerNorm, x: Tensor) -> Tensor:
    if supported(norm, x):
        return _Norm.apply(x, None, norm.weight, norm.bias, norm.eps)[0]
    return nn.LayerNorm.forward(norm, x)


def residual_norm(norm: nn.LayerNorm, x: Tensor, residual: Tensor) -> tuple[Tensor, Tensor]:
    if (supported(norm, x) and residual.shape == x.shape and residual.dtype == x.dtype
            and residual.device == x.device and residual.is_contiguous()):
        y, s = _Norm.apply(x, residual, norm.weight, norm.bias, norm.eps)
        return s, y
    s = x + residual
    return s, norm(s)
