"""Independently fuse the FP32 hidden activations and their gradients.

Each fusion avoids a temporary with 1536 floats per legal action. Both
parameter gradients, the output and the first input gradient stay in ATen.
"""
from __future__ import annotations

from importlib.util import find_spec

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from train.common import precision

if find_spec("triton") is not None:
    import triton
    import triton.language as tl
    from train.history_grouped_router import _tf32

    @triton.jit(do_not_specialize=["ROWS"])
    def _hidden_forward(X, WEIGHT, BIAS, OUT, ROWS, BF16: tl.constexpr, USE_TF32: tl.constexpr):
        pid = tl.program_id(0)
        base = pid // (8 * 24) * 8
        span = tl.minimum(8, tl.cdiv(ROWS, 128) - base)
        local = pid % (8 * 24)
        row = (base + local % span) * 128 + tl.arange(0, 128)
        col = local // span * 64 + tl.arange(0, 64)
        valid = row < ROWS
        acc = tl.zeros((128, 64), tl.float32)
        for block in range(24):
            k = block * 16 + tl.arange(0, 16)
            x = tl.load(X + row[:, None] * 384 + k[None, :], valid[:, None], 0.)
            w = tl.load(WEIGHT + k[:, None] + col[None, :] * 384)
            if BF16:
                acc = tl.dot(x.to(tl.bfloat16), w.to(tl.bfloat16), acc)
            elif USE_TF32:
                acc = tl.dot(_tf32(x), _tf32(w), acc, input_precision="tf32")
            else:
                acc = tl.dot(x, w, acc, input_precision="ieee")
        # Bias is added to the completed product as in the tested cuBLAS epilogue.
        z = acc + tl.load(BIAS + col)[None, :]
        idx = row[:, None] * 1536 + col[None, :]
        tl.store(OUT + idx, tl.where(z > 0., z, z * .01), valid[:, None])

    @triton.jit(do_not_specialize=["ROWS"])
    def _hidden_grad(DY, WEIGHT, H, OUT, ROWS):
        # Keep a group of eight row tiles on each set of weight columns.
        # A partial last group still covers all 24 column tiles.
        pid = tl.program_id(0)
        base = pid // (8 * 24) * 8
        span = tl.minimum(8, tl.cdiv(ROWS, 64) - base)
        local = pid % (8 * 24)
        row = (base + local % span) * 64 + tl.arange(0, 64)
        col = local // span * 64 + tl.arange(0, 64)
        valid = row < ROWS
        acc = tl.zeros((64, 64), tl.float32)
        for block in range(12):
            k = block * 32 + tl.arange(0, 32)
            dy = tl.load(DY + row[:, None] * 384 + k[None, :], valid[:, None], 0.)
            w = tl.load(WEIGHT + k[:, None] * 1536 + col[None, :])
            acc = tl.dot(dy, w, acc, input_precision="ieee")
        idx = row[:, None] * 1536 + col[None, :]
        h = tl.load(H + idx, valid[:, None], 0.)
        # In-place LeakyReLU saves its result. Both signs of zero use .01.
        tl.store(OUT + idx, tl.where(h > 0., acc, acc * .01), valid[:, None])
else:
    triton = None


def _activation(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
    rows = x.size(0)
    out = x.new_empty((rows, 1536))
    with torch.cuda.device(x.device):
        _hidden_forward[(triton.cdiv(rows, 128) * 24,)](
            x, w, b, out, rows, precision.current().amp_bf16, bool(torch.backends.cuda.matmul.allow_tf32),
            num_warps=4, num_stages=3, enable_fp_fusion=False)
    return out


def _activation_grad(dy: Tensor, w: Tensor, hidden: Tensor) -> Tensor:
    if not dy.is_contiguous() or dy.data_ptr() % 16:
        return torch.ops.aten.leaky_relu_backward.default(dy @ w, hidden, .01, True)
    dh = torch.empty_like(hidden)
    rows = dy.size(0)
    with torch.cuda.device(dy.device):
        _hidden_grad[(triton.cdiv(rows, 64) * 24,)](
            dy, w, hidden, dh, rows, num_warps=4, num_stages=3, enable_fp_fusion=False)
    return dh


class _CandidateFFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor,
                fuse_forward: bool, fuse_grad: bool) -> Tensor:
        hidden = (_activation(x, w1, b1) if fuse_forward else
                  F.leaky_relu(precision.linear(x, w1, b1), .01, inplace=True))
        ctx.fuse_grad = fuse_grad
        ctx.save_for_backward(x, hidden, w1, w2)
        return precision.linear(hidden, w2, b2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, None, None]:
        x, hidden, w1, w2 = ctx.saved_tensors
        dh = (_activation_grad(grad, w2, hidden) if ctx.fuse_grad else
              torch.ops.aten.leaky_relu_backward.default(grad @ w2, hidden, .01, True))
        return dh @ w1, dh.T @ x, dh.sum(0), grad.T @ hidden, grad.sum(0), None, None


def candidate_ffn(layer: nn.Sequential, x: Tensor, *, fuse_forward: bool, fuse_grad: bool) -> Tensor:
    """Keep the ordinary module for inference, hooks or untested layouts."""
    # cuBLAS changes reduction order at some *interior* heights below 8192
    # on L40S. Testing only powers of two or the endpoints misses these.
    if (precision.current().fp8_ffn or triton is None or not x.is_cuda or not layer.training
            or not torch.is_grad_enabled()
            or x.ndim != 2 or x.size(1) != 384 or not 8192 <= x.size(0) <= 32768
            or torch.is_autocast_enabled("cuda") or len(layer) != 3
            or not (fuse_forward or fuse_grad)):
        return layer(x)
    first, activation, last = layer
    if (type(first) is not nn.Linear or type(last) is not nn.Linear
            or type(activation) is not nn.LeakyReLU or not activation.inplace
            or activation.negative_slope != .01 or first.weight.shape != (1536, 384)
            or last.weight.shape != (384, 1536) or first.bias is None or last.bias is None
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                   or m._backward_pre_hooks for m in (layer, first, activation, last))):
        return layer(x)
    args = x, first.weight, first.bias, last.weight, last.bias
    if not all(t.device == x.device and t.dtype == torch.float32 and t.is_contiguous()
               and t.requires_grad and t.data_ptr() % 16 == 0 for t in args):
        return layer(x)
    return _CandidateFFN.apply(*args, fuse_forward, fuse_grad)


def enable_hidden_forward(device: torch.device, router: nn.Module) -> None:
    """Keep the projection opt-in on the hardware used for the full height sweep."""
    from train.history_candidate_gate import require_gate_stack
    from train.history_candidate_router import CandidateBoardRound

    require_gate_stack(device, "learner_hidden_forward")
    if torch.cuda.get_device_name(device) != "NVIDIA L40S":
        raise ValueError("learner_hidden_forward requires NVIDIA L40S")
    for layer in router.modules():
        if isinstance(layer, CandidateBoardRound):
            layer.fused_hidden_forward = True


def enable_hidden_grad(device: torch.device, router: nn.Module) -> None:
    """Select only the tested CUDA libraries and geometry. No new parameters."""
    from train.history_candidate_gate import require_gate_stack
    from train.history_candidate_router import CandidateBoardRound

    require_gate_stack(device, "learner_hidden_grad")
    for layer in router.modules():
        if isinstance(layer, CandidateBoardRound):
            layer.fused_hidden_grad = True
