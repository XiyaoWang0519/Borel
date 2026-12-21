"""Optional FP32 residual and gate for long candidate arrays in PPO.

Store the rounded endpoint difference while it is still in registers.
Backward reuses it and retains PyTorch's broadcast reduction for the gate
weight. The board, serving paths and evaluation models keep torch.lerp.
"""
from __future__ import annotations

from importlib.util import find_spec

import torch
from torch import Tensor, nn

if find_spec("triton") is not None:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["N"])
    def _forward(X, MID, FF, GATE, OUT, DELTA, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        start = tl.load(X + i, valid, 0.)
        end = tl.load(MID + i, valid, 0.) + tl.load(FF + i, valid, 0.)
        g = tl.load(GATE + i % 384)
        delta = end - start
        # Match the two branches of ATen's FP32 CUDA lerp, including the
        # fused rounding at the final addition on each branch.
        value = tl.where(tl.abs(g) < .5, tl.fma(g, delta, start),
                         tl.fma(-(1. - g), delta, end))
        tl.store(OUT + i, value, valid)
        tl.store(DELTA + i, delta, valid)

    @triton.jit(do_not_specialize=["N"])
    def _backward(DELTA, GATE, DY, DX, DMID, DG, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        g = tl.load(GATE + i % 384)
        dy = tl.load(DY + i, valid, 0.)
        tl.store(DX + i, dy * (1. - g), valid)
        tl.store(DMID + i, dy * g, valid)
        tl.store(DG + i, dy * tl.load(DELTA + i, valid, 0.), valid)
else:
    triton = None


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, start: Tensor, mid: Tensor, ff: Tensor, gate: Tensor) -> Tensor:
        delta = torch.empty_like(start)
        out = torch.empty_like(start)
        n = start.numel()
        with torch.cuda.device(start.device):
            _forward[(triton.cdiv(n, 1024),)](start, mid, ff, gate, out, delta, n, 1024,
                                               num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(delta, gate)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        delta, gate = ctx.saved_tensors
        if not grad.is_contiguous():
            # TensorIterator may preserve the leading operand's strides.
            # Packing before the reduction would then change its FP32 tree.
            dm = grad * gate
            return grad * (1 - gate), dm, dm, (grad * delta).sum_to_size(gate.shape)
        dx, dm, dg = (torch.empty_like(delta) for _ in range(3))
        n = delta.numel()
        with torch.cuda.device(delta.device):
            _backward[(triton.cdiv(n, 1024),)](delta, gate, grad, dx, dm, dg,
                                                n, 1024, num_warps=4, enable_fp_fusion=False)
        return dx, dm, dm, dg.sum(dim=0, keepdim=True)


def candidate_gate(start: Tensor, mid: Tensor, ff: Tensor, gate: Tensor) -> Tensor:
    """Apply the residual and per-channel gate on registered learner rounds."""
    if (triton is not None and torch.is_grad_enabled() and start.is_cuda and start.ndim == 2
            and start.shape[1] == 384 and gate.shape == (1, 384)
            and start.shape == mid.shape == ff.shape and start.shape[0] >= 4096
            and start.numel() < 2**31
            and all(t.dtype == torch.float32 and t.device == start.device and t.is_contiguous()
                    for t in (start, mid, ff, gate))):
        return _Gate.apply(start, mid, ff, gate)
    return torch.lerp(start, mid + ff, gate)


def require_gate_stack(device: torch.device, option: str) -> None:
    """The rounding of FP32 lerp must match the CUDA implementation in this build."""
    if (device.type != "cuda" or triton is None or triton.__version__ != "3.6.0"
            or torch.__version__ != "2.11.0+cu128"
            or torch.cuda.get_device_name(device) not in ("NVIDIA L40S", "NVIDIA L4")):
        raise ValueError(f"{option} requires L40S or L4 with PyTorch 2.11.0+cu128 "
                         "and Triton 3.6.0")


def enable_candidate_gate(device: torch.device, router: nn.Module) -> None:
    """Install only on the tested stack, with no state in model checkpoints."""
    from train.history_candidate_router import CandidateBoardRound

    require_gate_stack(device, "learner_candidate_gate")
    for layer in router.modules():
        if isinstance(layer, CandidateBoardRound):
            layer.fused_gate = True
