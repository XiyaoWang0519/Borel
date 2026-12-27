"""Scoped mixed precision. Only large projections cross the FP32 boundary."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from importlib.util import find_spec
from types import MethodType
from typing import Iterator, Sequence
import warnings

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Precision:
    amp_bf16: bool = False
    fast_masked_attention: bool = False
    fp8_ffn: bool = False


FLAGS = tuple(Precision.__annotations__)
_current = ContextVar("precision", default=Precision())
current = _current.get


def resolve(config, device: torch.device) -> Precision:
    if not any(getattr(config, key) for key in FLAGS):
        return Precision()
    cuda = device.type == "cuda" and torch.version.hip is None
    capability = torch.cuda.get_device_capability(device) if cuda else (0, 0)
    bf16 = config.amp_bf16 and (device.type == "cpu" or capability >= (8, 0))
    fp8 = config.fp8_ffn and capability >= (8, 9) and hasattr(torch, "_scaled_mm")
    if fp8:
        try:
            sample = torch.ones((16, 384), device=device)
            _fp8(sample, sample)
        except (NotImplementedError, RuntimeError) as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            warnings.warn(f"FP8 unavailable, falling back: {exc}", RuntimeWarning)
            fp8 = False
    fast = cuda and config.fast_masked_attention and find_spec("triton") is not None
    return Precision(bf16, fast, fp8)


@contextmanager
def scope(mode: Precision) -> Iterator[None]:
    token = _current.set(mode)
    try:
        yield
    finally:
        _current.reset(token)


def trainer_precision(method):
    """Keep nested collection, checkpoint recompute and backward on one policy."""
    @wraps(method)
    def run(self, *args, **kwargs):
        with scope(self.precision):
            return method(self, *args, **kwargs)
    return run


def large(k: int, n: int) -> bool:
    return min(k, n) >= 192


def _fp8(x: Tensor, weight: Tensor) -> Tensor:
    # Scale rows independently so other decisions in a minibatch cannot
    # change a move's quantization. Ada supports scalar scales in scaled_mm.
    def pack(a):
        scale = a.abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.
        return (a / scale).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(), scale

    a, sa = pack(x)
    b, sb = pack(weight)
    one = x.new_ones(())
    out = torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one,
                           out_dtype=torch.float32, use_fast_accum=False)
    return out * sa * sb.t()


def group_ffn(x: Tensor, slots: Sequence[int], bounds: Sequence[tuple[int, int]], slope: float,
              w0: Tensor, b0: Tensor, w1: Tensor, b1: Tensor) -> Tensor:
    """Use the same FP8 scales as the live actor for each merged policy."""
    from train.history_activation import activate
    parts = []
    for slot, (lo, hi) in zip(slots, bounds, strict=True):
        hidden = linear(x[lo:hi], w0[slot], b0[slot], ffn=True)
        parts.append(linear(activate(hidden, slope), w1[slot], b1[slot], ffn=True))
    return torch.cat(parts)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, fp8, bf16):
        ctx.save_for_backward(x, weight)
        ctx.bias = bias is not None
        out = None
        if fp8 and len(x):
            try:
                out = _fp8(x, weight)
            except (RuntimeError, NotImplementedError) as exc:
                if not any(s in str(exc).lower() for s in ("unsupported", "not supported",
                                                           "not implemented", "not_supported")):
                    raise
        if out is None:
            if bf16:
                a, b = x.bfloat16(), weight.bfloat16()
                out = (torch.mm(a, b.t(), out_dtype=torch.float32) if x.is_cuda
                       else torch.mm(a, b.t()).float())
            else:
                out = x @ weight.t()
        if bias is not None:
            # Dynamo 2.11 can expose both aliases of add_ as Function outputs
            # and send a zero gradient to backward. Keep one output in the graph.
            if torch.compiler.is_compiling():
                return out + bias
            out.add_(bias)
        return out

    @staticmethod
    def backward(ctx, grad):
        # Straight-through derivative. Keep all reductions (including dW)
        # in FP32, independent of the forward operand format.
        x, weight = ctx.saved_tensors
        return (grad @ weight if ctx.needs_input_grad[0] else None,
                grad.t() @ x if ctx.needs_input_grad[1] else None,
                grad.sum(0) if ctx.bias else None, None, None)


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, *, ffn: bool = False,
           mode: Precision | None = None) -> Tensor:
    mode = current() if mode is None else mode
    fp8 = (ffn and mode.fp8_ffn and x.is_cuda and min(weight.shape) >= 384
           and all(d % 16 == 0 for d in weight.shape))
    if (fp8 or mode.amp_bf16 and large(*weight.shape)) and x.dtype == weight.dtype == torch.float32:
        y = _Projection.apply(x.reshape(-1, weight.size(1)), weight, bias, fp8, mode.amp_bf16)
        return y.view(*x.shape[:-1], weight.size(0))
    return F.linear(x, weight, bias)


def _forward(self, input):
    return linear(input, self.weight, self.bias, ffn=self._precision_ffn,
                  mode=getattr(self, "_learner_precision", None))


def prepare(mode: Precision, *models: nn.Module) -> None:
    """Bind only eligible instances. Preserve parameter identity and state_dict."""
    if mode.amp_bf16 or mode.fp8_ffn:
        for model in models:
            for name, layer in model.named_modules():
                if type(layer) is nn.Linear and large(layer.in_features, layer.out_features):
                    layer._precision_ffn = any(part in ("cand_ffn", "ff") for part in name.split("."))
                    layer.forward = MethodType(_forward, layer)


def baddbmm(bias: Tensor, x: Tensor, weight: Tensor) -> Tensor:
    if current().amp_bf16 and large(*weight.shape[-2:]):
        a, b = x.bfloat16(), weight.bfloat16()
        return bias + (torch.bmm(a, b, out_dtype=torch.float32) if x.is_cuda
                       else torch.bmm(a, b).float())
    return torch.baddbmm(bias, x, weight)


def addmm(bias: Tensor, x: Tensor, weight: Tensor) -> Tensor:
    if current().amp_bf16 and large(*weight.shape):
        return linear(x, weight.t(), bias)
    return torch.addmm(bias, x, weight)
