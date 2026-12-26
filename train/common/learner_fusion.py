"""Scoped learner accelerators. Never wrap registered modules or optimizer parameters."""
from contextlib import contextmanager
from functools import lru_cache, wraps
from types import MethodType
from typing import Iterator

import torch
from torch import Tensor, nn


@lru_cache(None)
def _compiled(device: str, projection: bool = False):
    # Keep ragged indexing, custom attention and optional Triton normalization
    # outside Dynamo. Share the same graph across all rounds of a given shape.
    def ffn(x, first, activation, last):
        return last(activation(first(x)))

    def norm_linear(x, norm, linear):
        return linear(norm(x))

    return torch.compile(norm_linear if projection else ffn, fullgraph=True, dynamic=True,
                         backend="inductor" if device == "cuda" else "aot_eager")


def _feed_forward(block: nn.Sequential, x: Tensor) -> Tensor:
    if len(block) == 4:
        x = block[0](x)
    first, activation, last = block[-3], block[-2], block[-1]
    flat = x.reshape(-1, x.size(-1))
    if flat.size(0) < 2 or not torch.is_grad_enabled():
        # Dynamo specializes 0/1. Do not pollute the variable-row cache.
        return last(activation(first(x)))
    torch._dynamo.mark_dynamic(flat, 0)
    y = _compiled(x.device.type)(flat, first, activation, last)
    return y.view(*x.shape[:-1], y.size(-1))


def _norm_linear(block: nn.Sequential, x: Tensor) -> Tensor:
    # Keep matrix multiplication in the configured FP32/TF32 backend.
    flat = x.reshape(-1, x.size(-1))
    if flat.size(0) < 2 or not torch.is_grad_enabled():
        return block[1](block[0](x))
    torch._dynamo.mark_dynamic(flat, 0)
    y = _compiled(x.device.type, True)(flat, block[0], block[1])
    return y.view(*x.shape[:-1], y.size(-1))


def _is_ffn(module: nn.Module) -> bool:
    return (type(module) is nn.Sequential and
            (len(module) == 3 or (len(module) == 4 and type(module[0]) is nn.LayerNorm))
            and type(module[-3]) is nn.Linear and type(module[-1]) is nn.Linear
            and type(module[-2]) in (nn.ReLU, nn.LeakyReLU, nn.GELU))


@contextmanager
def accelerated(*models: nn.Module, fused_layer_norm: bool, compile_learner: bool) -> Iterator[None]:
    from train.common.fused_norms import WIDTHS, layer_norm, residual_norm

    def add_norm(module, name, x, delta):
        return residual_norm(getattr(module, name), x, delta)

    rounds = []
    replaced = []
    try:
        for model in models:
            for module in model.modules():
                if fused_layer_norm and hasattr(module, "ln_b_sa"):
                    rounds.append(module)
                    module._residual_norm = MethodType(add_norm, module)
                if (fused_layer_norm and type(module) is nn.LayerNorm
                        and len(module.normalized_shape) == 1 and module.normalized_shape[0] in WIDTHS):
                    fn = layer_norm
                elif (compile_learner and not fused_layer_norm and type(module) is nn.Sequential
                      and len(module) == 2 and type(module[0]) is nn.LayerNorm
                      and type(module[1]) is nn.Linear):
                    fn = _norm_linear
                elif compile_learner and _is_ffn(module):
                    fn = _feed_forward
                else:
                    continue
                replaced.append((module, vars(module).get("forward")))
                module.forward = MethodType(fn, module)
        yield
    finally:
        for module in rounds:
            del module._residual_norm
        for module, old in reversed(replaced):
            if old is None:
                del module.forward
            else:
                module.forward = old


def learner_only(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        cfg = self.config
        if not (cfg.fused_layer_norm or cfg.compile_learner):
            return method(self, *args, **kwargs)
        with accelerated(self.actor, self.critic, fused_layer_norm=cfg.fused_layer_norm,
                         compile_learner=cfg.compile_learner):
            return method(self, *args, **kwargs)
    return run
