"""Scoped learner accelerators. Never wrap registered modules or optimizer parameters."""
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from functools import lru_cache, wraps
from inspect import signature
from types import MethodType
from typing import Iterator

import torch
from torch import Tensor, nn


# Each entry is a complete method and its tensors with a variable history
# dimension. Keep the two model families import-independent.
_BLOCKS = {
    "HistoryActor": {
        "encode_stream": ("tokens", "rounds", "phases"),
        "router_core": ("rank_tokens.keys", "rank_tokens.values", "rank_tokens.positions"),
    },
    "RankFieldPrivateEncoder": {"forward": ()},
    "PrivateCrossDecoder": {"forward": ("encoded", "pos_seat", "pos_round")},
    "RoundSummarizer": {"forward": ("encoded", "pos_seat")},
    "BeliefGrid": {"forward": ("memory", "positions", "cached_kv")},
    "HistoryCritic": {"forward": ()},
    "PublicHistory": {"public_stack": ("t", "p"), "summary_stack": ("t", "p")},
    "Borel3Actor": {"_score": ("history", "visible")},
}


def _tensor_args(name, value):
    if isinstance(value, Tensor):
        if value.ndim:
            yield name, value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _tensor_args(f"{name}.{field.name}", getattr(value, field.name))
    elif isinstance(value, (list, tuple, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _tensor_args(name, item)


@lru_cache(None)
def _compiled(method, device: str, history: tuple[str, ...]):
    # The cache holds no model or bound method. State dict and optimizer
    # parameters are unchanged across learner epochs.
    from torch.fx.experimental import _config as shape_config

    options = None
    if device == "cuda" and torch.__version__.startswith("2.11."):
        # In 2.11 get_pw_red_splits compares equivalent symbolic products
        # structurally. Scope the workaround to this graph, including lazy backward.
        options = {"triton.coalesce_tiling_analysis": False}
    compiled = torch.compile(method, fullgraph=True, dynamic=True, options=options,
                             backend="inductor" if device == "cuda" else "aot_eager")
    params = signature(method)

    @wraps(method)
    def call(module, *args, **kwargs):
        if not torch.is_grad_enabled():
            return method(module, *args, **kwargs)
        values = params.bind(module, *args, **kwargs).arguments
        # A tail can have many decisions but only one public context.
        # Check all axes before marking any inputs, including nested grid KV.
        dynamic = []
        for key, value in values.items():
            for name, x in _tensor_args(key, value):
                if name == "cached_kv" and x.ndim == 6:
                    # Decoder cache: [layers, 2, batch, heads, time, depth].
                    axes = (2, 4)
                else:
                    axes = (0, 1) if name in history else (0,)
                for axis in axes:
                    if x.size(axis) < 2:
                        return method(module, *args, **kwargs)
                    dynamic.append((x, axis))
        for x, axis in dynamic:
            torch._dynamo.mark_dynamic(x, axis)
        # A view can be backed by an unrelated dimension that happens to
        # match on the first batch (e.g. contexts * history == 16 rank slots).
        # mark_dynamic on the view alone cannot prevent that equality guard.
        with shape_config.patch(use_duck_shape=False):
            return compiled(module, *args, **kwargs)
    return call


@contextmanager
def accelerated(*models: nn.Module, fused_layer_norm: bool, compile_learner: bool) -> Iterator[None]:
    from train.common.fused_norms import WIDTHS, layer_norm, residual_norm

    if compile_learner:
        # Registration and ContextVar reads must precede Dynamo on torch 2.11.
        from train.common import compiled_attention, precision  # noqa: F401
        mode = precision.current()
        if mode.fast_masked_attention:
            from train.common import masked_attention  # noqa: F401

    def add_norm(module, name, x, delta):
        return residual_norm(getattr(module, name), x, delta)

    replaced = []

    def install(module, name, value):
        replaced.append((module, name, vars(module).get(name)))
        setattr(module, name, value)

    try:
        for model in models:
            for module in model.modules():
                if compile_learner:
                    kind = type(module).__name__
                    for name, history in _BLOCKS.get(kind, {}).items():
                        if kind == "PrivateCrossDecoder" and not module.summary_bucket:
                            # Legacy decoders without a round plan use a Python loop.
                            continue
                        device = next(module.parameters()).device.type
                        fn = _compiled(getattr(type(module), name), device, history)
                        install(module, name, MethodType(fn, module))
                    if (kind in ("PrivateCrossDecoder", "RoundSummarizer", "PublicHistory",
                                 "Borel3Actor", "CandidateBoardRound")
                            or hasattr(module, "_precision_ffn")):
                        install(module, "_learner_precision", mode)
                if fused_layer_norm and hasattr(module, "ln_b_sa"):
                    install(module, "_residual_norm", MethodType(add_norm, module))
                if (fused_layer_norm and type(module) is nn.LayerNorm
                        and len(module.normalized_shape) == 1 and module.normalized_shape[0] in WIDTHS):
                    install(module, "forward", MethodType(layer_norm, module))
        yield
    finally:
        for module, name, old in reversed(replaced):
            if old is None:
                delattr(module, name)
            else:
                setattr(module, name, old)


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
