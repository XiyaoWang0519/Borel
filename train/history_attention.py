"""Causal SDPA using the existing history actor's pre-norm layer weights.

Trailing padding cannot affect valid positions in a causal stream. Passing the
causal hint directly avoids materializing a batch/head/length/length padding
mask. This changes neither the checkpoint tensors nor the attention support.
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from train.common import precision


def project_independent(layer: nn.Linear, value: Tensor) -> Tensor:
    """Apply the same one-decision projection to [N, W] or [N, slots, W].

    CUDA baddbmm reduces in a different order even with TF32 off. Keep the
    original per-decision Linear calls there. CPU can batch them exactly.
    """
    if not len(value) or (precision.current().amp_bf16 and precision.large(*layer.weight.shape)):
        return layer(value)
    if value.device.type == "cuda":
        return torch.cat([layer(value[i:i + 1]) for i in range(len(value))], dim=0)
    weights = layer.weight.t()[None].expand(len(value), -1, -1)
    single = value.ndim == 2
    out = torch.baddbmm(layer.bias[None, None], value[:, None] if single else value, weights)
    return out[:, 0] if single else out


def private_sdpa(query: Tensor, keys: Tensor, values: Tensor, *, attn_mask: Tensor,
                 mode: precision.Precision | None = None) -> Tensor:
    """Masked private attention with the verified CUDA backward workaround.

    Masked efficient SDPA backward amplified gradients on L40S / torch 2.11
    (docs/reports/training-fixture-backward-2026-10-14.md). Keep the math
    backend by default for grad-enabled CUDA private queries, including singleton,
    default per-match and windowed paths. Inference and CPU dispatch normally.
    Public causal attention and frozen rollout-cache attention are unchanged.
    """
    mode = precision.current() if mode is None else mode
    if (mode.fast_masked_attention and query.is_cuda and query.ndim == 4
            and query.dtype == keys.dtype == values.dtype == torch.float32
            and query.shape[:2] == keys.shape[:2] and keys.shape == values.shape
            and query.size(-1) == keys.size(-1) <= 128 and query.numel() and keys.numel()):
        from train.common.masked_attention import masked
        return masked(query, keys, values, attn_mask, mode.amp_bf16)
    return masked_sdpa(query, keys, values, attn_mask=attn_mask)


def masked_sdpa(query: Tensor, keys: Tensor, values: Tensor, *, attn_mask: Tensor) -> Tensor:
    """Native masked attention with the CUDA backward workaround."""
    if query.is_cuda and torch.is_grad_enabled():
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(query, keys, values, attn_mask=attn_mask)
    return F.scaled_dot_product_attention(query, keys, values, attn_mask=attn_mask)


def project(layer, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    attention = layer.self_attn
    q, k, v = F.linear(layer.norm1(state), attention.in_proj_weight,
                       attention.in_proj_bias).chunk(3, dim=-1)
    shape = (*state.shape[:2], attention.num_heads, attention.head_dim)
    return tuple(x.reshape(shape).transpose(1, 2) for x in (q, k, v))


def finish(layer, state: Tensor, attended: Tensor) -> Tensor:
    attended = attended.transpose(1, 2).reshape_as(state)
    state = state + F.linear(attended, layer.self_attn.out_proj.weight,
                             layer.self_attn.out_proj.bias)
    hidden = layer.norm2(state)
    return state + layer.linear2(layer.activation(layer.linear1(hidden)))


def validate(stream) -> None:
    for layer in stream.layers:
        attention = layer.self_attn
        if (not layer.norm_first or not attention._qkv_same_embed_dim
                or attention.bias_k is not None or attention.bias_v is not None
                or attention.add_zero_attn or attention.dropout
                or layer.dropout.p or layer.dropout1.p or layer.dropout2.p):
            raise ValueError("history SDPA requires pre-norm, zero-dropout standard attention")


def causal_encode(stream, state: Tensor) -> Tensor:
    validate(stream)
    for layer in stream.layers:
        q, k, v = project(layer, state)
        state = finish(layer, state, F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=True))
    return stream.norm(state) if stream.norm is not None else state
