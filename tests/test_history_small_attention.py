"""Same FP32 softmax, bias and token order on the fixed Borel 2 attention products."""
from __future__ import annotations

import pytest
import torch

from train.history_candidate_router import CandidateBoardRound
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_rank_encoder import RankFieldLayer
from train.history_small_attention import enable_small_attention, small_attention


def test_option_is_runtime_only_and_requires_verified_cuda():
    old = HistoryPPOConfig()
    key = "learner_small_attention"
    values = parse_resume_overrides([key + "=true"])
    assert not old.learner_small_attention and key not in config_dict(old)
    assert config_dict(HistoryPPOConfig(**values))[key] is True
    with pytest.raises(ValueError, match="IEEE"):
        HistoryPPOConfig(tf32=True, **values)
    x = torch.randn(128, 8, 8, 48, requires_grad=True)
    assert small_attention(x, x, x, None) is None
    with pytest.raises(ValueError, match="L40S"):
        enable_small_attention(torch.device("cpu"))


@pytest.fixture
def device(no_tf32):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from train.history_small_attention import triton
    if (triton is None or triton.__version__ != "3.6.0" or torch.__version__ != "2.11.0+cu128"
            or torch.cuda.get_device_name() not in ("NVIDIA L40S", "NVIDIA L4")):
        pytest.skip("outside the tested FP32 stack")
    return torch.device("cuda")


def _tensors(n, length, d, device):
    parts = torch.randn(n, length, 3, 8, d, device=device)
    q, k, v = parts.unbind(2)
    bias = torch.randn(n, 8, length, length, device=device) if length == 16 else None
    # Non-contiguous upstream gradients exercise the boundary between the
    # native consumer and the two custom products.
    grad = torch.randn(n, length, 8 * d, 2, device=device)[:, :, :, 1]
    args = [q.contiguous(), k.contiguous(), v, bias]
    return tuple(x.requires_grad_() if x is not None else None for x in args), grad


def _both(x, grad, use_kernel):
    q, k, v, bias = x
    if use_kernel:
        out = small_attention(*x)
        assert out is not None
    else:
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1)
        scores = scores * (q.size(-1) ** -0.5)
        if bias is not None:
            scores = scores + bias
        y = torch.softmax(scores, -1) @ v.transpose(1, 2)
        out = y.transpose(1, 2).reshape(len(q), q.size(1), -1)
    return out, *torch.autograd.grad(out, [t for t in x if t is not None], grad)


def _exact(actual, reference):
    for a, b in zip(actual, reference, strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@pytest.mark.parametrize("length,d", [(16, 24), (16, 32), (8, 48)])
@pytest.mark.parametrize("n", [128, 263, 317, 512])
def test_fp32_outputs_and_every_gradient(device, length, d, n):
    x, grad = _tensors(n, length, d, device)
    _exact(_both(x, grad, True), _both(x, grad, False))


@pytest.mark.parametrize("n", [1, 8, 127, 513])
def test_fallback_at_shape_boundary(device, n):
    x, _ = _tensors(n, 8, 48, device)
    assert small_attention(*x) is None


def test_grad_only_preserves_layer_state_and_rejects_wrong_layout(device):
    layers = (RankFieldLayer(192, 8), CandidateBoardRound(384))
    state = [dict(x.named_parameters()) for x in layers]
    assert not any(x.small_attention for x in layers)
    enable_small_attention(device, *layers)
    for m, before in zip(layers, state, strict=True):
        assert m.small_attention and dict(m.named_parameters()) == before
    (q, k, v, bias), _ = _tensors(129, 16, 24, device)
    assert small_attention(q, k, v.contiguous(), bias) is None
    assert small_attention(q, k, v, bias[:, :1]) is None
    with torch.no_grad():
        assert small_attention(q, k, v, bias) is None


@pytest.mark.parametrize("length,d", [(16, 24), (16, 32), (8, 48)])
def test_replay_changes_inputs_and_gradients(device, length, d):
    with torch.cuda.stream(torch.cuda.Stream()):
        x, grad = _tensors(193, length, d, device)
        for _ in range(3):
            _both(x, grad, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            recorded = _both(x, grad, True)
        for _ in range(3):
            with torch.no_grad():
                for value in (*x, grad):
                    if value is not None:
                        value.normal_()
            graph.replay()
            _exact(recorded, _both(x, grad, False))
