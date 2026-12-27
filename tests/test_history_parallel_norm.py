"""The learner's optional narrow LayerNorm only replaces affine gradients."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_parallel_norm import enable_parallel_norm, head_norm


@pytest.mark.parametrize("key", ["learner_parallel_norm", "learner_head_grad", "learner_head_stats"])
def test_opt_in_is_runtime_only(key):
    old = HistoryPPOConfig()
    request = parse_resume_overrides([key + "=true"])
    active = HistoryPPOConfig(**request)
    assert key not in config_dict(old)
    assert config_dict(active)[key]
    assert active.policy_config() == old.policy_config()
    assert getattr(HistoryPPOConfig.from_payload(config_dict(old), updates=1), key) is False
    assert getattr(HistoryPPOConfig(tf32=True, **request), key)
    with pytest.raises(ValueError, match="CUDA"):
        enable_parallel_norm(torch.device("cpu"))


def test_cpu_fallback_and_higher_order_autograd(single_thread):
    norm = nn.LayerNorm(24)
    x = torch.randn(8192, 24, requires_grad=True)
    result = head_norm(norm, x)
    assert torch.equal(result, norm(x))
    dx, = torch.autograd.grad(result.square().sum(), (x,), create_graph=True)
    second, = torch.autograd.grad(dx.sum(), (x,))
    assert torch.isfinite(second).all()


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")


@cuda
@pytest.mark.parametrize("rows,depth", [
    (8191, 24), (8192, 24), (8193, 32), (9215, 48), (16384, 16), (20864, 48),
    (41728, 24), (41728, 32), (65019, 48), (65536, 32), (65537, 24), (9216, 64),
])
def test_sliced_inputs_outputs_and_gradients(rows, depth, no_tf32):
    device = torch.device("cuda")
    norm = nn.LayerNorm(depth, device=device)
    torch.manual_seed(625)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    # Noncontiguous Q/K and upstream gradients as in packed QKV and head views.
    packed = torch.randn((rows, 3, depth), device=device, requires_grad=True)
    x = packed[:, 1, :]
    grad = torch.randn(rows, depth, 2, device=device)[:, :, 1]
    inputs = x, norm.weight, norm.bias
    reference = norm(x)
    eager = torch.autograd.grad(reference, inputs, grad)
    result = head_norm(norm, x)
    expected = 8192 <= rows <= 65536 and depth != 64
    assert ("ParallelNorm" in type(result.grad_fn).__name__) == expected
    assert torch.equal(result.view(torch.int32), reference.view(torch.int32))
    actual = torch.autograd.grad(result, inputs, grad)
    for a, b in zip(actual, eager, strict=True):
        assert torch.isfinite(a).all()
        if torch.__version__.startswith("2.11.") or a is actual[0] or not expected:
            assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
        else:
            # Other ATen releases may select a different affine reduction tree.
            torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-3)
    with torch.inference_mode():
        assert torch.equal(head_norm(norm, x), norm(x))


@cuda
@pytest.mark.parametrize("heads", [False, True])
def test_graph_reuses_fresh_inputs_and_parameters(no_tf32, heads):
    norm = nn.LayerNorm(32, device="cuda")
    x = torch.randn(128, 16, 8, 32, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    def step():
        y = head_norm(norm, x, input_grad=heads, stats=heads)
        return (y, *torch.autograd.grad(y, (x, norm.weight, norm.bias), dy))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()
        step()
        # Capture, replay and the live reference retain the same leaf
        # gradient accumulators. Keep all three on the warmup stream.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            outputs = step()
        for _ in range(3):
            with torch.no_grad():
                x.normal_()
                norm.weight.normal_()
                norm.bias.normal_()
                dy.normal_()
            graph.replay()
            ref = norm(x)
            grads = torch.autograd.grad(ref, (x, norm.weight, norm.bias), dy)
            for observed, fresh in zip(outputs, (ref, *grads), strict=True):
                assert torch.equal(observed.view(torch.int32), fresh.view(torch.int32))
    torch.cuda.current_stream().wait_stream(side)


@cuda
@pytest.mark.parametrize("rows,depth", [
    (8192, 16), (41728, 24), (41728, 32), (20864, 48), (116328, 48), (65537, 24),
])
@pytest.mark.parametrize("affine,input_grad,stats", [
    (False, True, False), (False, False, True), (True, True, True),
])
def test_head_statistics_and_input_gradient(rows, depth, affine, input_grad, stats, no_tf32):
    torch.manual_seed(8402)
    norm = nn.LayerNorm(depth, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    packed = torch.randn(rows, 3, depth, device="cuda")
    packed[1::17] = 0.875
    packed[2::34] *= 1.e-5
    packed[7::53] += 23.
    x = packed[:, 1, :].requires_grad_()
    grad = torch.randn(rows, depth, 2, device="cuda")[:, :, 1]
    inputs = (x, norm.weight, norm.bias)
    ref = norm(x)
    out = head_norm(norm, x, affine=affine, input_grad=input_grad, stats=stats)
    assert "ParallelNorm" in type(out.grad_fn).__name__
    if stats:
        _, _, _, saved_mean, saved_inv = out.grad_fn.saved_tensors
        _, mean, inv = torch.native_layer_norm(x, [depth], norm.weight, norm.bias, norm.eps)
        assert torch.equal(saved_mean.view(torch.int32), mean.view(torch.int32))
        assert torch.equal(saved_inv.view(torch.int32), inv.view(torch.int32))
    actual = (out, *torch.autograd.grad(out, inputs, grad))
    expected = (ref, *torch.autograd.grad(ref, inputs, grad))
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@cuda
def test_unaligned_head_input_falls_back(no_tf32):
    norm = nn.LayerNorm(24, device="cuda")
    x = torch.randn(8192 * 24 + 1, device="cuda")[1:].view(-1, 24).requires_grad_()
    assert x.data_ptr() % 16 and x.is_contiguous()
    dy = torch.randn_like(x)
    inputs = (x, norm.weight, norm.bias)
    ref = norm(x)
    out = head_norm(norm, x, affine=False, input_grad=True, stats=True)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
    for a, b in zip(torch.autograd.grad(out, inputs, dy), torch.autograd.grad(ref, inputs, dy),
                    strict=True):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@cuda
def test_head_norm_tf32_matches_native():
    from tests.helpers import torch_mode

    with torch_mode(tf32=True):
        norm = nn.LayerNorm(24, device="cuda")
        x = torch.randn(8192, 24, device="cuda", requires_grad=True)
        dy = torch.randn_like(x)
        inputs = (x, *norm.parameters())
        out = head_norm(norm, x, affine=False, input_grad=True, stats=True)
        ref = norm(x)
        assert "ParallelNorm" in type(out.grad_fn).__name__
        assert torch.equal(out, ref)
        for got, expected in zip(torch.autograd.grad(out, inputs, dy),
                                 torch.autograd.grad(ref, inputs, dy), strict=True):
            assert torch.equal(got, expected)
