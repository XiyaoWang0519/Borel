"""Exact candidate gates, broadcast derivatives and default-off behavior."""
from __future__ import annotations

import pytest
import torch

from train import history_candidate_gate as impl
from train.history_candidate_router import CandidateBoardRound
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides


def test_gate_runtime_setting_and_stack():
    key = "learner_candidate_gate"
    options = parse_resume_overrides([key + "=true"])
    assert key not in config_dict(HistoryPPOConfig())
    with pytest.raises(ValueError, match="384-wide"):
        HistoryPPOConfig(**options)
    cfg = dict(candidate_router_rounds=4, candidate_router_width=384, **options)
    with pytest.raises(ValueError, match="IEEE"):
        HistoryPPOConfig(tf32=True, **cfg)
    assert config_dict(HistoryPPOConfig(**cfg))[key] is True
    layer = CandidateBoardRound(384)
    assert not layer.fused_gate
    with pytest.raises(ValueError, match="L40S"):
        impl.enable_candidate_gate(torch.device("cpu"), layer)


def _evaluate(inputs, grad, optimized):
    start, mid, ff, gate = inputs
    out = (impl.candidate_gate(*inputs) if optimized
           else torch.lerp(start, mid + ff, gate))
    return (out, *torch.autograd.grad(out, inputs, grad))


def _exact(a, b):
    for actual, expected in zip(a, b, strict=True):
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def _case(n, device):
    x = [torch.randn(n, 384, device=device, requires_grad=True) for _ in range(3)]
    w = torch.randn(1, 384, device=device)
    w[0, :9] = w.new_tensor([0., -0., .5, -.5, 1., -1., .49999997, -.49999997, 1.03])
    grad = torch.randn(n, 384, device=device)
    return (*x, w.requires_grad_()), grad


def test_cpu_uses_ordinary_operations(monkeypatch):
    monkeypatch.setattr(impl._Gate, "apply", lambda *_: pytest.fail("unexpected fused gate"))
    args = _case(61, "cpu")
    _exact(_evaluate(*args, True), _evaluate(*args, False))


@pytest.fixture
def cuda(no_tf32):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if (impl.triton is None or impl.triton.__version__ != "3.6.0"
            or torch.__version__ != "2.11.0+cu128"
            or torch.cuda.get_device_name() not in ("NVIDIA L40S", "NVIDIA L4")):
        pytest.skip("outside the target FP32 stack")
    return torch.device("cuda")


@pytest.mark.parametrize("n", [4096, 4097, 10003, 18767])
@pytest.mark.parametrize("transposed", [False, True])
def test_candidate_gate_forward_and_backward(cuda, n, transposed):
    layer = CandidateBoardRound(384)
    impl.enable_candidate_gate(cuda, layer)
    assert layer.fused_gate
    args = _case(n, cuda)
    if transposed:
        args = (args[0], args[1].t().contiguous().t())
    candidate = _evaluate(*args, True)
    assert type(candidate[0].grad_fn).__name__ == "_GateBackward"
    _exact(candidate, _evaluate(*args, False))


def test_short_noncontiguous_and_sampling_use_reference(cuda, monkeypatch):
    monkeypatch.setattr(impl._Gate, "apply", lambda *_: pytest.fail("unexpected fused gate"))
    args = _case(4095, cuda)
    _exact(_evaluate(*args, True), _evaluate(*args, False))
    values, grad = _case(4381, cuda)
    with torch.no_grad():
        x, m, ff, w = values
        _exact([impl.candidate_gate(*values)], [torch.lerp(x, m + ff, w)])
    values = (grad.t().contiguous().t().requires_grad_(), *values[1:])
    _exact(_evaluate(values, grad, True), _evaluate(values, grad, False))


def test_candidate_gate_graph_reads_fresh_inputs(cuda):
    with torch.cuda.stream(torch.cuda.Stream()):
        args = _case(4117, cuda)
        for _ in range(3):
            _evaluate(*args, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = _evaluate(*args, True)
        for _ in range(2):
            with torch.no_grad():
                for t in (*args[0], args[1]):
                    t.normal_()
            graph.replay()
            _exact(actual, _evaluate(*args, False))
