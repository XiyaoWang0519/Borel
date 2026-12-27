"""FP32 activation fusions must leave scores and all five gradients intact."""
from __future__ import annotations

import pytest
import torch

from train import history_candidate_ffn as impl
from train.history_candidate_router import CandidateBoardRound, _module_layer
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides


@pytest.mark.parametrize("key", ["learner_hidden_grad", "learner_hidden_forward"])
def test_hidden_switch_and_stack(key):
    opts = parse_resume_overrides([key + "=true"])
    assert key not in config_dict(HistoryPPOConfig())
    valid = dict(candidate_router_rounds=4, candidate_router_width=384, negative_slope=.01, **opts)
    assert config_dict(HistoryPPOConfig(**valid))[key]
    for invalid in (dict(candidate_router_width=256),
                    dict(candidate_router_rounds=0), dict(negative_slope=.1)):
        with pytest.raises(ValueError, match=key):
            HistoryPPOConfig(**(valid | invalid))
    layer = CandidateBoardRound(384, negative_slope=.01)
    assert not layer.fused_hidden_grad and not layer.fused_hidden_forward
    with pytest.raises(ValueError, match=key):
        getattr(impl, key.replace("learner_", "enable_"))(torch.device("cpu"), layer)


def _case(n, device):
    layer = CandidateBoardRound(384, negative_slope=.01).to(device)
    x = torch.randn(n, 384, device=device)
    grad = torch.randn_like(x) * 1e-5
    with torch.no_grad():
        x[::13] = 0
        layer.cand_ffn[0].bias[::7] = -0.
        grad[::5, ::2] = 0.
    return layer, x.requires_grad_(), grad


def _run(layer, x, dy, optimized):
    out = _module_layer(layer)("cand_ffn", x) if optimized else layer.cand_ffn(x)
    return out, *torch.autograd.grad(out, (x, *layer.cand_ffn.parameters()), dy)


def _exact(actual, reference):
    assert len(actual) == 6
    for a, b in zip(actual, reference, strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_cpu_keeps_the_module(monkeypatch):
    monkeypatch.setattr(impl._CandidateFFN, "apply", lambda *_: pytest.fail("fused on CPU"))
    args = _case(11, "cpu")
    args[0].fused_hidden_grad = True
    args[0].fused_hidden_forward = True
    _exact(_run(*args, True), _run(*args, False))


def test_projection_requires_sm89(monkeypatch):
    from train import history_candidate_gate

    monkeypatch.setattr(history_candidate_gate, "triton", object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    layer = CandidateBoardRound(384, negative_slope=.01)
    with pytest.raises(ValueError, match="SM89"):
        impl.enable_hidden_forward(torch.device("cuda"), layer)
    assert not layer.fused_hidden_forward
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    impl.enable_hidden_forward(torch.device("cuda"), layer)
    assert layer.fused_hidden_forward


@pytest.fixture
def cuda(no_tf32):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if (impl.triton is None or impl.triton.__version__ != "3.6.0"
            or torch.__version__ != "2.11.0+cu128"
            or torch.cuda.get_device_name() not in ("NVIDIA L40S", "NVIDIA L4")):
        pytest.skip("outside the target FP32 stack")
    return torch.device("cuda")


@pytest.mark.parametrize("n", [8192, 8193, 10240, 14481, 22000, 32768])
@pytest.mark.parametrize("strided", [False, True])
def test_candidate_ffn_backward(cuda, n, strided):
    layer, x, dy = _case(n, cuda)
    impl.enable_hidden_grad(cuda, layer)
    assert layer.fused_hidden_grad
    if strided:
        dy = dy.T.contiguous().T
    args = layer, x, dy
    result = _run(*args, True)
    assert type(result[0].grad_fn).__name__ == "_CandidateFFNBackward"
    _exact(result, _run(*args, False))


@pytest.mark.parametrize("n", [8192, 8193, 14399, 17427, 32768])
@pytest.mark.parametrize("combine", [False, True])
def test_candidate_ffn_projection_and_hidden(cuda, n, combine, monkeypatch):
    if torch.cuda.get_device_name(cuda) != "NVIDIA L40S":
        pytest.skip("the hidden projection is restricted to L40S")
    layer, x, dy = _case(n, cuda)
    impl.enable_hidden_forward(cuda, layer)
    if combine:
        impl.enable_hidden_grad(cuda, layer)
    assert layer.fused_hidden_grad == combine
    calls = []
    original = impl._activation

    def checked(x, w, b):
        expected = torch.nn.functional.leaky_relu(torch.nn.functional.linear(x, w, b), .01)
        actual = original(x, w, b)
        calls.append(len(x))
        assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))
        return actual

    monkeypatch.setattr(impl, "_activation", checked)
    _exact(_run(layer, x, dy, True), _run(layer, x, dy, False))
    assert calls == [n]


@pytest.mark.parametrize("n", [4096, 4951, 6530, 6544, 6675, 8191, 32769])
def test_candidate_ffn_excludes_untested_and_reordered_products(cuda, n, monkeypatch):
    monkeypatch.setattr(impl._CandidateFFN, "apply", lambda *_: pytest.fail("unsafe height"))
    args = _case(n, cuda)
    impl.enable_hidden_grad(cuda, args[0])
    if torch.cuda.get_device_name(cuda) == "NVIDIA L40S":
        impl.enable_hidden_forward(cuda, args[0])
    _exact(_run(*args, True), _run(*args, False))


def test_candidate_ffn_misaligned_gradient(cuda, monkeypatch):
    monkeypatch.setattr(impl, "_hidden_grad", None)
    layer, x, dy = _case(8193, cuda)
    impl.enable_hidden_grad(cuda, layer)
    storage = torch.empty(dy.numel() + 1, device=cuda)
    dy = storage[1:].view_as(dy).copy_(dy)
    assert dy.is_contiguous() and dy.data_ptr() % 16
    _exact(_run(layer, x, dy, True), _run(layer, x, dy, False))


def test_candidate_ffn_graph_reads_new_inputs_and_weights(cuda):
    with torch.cuda.stream(torch.cuda.Stream()):
        args = _case(10391, cuda)
        impl.enable_hidden_grad(cuda, args[0])
        if torch.cuda.get_device_name(cuda) == "NVIDIA L40S":
            impl.enable_hidden_forward(cuda, args[0])
        for _ in range(3):
            _run(*args, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = _run(*args, True)
        for _ in range(2):
            with torch.no_grad():
                args[1].normal_()
                args[2].normal_()
                args[0].cand_ffn[0].weight.normal_(0, .02)
                args[0].cand_ffn[0].bias.normal_(0, .02)
                args[0].cand_ffn[2].weight.normal_(0, .02)
            graph.replay()
            _exact(result, _run(*args, False))


def test_candidate_ffn_ordinary_paths(cuda, monkeypatch):
    monkeypatch.setattr(impl._CandidateFFN, "apply", lambda *_: pytest.fail("unexpected fused FFN"))
    layer, x, dy = _case(9191, cuda)
    impl.enable_hidden_grad(cuda, layer)
    if torch.cuda.get_device_name(cuda) == "NVIDIA L40S":
        impl.enable_hidden_forward(cuda, layer)
    for v in (x[:4095], x.T.contiguous().T):
        args = layer, v, dy[:len(v)]
        _exact(_run(*args, True), _run(*args, False))
    with torch.no_grad():
        assert torch.equal(_module_layer(layer)("cand_ffn", x), layer.cand_ffn(x))
    seen = []
    hook = layer.cand_ffn[0].register_forward_hook(lambda *_: seen.append(True))
    _run(layer, x, dy, True)
    hook.remove()
    assert seen == [True]
    layer.eval()
    _run(layer, x, dy, True)
    layer.train()
    layer.cand_ffn[1].negative_slope = .02
    _run(layer, x, dy, True)


def test_tf32_fused_hidden_forward_and_backward(cuda):
    from tests.helpers import torch_mode

    if torch.cuda.get_device_name() != "NVIDIA L40S":
        pytest.skip("forward gate needs L40S")
    layer, x, dy = _case(8193, cuda)
    impl.enable_hidden_forward(cuda, layer)
    impl.enable_hidden_grad(cuda, layer)
    with torch_mode(tf32=True):
        actual = _run(layer, x, dy, True)
        expected = _run(layer, x, dy, False)
        for a, b in zip(actual, expected, strict=True):
            assert torch.isfinite(a).all()
            assert (a - b).norm() <= 0.005 * b.norm()
        assert impl._activation(x, layer.cand_ffn[0].weight, layer.cand_ffn[0].bias).isfinite().all()
