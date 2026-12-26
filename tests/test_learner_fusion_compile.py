"""Learner-only implementation switches, ragged graph reuse and exact resume."""
import json
import subprocess
import sys

import pytest
import torch
from torch import nn

from bench.learner_fusion_bench import batch, gradients, models, step
from tests.helpers import small_trainer
from train.borel3.model import Borel3Config
from train.borel3.ppo import Trainer, TrainConfig
from train.common.fused_norms import WIDTHS, layer_norm, residual_norm
from train.common.learner_fusion import accelerated
from train.history_config import HistoryPPOConfig, config_dict
from train.history_ppo import HistoryTrainer

pytestmark = pytest.mark.usefixtures("single_thread")


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs NVIDIA CUDA"))])
def test_layer_norm(width, device):
    norm = nn.LayerNorm(width, device=device)
    x, r = [torch.randn(19, width, device=device, requires_grad=True) for _ in range(2)]
    dy, ds = torch.randn_like(x), torch.randn_like(x)
    for use_residual in (False, True):
        inputs = (x, r, *norm.parameters()) if use_residual else (x, *norm.parameters())
        s = x + r if use_residual else x
        y = norm(s)
        ref = torch.autograd.grad((y, s), inputs, (dy, ds))
        total, out = residual_norm(norm, x, r) if use_residual else (x, layer_norm(norm, x))
        got = torch.autograd.grad((out, total), inputs, (dy, ds))
        assert (out - y).abs().max() < 1e-5
        for a, b in zip(ref, got, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
            assert nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > .99999


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("fuse,compile_", [(False, False), (True, False), (False, True), (True, True)])
def test_models(version, fuse, compile_):
    torch.manual_seed(7)
    pair = models(version, True)
    state = list(pair.state_dict())
    cases = [batch(n, length, "cpu") for n, length in [(2, 3), (3, 5), (4, 2)]]
    assert len({len(data[0].cand) for data in cases}) == 3
    expected = [(step(pair, data), gradients(pair)) for data in cases]
    if compile_:
        torch._dynamo.reset()
    counters = torch._dynamo.utils.counters["stats"]
    before = counters["unique_graphs"]
    with accelerated(pair, fused_layer_norm=fuse, compile_learner=compile_):
        assert state == list(pair.state_dict())
        for i, (data, (ref, grad)) in enumerate(zip(cases, expected, strict=True)):
            out = step(pair, data)
            got = gradients(pair)
            if compile_ and not i:
                graphs = counters["unique_graphs"]
                assert graphs > before
            if compile_:
                assert counters["unique_graphs"] == graphs
            assert (ref - out).abs().max() < 1e-5
            assert (grad - got).abs().max() < 1e-5
            assert nn.functional.cosine_similarity(grad.double(), got.double(), dim=0) > .99999
            if not compile_:
                assert torch.equal(out, ref) and torch.equal(grad, got)
    assert torch.equal(step(pair, cases[0]), expected[0][0])


@pytest.mark.parametrize("version", [2, 3])
def test_save_resume(tmp_path, version):
    keys = {"compile_learner", "fused_layer_norm"}
    if version == 2:
        trainer = HistoryTrainer(small_trainer(), tmp_path / "start")
    else:
        trainer = Trainer(Borel3Config(width=32, head_dim=16, move_width=16), TrainConfig())
    assert not keys.intersection(config_dict(trainer.config))
    for enabled in (True, False):
        path = tmp_path / f"{enabled}.pt"
        trainer.save(path)
        flags = dict.fromkeys(keys, enabled)
        if version == 2:
            new = HistoryTrainer(small_trainer(updates=2), tmp_path / str(enabled),
                                 resume=path, resume_overrides=flags)
        else:
            new = Trainer.resume(path, **flags)
        assert all(getattr(new.config, k) is enabled for k in keys)
        for name in ("actor", "critic"):
            a, b = getattr(trainer, name), getattr(new, name)
            torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        trainer = new


def test_precision_guard():
    for config in (HistoryPPOConfig, TrainConfig):
        with pytest.raises(ValueError, match="FP32"):
            config(compile_learner=True, amp_bf16=True)


def test_tiny():
    output = subprocess.check_output([sys.executable, "-m", "bench.learner_fusion_bench",
                                      "--tiny", "--fused-layer-norm"], text=True)
    result = json.loads(output)
    assert result["gradient_cosine"] > .99999 and result["forward_max"] == 0


def test_resume_cli():
    from train.history_config import build_parser, resume_overrides_from_args

    args = build_parser().parse_args(["--output", "kit", "--resume", "old.pt",
                                      "--compile-learner", "--resume-set", "fused_layer_norm=false"])
    assert resume_overrides_from_args(args) == {"compile_learner": True, "fused_layer_norm": False}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs NVIDIA CUDA")
@pytest.mark.parametrize("version", [2, 3])
def test_cuda_full_width(version):
    pytest.importorskip("triton")
    torch.manual_seed(7)
    torch._dynamo.reset()
    pair = models(version, False).cuda()
    if version == 2:
        pair[0].candidate_router_triton = True
    for n in (2, 3):
        data = batch(n, n, "cuda")
        ref = step(pair, data)
        grad = gradients(pair)
        with accelerated(pair, fused_layer_norm=True, compile_learner=True):
            out = step(pair, data)
            got = gradients(pair)
        assert (out - ref).abs().max() < 1e-5
        assert nn.functional.cosine_similarity(grad.double(), got.double(), dim=0) > .99999
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        if n == 2:
            first = graphs
        else:
            assert graphs == first
