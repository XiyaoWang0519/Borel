"""Selective projections, complete decisions, replay parity and masked VJPs."""
from dataclasses import replace
import json

import pytest
import torch
from torch import nn

from bench.history_steady_breakdown import fresh_borel2_config
from bench.precision_gate import fixture, stress
from tests.helpers import CUDA, small_trainer
from train.borel3.attention import Candidates, Layer
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.ppo import TrainConfig, Trainer
from train.common import precision
from train.common.segments import segment_entropy
from train.history_config import build_parser, config_dict, config_from_args, parse_resume_overrides
from train.history_losses import clipped_surrogate
from train.history_model import fresh_player
from train.history_ppo import HistoryTrainer

pytestmark = pytest.mark.usefixtures("single_thread", "no_tf32")
BF = precision.Precision(amp_bf16=True)


def test_projection_and_fp32_reductions():
    torch.manual_seed(43)
    model = nn.Sequential(nn.Linear(192, 384), nn.ReLU(inplace=True), nn.LayerNorm(384),
                          nn.Linear(384, 128))
    x = torch.randn(3, 4, 192, requires_grad=True)
    expected = model(x)
    precision.prepare(BF, model)
    assert "forward" not in vars(model[-1])
    with precision.scope(BF):
        y = model[0](x)
        a = model[0]
        ref = (x.bfloat16() @ a.weight.bfloat16().t()).float() + a.bias
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        g = torch.randn_like(y)
        dx, dw, db = torch.autograd.grad(y, (x, a.weight, a.bias), g)
        torch.testing.assert_close(dx, g @ a.weight)
        torch.testing.assert_close(dw, g.flatten(0, 1).t() @ x.flatten(0, 1))
        torch.testing.assert_close(db, g.flatten(0, 1).sum(0))
        assert model(x).dtype == torch.float32
    assert precision.current() == precision.Precision()
    assert torch.equal(model(x), expected)


def test_history_precision_resume(tmp_path):
    flags = {k: True for k in precision.FLAGS}
    assert not flags.keys() & config_dict(small_trainer()).keys()
    parsed = config_from_args(build_parser().parse_args(
        ["--output", "x", "--amp-bf16", "--fp8-ffn", "--fast-masked-attention"]))
    assert all(getattr(parsed, key) for key in flags)
    trainer = HistoryTrainer(small_trainer(**flags), tmp_path)
    assert trainer.precision == BF
    assert flags.items() <= json.loads((tmp_path / "manifest.json").read_text())["config"].items()
    assert flags.items() <= trainer.payload()["config"].items()
    restored = HistoryTrainer(small_trainer(updates=2), tmp_path, resume=trainer.save(),
                              resume_overrides=parse_resume_overrides(["amp_bf16=false"]))
    assert not restored.precision.amp_bf16 and restored.config.fp8_ffn


def test_borel3_precision_resume(tmp_path):
    path = tmp_path / "player.pt"
    trainer = Trainer(Borel3Config(width=32, head_dim=16, move_width=16), TrainConfig())
    trainer.save(path)
    assert not set(precision.FLAGS).intersection(torch.load(path, weights_only=False)["config"])
    restored = Trainer.resume(path, amp_bf16=True, fp8_ffn=True)
    assert restored.precision == BF
    restored.save(path)
    assert Trainer.resume(path).config.amp_bf16
    with pytest.raises(ValueError, match="precision"):
        Trainer.resume(path, fast=True)


@pytest.mark.parametrize("version", [2, 3])
def test_complete_actor_critic_step(version):
    cfg = replace(fresh_borel2_config(32, 1, 2, 32, 17), candidate_router_width=192,
                  critic_rank_width=192)
    actor, critic = fresh_player(cfg.policy_config(), 17)
    if version == 3:
        actor = Borel3Actor(Borel3Config(width=192, head_dim=32, feedback=True))
    inputs, hidden = fixture(torch.device("cpu"), 3)
    params = [*actor.parameters(), *critic.parameters()]
    opt = torch.optim.Adam(params)
    seen = []
    def capture(module, args, out):
        seen.append((args[0].dtype, out.dtype))
    for mod in [*actor.modules(), *critic.modules()]:
        if isinstance(mod, nn.LayerNorm):
            mod.register_forward_hook(capture)
    def forward():
        result = actor(inputs)
        p = result if version == 2 else result.log_probs
        v = critic(inputs.obs, hidden)
        return p, v
    def backward():
        logp, value = forward()
        assert len(logp) == len(inputs.cand)
        adv = torch.linspace(-1, 1, inputs.decisions)
        loss, ratio, diff = clipped_surrogate(logp[inputs.offsets[:-1]], old, adv, .2, None)
        entropy = segment_entropy(logp, inputs.rows, inputs.decisions)
        assert all(t.dtype == torch.float32 for t in (logp, value, loss, ratio, diff, entropy))
        (loss - .01 * entropy.mean() + (value - adv).square().mean()).backward()
        return logp.detach(), torch.cat([p.grad.flatten() for p in params if p.grad is not None])
    with torch.no_grad():
        old = forward()[0][inputs.offsets[:-1]]
    ref, grad = backward()
    opt.zero_grad(set_to_none=True)
    precision.prepare(BF, actor, critic)
    with precision.scope(BF):
        index, recorded = actor.act(inputs, greedy=True)
        actual, mixed_grad = backward()
        torch.testing.assert_close(recorded, actual[inputs.offsets[:-1] + index], atol=1e-5, rtol=0)
        torch.testing.assert_close(actual, ref, atol=.02, rtol=.01)
        assert torch.cosine_similarity(grad, mixed_grad, dim=0) > .97
        opt.step()
    assert set(seen) == {(torch.float32, torch.float32)}
    assert all(p.dtype == torch.float32 and (p.grad is None or p.grad.dtype == torch.float32)
               for p in params)
    assert all(t.dtype == torch.float32 for state in opt.state.values() for t in state.values())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_extreme_masked_vjp(device):
    with precision.scope(precision.Precision(True, True)):
        for check in stress(torch.device(device), 129).values():
            assert max(check["output"], *check["vjp"]) < .03


@CUDA
@pytest.mark.parametrize("balance", [True, False])
def test_ragged_private_cuda(balance):
    torch.manual_seed(14)
    layer = Layer(64, 2).cuda()
    inputs = [torch.randn(*shape, device="cuda", requires_grad=True)
              for shape in [(3, 64, 64), (3, 37, 64), (306, 128)]]
    x, history, moves = inputs
    mask = torch.arange(37, device="cuda") < torch.tensor([2, 7, 37], device="cuda")[:, None]
    layout = Candidates.layout(torch.tensor([0, 1, 6, 306], device="cuda"), 306, 64)
    g = torch.randn_like(x)
    def run():
        y = layer.private(x, history, mask, moves, layout, balance)
        return (y, *torch.autograd.grad(y, inputs, g))
    ref = run()
    with precision.scope(precision.Precision(fast_masked_attention=True)):
        for a, b in zip(run(), ref, strict=True):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)


@CUDA
def test_cuda_ffn_row_scaling_and_fallback():
    mode = precision.resolve(precision.Precision(True, False, True), torch.device("cuda"))
    assert mode.fp8_ffn == (torch.cuda.get_device_capability() >= (8, 9))
    x = torch.randn(21, 384, device="cuda", requires_grad=True)
    weight = torch.randn(1536, 384, device="cuda", requires_grad=True)
    with precision.scope(mode):
        y = precision.linear(x, weight, ffn=True)
        part = precision.linear(x[:5], weight, ffn=True)
        torch.testing.assert_close(y[:5], part, atol=.001, rtol=.001)
        assert y.dtype == torch.float32
        assert (y - x @ weight.t()).norm() / y.norm() < .07
        y.square().mean().backward()
        assert weight.grad.dtype == x.grad.dtype == torch.float32


@CUDA
def test_cuda_router_projection_and_fused_hidden():
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs BF16 tensor cores")
    from train.history_candidate_ffn import _activation
    from train.history_candidate_router import CandidateBoardRouter
    from train.history_grouped_router import _Projection

    torch.manual_seed(27)
    router = CandidateBoardRouter(192, 192, 384, rounds=1, negative_slope=.01).cuda()
    precision.prepare(BF, router)
    x = torch.randn(131, 192, device="cuda", requires_grad=True)
    state = torch.randn(3, 192, device="cuda", requires_grad=True)
    rows = torch.tensor([0] + [1] * 65 + [2] * 65, device="cuda")
    offsets = torch.tensor([0, 1, 66, 131], device="cuda")
    grad = torch.randn(len(x), device="cuda")
    def run(triton):
        y = router(state, x, rows, offsets=offsets, use_triton=triton)
        return y, *torch.autograd.grad(y, (state, x), grad)
    with precision.scope(BF):
        for result, ref in zip(run(True), run(False), strict=True):
            assert (result - ref).norm() / ref.norm() < .03
        projection = _Projection([1, 0], [(0, 7), (7, len(x))], x.device, 64)
        w = torch.randn(2, 384, 192, device="cuda")
        b = torch.randn(2, 384, device="cuda")
        y = projection(x, w, b)
        ref = torch.cat([precision.linear(x[:7], w[1], b[1]), precision.linear(x[7:], w[0], b[0])])
        torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-4)
        layer = router.rounds[0].cand_ffn[0]
        hidden = _activation(y, layer.weight, layer.bias)
        torch.testing.assert_close(hidden, torch.nn.functional.leaky_relu(layer(y), .01),
                                   rtol=1e-4, atol=1e-4)


def test_gradient_stats_named_fp64():
    from bench.precision_gate import gradient, gradient_stats

    model = nn.Linear(1024, 1024)
    model.weight.grad = torch.randn_like(model.weight)
    original = gradient(model)
    model.weight.grad.mul_(-2)
    stats = gradient_stats(original, original)
    assert stats["cosine"] == pytest.approx(1., abs=1e-12)
    assert stats["rel_l2"] == 0 and stats["none_grads"] == ["bias"]
    stats = gradient_stats(gradient(model), original)
    assert stats["cosine"] == pytest.approx(-1., abs=1e-12)
    assert stats["rel_l2"] == pytest.approx(3., abs=1e-12)
    with pytest.raises(ValueError, match="missing=.*bias"):
        gradient_stats({"weight": original["weight"]}, original)
    with pytest.raises(ValueError, match="bias: None gradient in reference"):
        gradient_stats(dict(original, bias=torch.zeros(1024)), original)
    with pytest.raises(ValueError, match="weight: gradient shape"):
        gradient_stats(dict(original, weight=original["weight"].flatten()), original)


def test_gradient_stats_bounds_and_order():
    from bench.precision_gate import gradient_stats

    rng = torch.Generator().manual_seed(17)
    for _ in range(20):
        x, y = torch.randn(2, 41, 23, generator=rng).transpose(1, 2)
        ref = {"x": x, "y": y}
        for scale in (-1., 1., 1e-25, 1e25):
            stats = gradient_stats({"y": y * scale, "x": x * scale}, ref)
            assert -1 <= stats["cosine"] <= 1
            assert stats["cosine"] == pytest.approx(1. if scale > 0 else -1., abs=1e-12)
        stats = gradient_stats({"x": y, "y": -x}, ref)
        assert -1 <= stats["cosine"] <= 1
        assert stats["cosine"] == pytest.approx(0., abs=1e-12)
        assert stats["rel_l2"] == pytest.approx(2**.5, abs=1e-12)
