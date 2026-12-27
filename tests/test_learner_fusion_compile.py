"""Learner-only implementation switches, ragged graph reuse and exact resume."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from bench.learner_fusion_bench import batch, dynamo_counts, gradients, models, parity, step
from tests.helpers import small_trainer
from train.borel3.attention import Candidates
from train.borel3.batched import LearnerHistory, RoundView
from train.borel3.model import Borel3Config
from train.borel3.play import Table, make_engine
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
    with_summary = fuse
    shapes = [(2, 5), (3, 7), (4, 9)] if with_summary else [(2, 3), (3, 5), (4, 2)]
    if version == 2 and with_summary:
        shapes = [(4, 5), (7, 7), (11, 9)]
    cases = [batch(n, length, "cpu") for n, length in shapes]
    if with_summary:
        # The engine smoke fixture stays in round zero. Split the public
        # stream into a completed round and a current one to exercise both.
        for inputs, _ in cases:
            inputs.streams.rounds[:, inputs.streams.tokens.size(1) // 2:] = 1
            inputs.round_index.fill_(1)
            if version == 2:
                # Vary decisions per public context as in a learner batch.
                inputs.match_index.remainder_(2 if len(inputs.obs) == 4 else 3)
                inputs.one_decision_per_stream = False
    assert len({len(data[0].cand) for data in cases}) == 3
    expected = [(step(pair, data), gradients(pair)) for data in cases]
    if compile_:
        torch._dynamo.reset()
    before, breaks, recompiles = dynamo_counts()
    with accelerated(pair, fused_layer_norm=fuse, compile_learner=compile_):
        assert state == list(pair.state_dict())
        for data, (ref, grad) in zip(cases, expected, strict=True):
            out = step(pair, data)
            got = gradients(pair)
            if compile_:
                # One fullgraph per stack, including the critic. A missing
                # stack, an extra FFN graph or a shape guard all fail here.
                graphs, end_breaks, end_recompiles = dynamo_counts()
                assert graphs - before == (6 if version == 2 else 3) + int(with_summary)
                assert end_breaks == breaks
                assert end_recompiles == recompiles
            assert (ref - out).abs().max() < 1e-5
            assert (grad - got).abs().max() < 1e-5
            assert nn.functional.cosine_similarity(grad.double(), got.double(), dim=0) > .99999
            if not compile_:
                assert torch.equal(out, ref) and torch.equal(grad, got)
    assert torch.equal(step(pair, cases[0]), expected[0][0])


@pytest.mark.skipif(not torch.__version__.startswith("2.11."), reason="2.11 Triton scheduler")
def test_inductor_211_encode_stream(monkeypatch):
    """Exercise the real SIMD tiling decision from job 27863 without a GPU."""
    from torch._inductor import config
    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.utils import sympy_product
    from train.common.learner_fusion import _BLOCKS, _compiled
    from train.public_history import TOKEN_DIM

    class Scheduled(BaseException):
        """Stop before emitting device code. Inductor wraps ordinary exceptions."""

    def inspect_schedule(self, features):
        # The scheduler expanded E*(L+1) but the post-reduction body did not.
        if features.reduction_numel == 128:
            for node in features.scheduler_nodes():
                size = sympy_product(node._body.sizes[0])
                if (not node.is_reduction() and size != features.numel
                        and size.expand() == features.numel):
                    assert not config.triton.coalesce_tiling_analysis
                    raise Scheduled

    torch._dynamo.reset()
    actor = models(2, False)[0]
    actor.causal_sdpa = True
    encode = _compiled.__wrapped__(type(actor).encode_stream, "cuda",
                                   _BLOCKS["HistoryActor"]["encode_stream"])
    tokens = torch.zeros(6, 163, TOKEN_DIM, dtype=torch.uint8)
    rounds = torch.zeros(6, 163, dtype=torch.long)
    monkeypatch.setattr(SIMDScheduling, "codegen_node_schedule", inspect_schedule)
    with config.patch({"cpu_backend": "triton", "force_disable_caches": True,
                       "triton.coalesce_tiling_analysis": True}):
        with pytest.raises(Scheduled):
            encode(actor, tokens, rounds, torch.ones_like(rounds), torch.full((6,), 163))
        assert config.triton.coalesce_tiling_analysis


def test_borel2_long_history_compile():
    """Run the seven learner graphs through round planning and backward."""
    from dataclasses import replace
    from train.history_model import HistoryActor

    torch.manual_seed(7)
    torch._dynamo.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pair = models(2, True)
    # Keep the real public encoder and shrink the other stacks.
    actor = HistoryActor(replace(pair[0].config, width=128, layers=4))
    actor.causal_sdpa = actor.batched_match_attention = True
    pair[0] = actor
    pair.to(device)
    before, breaks, recompiles = dynamo_counts()
    for matches, rows, length in ((2, 64, 34), (3, 128, 326), (4, 256, 652)):
        data = batch(rows, 3, device)
        inputs, _ = data
        # Repeat public events to synthesize two rounds per match.
        streams = inputs.streams
        index = torch.arange(length, device=device) % streams.tokens.size(1)
        streams.tokens = streams.tokens[:matches].index_select(1, index)
        streams.phases = streams.phases[:matches].index_select(1, index)
        streams.rounds = torch.zeros_like(streams.phases)
        streams.rounds[:, length // 2:] = 1
        streams.lengths = torch.full((matches,), length, device=device)
        inputs.match_index.remainder_(matches)
        inputs.prefix.fill_(length)
        inputs.round_index.fill_(1)
        ref = step(pair, data)
        grad = gradients(pair)
        with accelerated(pair, fused_layer_norm=False, compile_learner=True):
            out = step(pair, data)
        assert dynamo_counts() == (before + 7, breaks, recompiles)
        got = gradients(pair)
        if device == "cpu":
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got, grad, atol=1e-5, rtol=1e-5)
        assert (ref - out).abs().max() < 5e-5
        assert nn.functional.cosine_similarity(grad.double(), got.double(), dim=0) > .99999


@pytest.mark.parametrize("version", [2, 3])
def test_single_match_tail(version, monkeypatch):
    from functools import lru_cache
    from train.common import learner_fusion

    torch.manual_seed(7)
    torch._dynamo.reset()
    pair = models(version, True)
    calls = []
    compile_fn = torch.compile

    def tracked(method, **options):
        # Exercise Dynamo guards without repeating test_models' AOT compilation.
        options["backend"] = "eager"
        compiled = compile_fn(method, **options)

        def run(module, *args, **kwargs):
            calls.append((type(module).__name__, method.__name__))
            return compiled(module, *args, **kwargs)
        return run

    # Keep the instrumented wrappers local to this test.
    monkeypatch.setattr(torch, "compile", tracked)
    local_cache = lru_cache(None)(learner_fusion._compiled.__wrapped__)
    monkeypatch.setattr(learner_fusion, "_compiled", local_cache)
    cases = []
    for matches, rows in ((3, 12), (1, 6 if version == 2 else 1), (2, 10)):
        data = batch(rows, 7, "cpu")
        inputs = data[0]
        inputs.streams.rounds[:, 3:] = 1
        inputs.round_index.fill_(1)
        inputs.match_index.remainder_(matches)
        inputs.one_decision_per_stream = False
        cases.append((data, step(pair, data), gradients(pair)))

    # One event specializes the encoder. BOS alone also specializes its readers.
    for events in (1, 0):
        data = batch(12, events, "cpu")
        data[0].match_index.remainder_(3)
        cases.append((data, step(pair, data), gradients(pair)))

    before, breaks, recompiles = dynamo_counts()
    with accelerated(pair, fused_layer_norm=False, compile_learner=True):
        for i, (data, ref, grad) in enumerate(cases):
            calls.clear()
            out = step(pair, data)
            got = gradients(pair)
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got, grad, atol=1e-5, rtol=1e-5)
            if i == 0:
                normal = calls.copy()
                assert len(set(normal)) == (7 if version == 2 else 4)
            elif i == 1:
                assert torch.equal(out, ref)
                if version == 2:
                    assert torch.equal(got, grad)
                # Two encoded rounds, one completed round and one decoder context.
                assert set(calls) == ({
                    ("HistoryActor", "encode_stream"), ("RankFieldPrivateEncoder", "forward"),
                    ("HistoryCritic", "forward"),
                } if version == 2 else set())
            elif i == 2:
                assert calls == normal
            assert dynamo_counts() == (before + len(normal), breaks, recompiles)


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
        assert config(compile_learner=True, amp_bf16=True).amp_bf16
        with pytest.raises(ValueError, match="FP32"):
            config(fused_layer_norm=True, amp_bf16=True)
        with pytest.raises(ValueError, match="fp8_ffn"):
            config(compile_learner=True, fp8_ffn=True)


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
    for n in (2, 3, 4):
        data = batch(n, n, "cuda")
        ref = step(pair, data)
        grad = gradients(pair)
        with accelerated(pair, fused_layer_norm=True, compile_learner=True):
            out = step(pair, data)
            got = gradients(pair)
        assert (out - ref).abs().max() < 5e-5
        assert nn.functional.cosine_similarity(grad.double(), got.double(), dim=0) > .99999
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        if n == 2:
            first = graphs
        else:
            assert graphs == first


def test_policy_metrics_use_each_legal_list():
    ref = torch.tensor([-.4, -1.1, -2., -.2, 1., 1.])
    out = ref.clone()
    out[-1] += 1.14e-5
    grad = torch.ones(3)
    offsets = torch.tensor([0, 2, 4])
    report = parity(ref, out, offsets, grad, grad)
    assert report["argmax_flips"] == report["tv_mean"] == 0
    assert 1e-5 < report["p999_abs_diff"] <= report["max_abs_diff"] < 5e-5
    out[2:4] = ref[2:4].flip(0)
    report = parity(ref, out, offsets, grad, grad)
    assert report["argmax_flips"] == 1 and report["tv_mean"] > 0


def test_attention_fake_forward_and_backward():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from train.common.compiled_attention import grid, router, tiled

    with FakeTensorMode():
        def check(op, shapes, args, expected):
            inputs = [torch.empty(shape, requires_grad=True) for shape in shapes]
            out, stats = op(*inputs, *args)
            assert out.shape == expected and not stats.requires_grad
            assert stats.shape == (expected[:-1] + (2,) if op is tiled else expected[:-1])
            for x, g in zip(inputs, torch.autograd.grad(out.sum(), inputs), strict=True):
                assert g.shape == x.shape and g.device == x.device and g.dtype == x.dtype

        board, moves = (3, 8, 8, 48), (76, 8, 48)
        rows, offsets, index = torch.arange(76), torch.arange(4), torch.arange(3)
        for a, b in ((board, moves), (moves, board)):
            check(router, (a, b, b), (offsets, rows, True, True), a)
        q, k = (3, 8, 32), (3, 5, 32)
        pos = torch.empty(3, 5, dtype=torch.long)
        for review in (False, True):
            check(grid, (q, k, k), (pos, index, index, index, offsets, index,
                                    review, True, True, False), (3, 8, 4, 32) if review else q)
        q, k = (3, 2, 4, 8), (15, 2, 8)
        check(tiled, (q, k, k, (3, 2, 4, 5)), (None, None, None, 5, 0, False, False), q)
        check(tiled, (q, k, k), (pos.bool(), index, index, index, 9, 4, True, False), q)


def test_projected_borel3_stack():
    """Packed training reads projected public states and returns early boards."""
    torch._dynamo.reset()
    torch.manual_seed(7)
    actor = models(3, True)[0]
    before, breaks, recompiles = dynamo_counts()
    for n, length in ((2, 3), (3, 5), (4, 2)):
        data, _ = batch(n, length, "cpu")
        rows = data.rows
        layout = Candidates.packed(data.offsets, rows, int(data.counts.max()))
        memory = torch.randn(n, length, 6, 64, requires_grad=True)
        visible = torch.ones(n, length, dtype=torch.bool)

        def score():
            boards = []
            outputs = actor._score(data.obs, data.cand, rows, layout, memory.unbind(2),
                                   visible, (1, 2), projected=True, boards=boards)
            assert len(boards) == 2 and list(outputs) == [2]
            logp = outputs[2].log_probs
            grad, = torch.autograd.grad(logp.sum() + boards[0].square().mean(), memory)
            return logp, grad

        expected = score()
        with accelerated(actor, fused_layer_norm=False, compile_learner=True):
            torch.testing.assert_close(score(), expected, atol=1e-5, rtol=1e-5)
        assert dynamo_counts() == (before + 1, breaks, recompiles)


def test_borel3_initial_prefix_padding():
    actor = models(3, True)[0]
    stream = Table.new(make_engine(), 123).stream
    view = RoundView.current(stream, 1, 0, 0)
    rows = np.arange(2)
    empty = np.zeros(2, dtype=np.int64)

    def read():
        return LearnerHistory(actor.history, [view], empty, empty).read(rows)

    ref, mask = read()
    with accelerated(actor, fused_layer_norm=False, compile_learner=True):
        got, valid = read()
    assert mask.tolist() == [[True], [True]]
    assert valid.tolist() == [[True, False], [True, False]]
    for x, y in zip(ref, got, strict=True):
        torch.testing.assert_close(x[mask], y[valid], atol=0, rtol=0)
    assert read()[1].shape == mask.shape


def test_precision_aware_parity_checks():
    from bench.learner_fusion_bench import parity_checks, thresholds

    # One close pair, one clear pair at the boundary, one forced action.
    logits = [torch.tensor([0., .0001]), torch.tensor([.125, 0.]), torch.zeros(1)]
    ref = torch.cat([x.log_softmax(0) for x in logits] + [torch.zeros(3)])
    out = ref.clone()
    out[:2] = ref[:2].flip(0)
    offsets = torch.tensor([0, 2, 4, 5])
    grad = torch.ones(3)
    report = parity(ref, out, offsets, grad, grad * 1.005, tie_margin=.125)
    assert report["argmax_flips"] == report["non_tie_count"] == 1
    assert report["non_tie_argmax_flips"] == 0
    assert report["grad_rel_l2"] == pytest.approx(.005)
    assert report["policy_p99"] == pytest.approx(.0001, abs=1e-7)
    assert all(parity_checks(report, thresholds(True, tie_margin=.125)).values())
    ieee = parity_checks(report, thresholds(False))
    assert not ieee["argmax_flips"] and not ieee["grad_rel_l2"]
    out[2:4] = ref[2:4].flip(0)
    report = parity(ref, out, offsets, grad, grad, tie_margin=.125)
    assert report["argmax_flips"] == 2
    assert not parity_checks(report, thresholds(True, tie_margin=.125))["non_tie_argmax_flips"]
    assert thresholds(True) == dict(max_diff_tol=.02, min_grad_cosine=.999, max_tv_mean=.001,
                                    max_grad_rel_l2=.01, max_non_tie_flips=0, tie_margin=.05)
    assert thresholds(False) == dict(max_diff_tol=.0005, min_grad_cosine=.9999, max_tv_mean=.0001,
                                     max_grad_rel_l2=.001, max_flips=0, tie_margin=.05)


def test_parity_cli_overrides(monkeypatch, capsys):
    from bench import learner_fusion_bench as bench

    args = ["bench", "--tiny", "--max-diff-tol", "0.00005", "--max-grad-rel-l2", "0",
            "--min-grad-cosine", ".99", "--max-tv-mean", "0", "--tie-margin", ".125"]
    monkeypatch.setattr(sys, "argv", args)
    original = bench.parity

    def mismatch(*values):
        return {**original(*values), "max_abs_diff": .0001}

    monkeypatch.setattr(bench, "parity", mismatch)
    with pytest.raises(SystemExit, match="parity check failed"):
        bench.main()
    result = json.loads(capsys.readouterr().out)
    assert result["thresholds"] == dict(max_diff_tol=5e-5, min_grad_cosine=.99, max_tv_mean=0,
                                        max_grad_rel_l2=0, max_flips=0, tie_margin=.125)
    assert result["checks"] == dict(max_abs_diff=False, grad_cosine=True, tv_mean=True,
                                    grad_rel_l2=True, argmax_flips=True)
    assert not result["parity_passed"]
    for key in ("max_diff_tol", "min_grad_cosine", "max_tv_mean", "max_grad_rel_l2", "tie_margin"):
        with pytest.raises(ValueError):
            bench.thresholds(True, **{key: float("nan")})


@pytest.mark.parametrize("version", [2, 3])
def test_compiled_bf16_projections(version):
    from dataclasses import replace
    from train.borel3.model import Borel3Actor
    from train.common import precision
    from train.common.critic import HistoryCritic
    from train.history_model import HistoryActor

    torch.manual_seed(5)
    torch._dynamo.reset()
    pair = models(version, True)
    # Cross the actual BF16 eligibility threshold, including packed router K/V.
    if version == 2:
        pair[0] = HistoryActor(replace(pair[0].config, candidate_router_width=192))
    else:
        pair[0] = Borel3Actor(Borel3Config(width=192, head_dim=32))
    pair[1] = HistoryCritic(replace(pair[1].config, critic_rank_width=192))
    data = batch(2, 3, "cpu")
    ieee = step(pair, data)
    mode = precision.Precision(amp_bf16=True)
    precision.prepare(mode, pair)
    with precision.scope(mode):
        ref = step(pair, data)
        grad = gradients(pair)
        assert not torch.equal(ieee, ref)
        before, breaks, _ = dynamo_counts()
        with accelerated(pair, fused_layer_norm=False, compile_learner=True):
            out = step(pair, data)
            got = gradients(pair)
        assert dynamo_counts()[:2] == (before + (6 if version == 2 else 3), breaks)
        assert out.dtype == got.dtype == torch.float32
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got, grad, atol=1e-5, rtol=1e-5)
    assert not any(hasattr(m, "_learner_precision") for m in pair.modules())
    assert torch.equal(step(pair, data), ieee)
