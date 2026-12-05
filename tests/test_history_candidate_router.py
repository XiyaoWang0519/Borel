"""Candidate-board router contracts (loop-transformer-plan §§4.2–4.5, 5.1)."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from train.history_candidate_router import (
    CandidateBoardRound,
    CandidateBoardRouter,
    feedback_attention,
    report_attention,
    require_router_triton,
    router_parameter_dict,
    router_parameters,
    router_triton_available,
    run_candidate_board_router_params,
    segment_softmax_nd,
    validate_router,
)


DEVICES = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS unavailable")),
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
]
SMALL = dict(state_width=19, action_width=11, width=24, heads=4, slots=3,
             rounds=4, negative_slope=0.01)


def _sample(device="cpu"):
    # Interleaved candidates, including a decision with no legal rows.
    torch.manual_seed(421)
    rows = torch.tensor([4, 0, 1, 4, 2, 0, 4, 2, 0, 2, 1, 4], device=device)
    state = torch.randn(5, SMALL["state_width"], device=device)
    actions = torch.randn(len(rows), SMALL["action_width"], device=device)
    return state, actions, rows


def _segment_reference(scores, rows, count):
    # Independent dense softmax, with inverse permutation restoring original order.
    groups = [(rows == i).nonzero().flatten() for i in range(count)]
    order = torch.cat(groups)
    return torch.cat([F.softmax(scores[g], dim=0) for g in groups])[order.argsort()]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("counts", [(4, 0, 7, 1), (1, 0, 5000)])
def test_segment_softmax_nd_matches_reference_and_permutation(device, counts):
    torch.manual_seed(13)
    rows = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    rows = rows[torch.randperm(len(rows))].to(device)
    scores = (torch.randn(len(rows), 3, 4, device=device) * 8).requires_grad_()
    # Both a very large offset and tied maxima are benign.
    with torch.no_grad():
        scores[:, 0, 0] = 1000.
    upstream = torch.randn_like(scores)
    actual = segment_softmax_nd(scores, rows, len(counts))
    expected = _segment_reference(scores, rows, len(counts))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual_grad, = torch.autograd.grad(actual, scores, upstream)
    expected_grad, = torch.autograd.grad(expected, scores, upstream)
    assert torch.isfinite(actual_grad).all()
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)
    perm = torch.randperm(len(rows), device=device)
    perm_scores = scores.detach()[perm].requires_grad_()
    perm_out = segment_softmax_nd(perm_scores, rows[perm], len(counts))
    perm_grad, = torch.autograd.grad(perm_out, perm_scores, upstream[perm])
    torch.testing.assert_close(perm_out[perm.argsort()], actual, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(perm_grad[perm.argsort()], actual_grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count", [0, 3])
def test_segment_empty(device, count):
    scores = torch.empty((0, 3, 4), device=device, requires_grad=True)
    rows = torch.empty(0, dtype=torch.long, device=device)
    out = segment_softmax_nd(scores, rows, count)
    assert (out.shape, out.dtype, out.device) == (scores.shape, scores.dtype, scores.device)
    out.sum().backward()
    assert scores.grad is not None and scores.grad.numel() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(6,), (6, 3)])
def test_segment_dtype_and_nd(dtype, shape):
    rows = torch.tensor([1, 0, 1, 2, 0, 2])
    scores = torch.randn(shape).to(dtype).requires_grad_()
    result = segment_softmax_nd(scores, rows, 4)
    assert result.dtype == dtype
    expected = _segment_reference(scores.float(), rows, 4).to(dtype)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert torch.isfinite(scores.grad).all()


@pytest.mark.parametrize("share_rounds", [False, True])
def test_zero_gates_are_strict_identity(share_rounds):
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL, share_rounds=share_rounds)
    with torch.no_grad():
        router.g_b.zero_()
        router.g_x.zero_()
        cand_0 = router.cand_in_proj(actions) + router.state_to_cand(state)[rows]
        expected = router.coda_norm(cand_0)
        logits, features = router(state, actions, rows, return_features=True)
    assert torch.equal(features, expected)
    assert torch.equal(logits, router.score_head(expected).squeeze(-1))


@pytest.mark.parametrize("share_rounds", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_final_board_gate_receives_policy_gradient(share_rounds, device):
    state, actions, rows = _sample(device)
    router = CandidateBoardRouter(**SMALL, share_rounds=share_rounds).to(device)
    logits = router(state, actions, rows)
    probs = segment_softmax_nd(logits, rows, len(state))
    # Policy gradient of selected moves, nonzero advantages.
    loss = -(probs[[0, 1, 2, 4]].log() * probs.new_tensor([1., -1., 2., 0.5])).sum()
    loss.backward()
    assert torch.isfinite(router.g_b.grad).all()
    assert router.g_b.grad[-1].abs().max() > 1e-8
    assert torch.isfinite(router.g_x.grad).all()


@pytest.mark.parametrize("width,share_rounds,expected_count", [
    (256, False, 8_662_017), (256, True, 3_128_201),
    (384, False, 18_547_201), (384, True, 6_117_705),
])
def test_round_structure_and_exact_parameter_count(width, share_rounds, expected_count):
    router = CandidateBoardRouter(512, 128, width, 8, 8, 4, share_rounds, 0.01)
    params = router_parameter_dict(router)
    assert tuple(map(id, router_parameters(router))) == tuple(map(id, params.values()))
    assert sum(p.numel() for p in params.values()) == expected_count
    # §4.3's rounded quadratic estimate plus exact linear biases and LayerNorms.
    round_count = 28 * width**2 + 36 * width + 12 * (width // 8)
    if share_rounds:
        assert router.rounds is None
        assert isinstance(router.shared_round, CandidateBoardRound)
        for name in ("alpha_b", "alpha_x"):
            torch.testing.assert_close(params[name].sigmoid(), torch.full((4,), 0.1))
        assert sum(p.numel() for p in router.shared_round.parameters()) == round_count
    else:
        assert router.shared_round is None and router.alpha_b is None and router.alpha_x is None
        assert not {"alpha_b", "alpha_x"} & params.keys()
        assert isinstance(router.rounds, nn.ModuleList) and len(router.rounds) == 4
        assert len({id(r.q_proj_b.weight) for r in router.rounds}) == 4
        assert all(sum(p.numel() for p in r.parameters()) == round_count for r in router.rounds)
    assert torch.equal(router.g_b, torch.full((4, width), 0.1))
    assert torch.equal(router.g_x, torch.full((4, width), 0.1))
    assert torch.count_nonzero(router.score_head[-1].bias) == 0
    assert router.score_head[-1].weight.abs().max() <= 0.01 / width**0.5


@pytest.mark.parametrize("share_rounds", [False, True])
def test_candidate_permutation_equivariance(share_rounds):
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL, share_rounds=share_rounds)
    # Shuffle globally, also permuting candidates across decision boundaries.
    perm = torch.randperm(len(rows))
    logits, features = router(state, actions, rows, return_features=True)
    shuffled = router(state, actions[perm], rows[perm], return_features=True)
    torch.testing.assert_close(shuffled[0], logits[perm], atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(shuffled[1], features[perm], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_variable_steps_forward_backward_and_active_prefix(device):
    state, actions, rows = _sample(device)
    state.requires_grad_()
    actions.requires_grad_()
    router = CandidateBoardRouter(**SMALL, share_rounds=True).to(device)
    separate = copy.deepcopy(router)
    # Decision 3 (no candidates) requires 2 rounds. A 1-candidate decision
    # would be valid too; the selected schedule intentionally mixes depths.
    k_vec = torch.tensor([2, 4, 3, 2, 4], dtype=torch.uint8, device=device)
    calls = []

    def record(_module, args):
        calls.append((len(args[0]), len(args[1]), args[4].detach().cpu().tolist()))

    hook = router.shared_round.register_forward_pre_hook(record)
    logits, features = router(state, actions, rows, loop_steps=k_vec, return_features=True)
    hook.remove()
    assert [(n, c) for n, c, _ in calls] == [(5, 12), (5, 12), (3, 9), (2, 6)]
    # Stable sorting of candidates by the descending decision-depth order.
    assert calls[0][2] == [0]*2 + [1]*4 + [2]*3 + [3]*3

    ref_state = state.detach().clone().requires_grad_()
    ref_actions = actions.detach().clone().requires_grad_()
    out, feats, groups = [], [], []
    for i, k in enumerate(k_vec.tolist()):
        idx = (rows == i).nonzero().flatten()
        if len(idx):
            l, f = separate(ref_state[i:i+1], ref_actions[idx], torch.zeros_like(idx),
                            loop_steps=k, return_features=True)
            out.append(l)
            feats.append(f)
            groups.append(idx)
    inv = torch.cat(groups).argsort()
    expected, expected_features = torch.cat(out)[inv], torch.cat(feats)[inv]
    torch.testing.assert_close(logits, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(features, expected_features, atol=2e-6, rtol=1e-5)

    # Exercise gradients through logits AND post-router auxiliary features.
    upstream = torch.randn_like(logits)
    feature_upstream = torch.randn_like(features)
    (logits.mul(upstream).sum() + features.mul(feature_upstream).sum()).backward()
    (expected.mul(upstream).sum() + expected_features.mul(feature_upstream).sum()).backward()
    for actual, ref in [(state.grad, ref_state.grad), (actions.grad, ref_actions.grad),
                        *((p.grad, q.grad) for p, q in zip(router.parameters(), separate.parameters()))]:
        assert actual is not None and torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref, atol=5e-6, rtol=2e-5)


def test_variable_steps_only_empty_decision_survives():
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL, share_rounds=True)
    steps = torch.tensor([2, 2, 2, 4, 2])
    logits = router(state, actions, rows, loop_steps=steps)
    torch.testing.assert_close(logits, router(state, actions, rows, loop_steps=2),
                               atol=1e-7, rtol=1e-5)
    logits.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())


@pytest.mark.parametrize("k", [6, 8])
def test_extrapolation_clamps_gate_and_injection(k):
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL, share_rounds=True)
    with torch.no_grad():
        # Distinct learned gates and alphas make index-clamping errors observable.
        for param in (router.g_b, router.g_x, router.alpha_b, router.alpha_x):
            param.copy_(torch.randn_like(param) * 0.2)
    extended = CandidateBoardRouter(**{**SMALL, "rounds": k}, share_rounds=True)
    params = router_parameter_dict(router)
    extended.load_state_dict({
        name: p[torch.arange(k).clamp(max=3)] if name in ("g_b", "g_x", "alpha_b", "alpha_x")
        else p for name, p in params.items()})
    actual = router(state, actions, rows, loop_steps=k)
    torch.testing.assert_close(actual, extended(state, actions, rows), atol=0, rtol=0)
    actual.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())


@pytest.mark.parametrize("share_rounds", [False, True])
@pytest.mark.parametrize("bad", [True, 0, -1, 2.0, torch.tensor(4),
                                 torch.ones(5, 1, dtype=torch.long),
                                 torch.ones(4, dtype=torch.long),
                                 torch.full((5,), 4.), torch.ones(5, dtype=torch.bool),
                                 torch.tensor([4, 4, 0, 4, 4])])
def test_invalid_loop_steps(share_rounds, bad):
    router = CandidateBoardRouter(**SMALL, share_rounds=share_rounds)
    with pytest.raises(ValueError, match="loop_steps"):
        router(*_sample(), loop_steps=bad)


@pytest.mark.parametrize("bad", [2, 6, 8, torch.full((5,), 3), torch.tensor([4, 4, 3, 4, 4])])
def test_independent_rounds_require_fixed_depth(bad):
    router = CandidateBoardRouter(**SMALL)
    with pytest.raises(ValueError, match="loop_steps"):
        router(*_sample(), loop_steps=bad)


@pytest.mark.parametrize("share_rounds", [False, True])
@pytest.mark.parametrize("n", [0, 3])
def test_empty_router_batch(n, share_rounds):
    router = CandidateBoardRouter(**SMALL, share_rounds=share_rounds)
    state = torch.randn(n, SMALL["state_width"])
    actions = torch.empty(0, SMALL["action_width"], requires_grad=True)
    rows = torch.empty(0, dtype=torch.long)
    logits, features = router(state, actions, rows, loop_steps=torch.full((n,), 4),
                              return_features=True)
    assert logits.shape == (0,) and features.shape == (0, SMALL["width"])
    logits.sum().backward()
    assert actions.grad is not None and actions.grad.numel() == 0


@pytest.mark.parametrize("share_rounds", [False, True])
@pytest.mark.parametrize("negative_slope", [0., 0.01])
def test_functional_router_matches_live_forward_and_backward(share_rounds, negative_slope):
    config = {**SMALL, "share_rounds": share_rounds, "negative_slope": negative_slope}
    router = CandidateBoardRouter(**config)
    state, actions, rows = _sample()
    params = router_parameter_dict(router)
    func_config = {key: val for key, val in config.items()
                   if key not in ("state_width", "action_width")}
    schedules = [None, 4, torch.full((5,), 4)]
    if share_rounds:
        schedules += [torch.tensor([2, 4, 3, 2, 4]), 8]
    for k in schedules:
        live = router(state, actions, rows, loop_steps=k, return_features=True)
        functional = run_candidate_board_router_params(params, state, actions, rows,
                                                       **func_config, loop_steps=k,
                                                       return_features=True)
        for actual, expected in zip(functional, live):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        # Identical parameters and order; gradient parity as well.
        grads_live = torch.autograd.grad(live[0].sum() + live[1].square().sum(),
                                        tuple(params.values()))
        grads_func = torch.autograd.grad(functional[0].sum() + functional[1].square().sum(),
                                        tuple(params.values()))
        for a, b in zip(grads_live, grads_func):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("share_rounds", [False, True])
def test_validate_router_and_reject_incompatible_modules(share_rounds):
    config = {**SMALL, "share_rounds": share_rounds}
    router = CandidateBoardRouter(**config)
    validate_router(router, **config, eps=1e-5)
    mod = router.shared_round if share_rounds else router.rounds[0]
    bad = [
        ("ln_x1", nn.LayerNorm(SMALL["width"], eps=1e-4)),
        ("q_norm_b", nn.LayerNorm(SMALL["width"] // SMALL["heads"], elementwise_affine=False)),
        ("q_proj_x", nn.Linear(SMALL["width"], SMALL["width"], bias=False)),
        ("q_proj_sa", nn.Linear(SMALL["width"], SMALL["width"] + 1)),
    ]
    for name, replacement in bad:
        old = getattr(mod, name)
        setattr(mod, name, replacement)
        with pytest.raises(ValueError, match="candidate router"):
            validate_router(router, **config, eps=1e-5)
        setattr(mod, name, old)
    mod.board_ffn[1] = nn.ReLU()
    with pytest.raises(ValueError, match="activation"):
        validate_router(router, **config, eps=1e-5)
    mod.board_ffn[1] = nn.LeakyReLU(0.01)
    router.double()
    with pytest.raises(ValueError, match="FP32"):
        validate_router(router, **config, eps=1e-5)


@pytest.mark.parametrize("dims", [(0, 8, 8), (32, 0, 8), (32, 8, 0), (31, 8, 8)])
def test_invalid_round_dimensions(dims):
    with pytest.raises(ValueError):
        CandidateBoardRound(*dims)


def test_triton_router_rejects_cpu_and_bad_dtype():
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        require_router_triton(torch.device("cpu"), torch.float32, 8, 32)
    router = CandidateBoardRouter(**SMALL)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        router(*_sample(), use_triton=True)


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 32),
                    reason="NVIDIA CUDA + Triton unavailable")
@pytest.mark.parametrize("counts,slots,heads,depth", [
    ((4, 0, 7, 1), 3, 4, 24),
    ((1, 0, 5000, 17), 8, 8, 32),
    ((12, 64, 65, 0, 3), 8, 8, 48),
])
def test_triton_report_and_feedback_forward_backward_parity(counts, slots, heads, depth):
    device = torch.device("cuda")
    torch.manual_seed(91)
    n = len(counts)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long),
                         torch.tensor(counts, dtype=torch.long).cumsum(0))).to(device)
    rows = torch.repeat_interleave(
        torch.arange(n, device=device), torch.tensor(counts, device=device))
    c = int(rows.numel())

    # Test both contiguous and sliced strided K/V layouts (as produced by fused kv_proj).
    q_b = torch.randn(n, slots, heads, depth, device=device, requires_grad=True)
    kv_x = torch.randn(c, 2, heads, depth, device=device, requires_grad=True)
    q_b_ref = q_b.detach().clone().requires_grad_()
    kv_x_ref = kv_x.detach().clone().requires_grad_()

    out_tri = report_attention(q_b, kv_x[:, 0], kv_x[:, 1], rows, n,
                               offsets=offsets, use_triton=True)
    out_ref = report_attention(q_b_ref, kv_x_ref[:, 0], kv_x_ref[:, 1], rows, n,
                               offsets=offsets, use_triton=False)
    torch.testing.assert_close(out_tri, out_ref, atol=2e-5, rtol=2e-5)

    up_r = torch.randn_like(out_tri)
    (out_tri * up_r).sum().backward()
    (out_ref * up_r).sum().backward()
    torch.testing.assert_close(q_b.grad, q_b_ref.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(kv_x.grad, kv_x_ref.grad, atol=3e-5, rtol=3e-5)

    q_x = torch.randn(c, heads, depth, device=device, requires_grad=True)
    kv_b = torch.randn(n, slots, 2, heads, depth, device=device, requires_grad=True)
    q_x_ref = q_x.detach().clone().requires_grad_()
    kv_b_ref = kv_b.detach().clone().requires_grad_()

    fb_tri = feedback_attention(q_x, kv_b[:, :, 0], kv_b[:, :, 1], rows,
                                offsets=offsets, use_triton=True)
    fb_ref = feedback_attention(q_x_ref, kv_b_ref[:, :, 0], kv_b_ref[:, :, 1], rows,
                                offsets=offsets, use_triton=False)
    torch.testing.assert_close(fb_tri, fb_ref, atol=2e-5, rtol=2e-5)

    up_f = torch.randn_like(fb_tri)
    (fb_tri * up_f).sum().backward()
    (fb_ref * up_f).sum().backward()
    torch.testing.assert_close(q_x.grad, q_x_ref.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(kv_b.grad, kv_b_ref.grad, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 32),
                    reason="NVIDIA CUDA + Triton unavailable")
@pytest.mark.parametrize("share_rounds", [False, True])
def test_triton_full_router_forward_backward_and_shuffled_rows(share_rounds):
    device = torch.device("cuda")
    torch.manual_seed(17)
    router_tri = CandidateBoardRouter(64, 32, width=256, heads=8, slots=8, rounds=4,
                                      share_rounds=share_rounds, negative_slope=0.01).to(device)
    router_ref = copy.deepcopy(router_tri)

    # Shuffled/interleaved rows with an empty decision, plus mixed loop depths.
    state, actions, rows = _sample(device)
    state = torch.randn(len(state), 64, device=device, requires_grad=True)
    actions = torch.randn(len(actions), 32, device=device, requires_grad=True)
    state_ref = state.detach().clone().requires_grad_()
    actions_ref = actions.detach().clone().requires_grad_()
    loop_steps = torch.tensor([2, 4, 3, 2, 4], dtype=torch.uint8, device=device) if share_rounds else None

    l_tri, f_tri = router_tri(state, actions, rows, loop_steps=loop_steps,
                              return_features=True, use_triton=True)
    l_ref, f_ref = router_ref(state_ref, actions_ref, rows, loop_steps=loop_steps,
                              return_features=True, use_triton=False)
    torch.testing.assert_close(l_tri, l_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_tri, f_ref, atol=2e-5, rtol=2e-5)

    up_l, up_f = torch.randn_like(l_tri), torch.randn_like(f_tri)
    (l_tri.mul(up_l).sum() + f_tri.mul(up_f).sum()).backward()
    (l_ref.mul(up_l).sum() + f_ref.mul(up_f).sum()).backward()
    torch.testing.assert_close(state.grad, state_ref.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(actions.grad, actions_ref.grad, atol=3e-5, rtol=3e-5)
    for p_tri, p_ref in zip(router_tri.parameters(), router_ref.parameters()):
        torch.testing.assert_close(p_tri.grad, p_ref.grad, atol=5e-5, rtol=5e-5)
