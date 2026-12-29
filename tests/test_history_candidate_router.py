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


@pytest.mark.parametrize("count,dtype", [
    (0, torch.float32), (13, torch.float32), (256, torch.float32), (785, torch.float32),
    (785, torch.float16), (785, torch.bfloat16),
])
def test_cpu_inference_matches_full_board_products(count, dtype):
    # Interleaved candidates can span many chunks. One decision has no rows.
    torch.manual_seed(183)
    rows = torch.randint(0, 3, (count,))
    board = torch.randn(4, 8, 3, 4, 12, dtype=dtype)
    candidates = torch.randn(count, 3, 4, 12, dtype=dtype)
    originals = board.clone(), candidates.clone()
    qb, kb, vb = board.unbind(2)
    qx, kx, vx = candidates.unbind(1)

    def attention():
        return (report_attention(qb, kx, vx, rows, len(qb)),
                feedback_attention(qx, kb, vb, rows))

    with torch.no_grad():
        expected = attention()
    with torch.inference_mode():
        actual = attention()
    for got, ref in zip(actual, expected):
        assert torch.equal(got, ref)
    assert torch.equal(board, originals[0]) and torch.equal(candidates, originals[1])


def test_zero_gates_are_strict_identity():
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL)
    with torch.no_grad():
        router.g_b.zero_()
        router.g_x.zero_()
        cand_0 = router.cand_in_proj(actions) + router.state_to_cand(state)[rows]
        expected = router.coda_norm(cand_0)
        logits, features = router(state, actions, rows, return_features=True)
    assert torch.equal(features, expected)
    assert torch.equal(logits, router.score_head(expected).squeeze(-1))


@pytest.mark.parametrize("device", DEVICES)
def test_final_board_gate_receives_policy_gradient(device):
    state, actions, rows = _sample(device)
    router = CandidateBoardRouter(**SMALL).to(device)
    logits = router(state, actions, rows)
    probs = segment_softmax_nd(logits, rows, len(state))
    # Policy gradient of selected moves, nonzero advantages.
    loss = -(probs[[0, 1, 2, 4]].log() * probs.new_tensor([1., -1., 2., 0.5])).sum()
    loss.backward()
    assert torch.isfinite(router.g_b.grad).all()
    assert router.g_b.grad[-1].abs().max() > 1e-8
    assert torch.isfinite(router.g_x.grad).all()


@pytest.mark.parametrize("width,expected_count", [(256, 8_662_017), (384, 18_547_201)])
def test_round_structure_and_exact_parameter_count(width, expected_count):
    router = CandidateBoardRouter(512, 128, width, 8, 8, 4, 0.01)
    params = router_parameter_dict(router)
    assert tuple(map(id, router_parameters(router))) == tuple(map(id, params.values()))
    assert sum(p.numel() for p in params.values()) == expected_count
    # §4.3's rounded quadratic estimate plus exact linear biases and LayerNorms.
    round_count = 28 * width**2 + 36 * width + 12 * (width // 8)
    assert not {"alpha_b", "alpha_x"} & params.keys()
    assert isinstance(router.rounds, nn.ModuleList) and len(router.rounds) == 4
    assert len({id(r.q_proj_b.weight) for r in router.rounds}) == 4
    assert all(sum(p.numel() for p in r.parameters()) == round_count for r in router.rounds)
    assert torch.equal(router.g_b, torch.full((4, width), 0.1))
    assert torch.equal(router.g_x, torch.full((4, width), 0.1))
    assert torch.count_nonzero(router.score_head[-1].bias) == 0
    assert router.score_head[-1].weight.abs().max() <= 0.01 / width**0.5


def test_candidate_permutation_equivariance():
    state, actions, rows = _sample()
    router = CandidateBoardRouter(**SMALL)
    # Shuffle globally, also permuting candidates across decision boundaries.
    perm = torch.randperm(len(rows))
    logits, features = router(state, actions, rows, return_features=True)
    shuffled = router(state, actions[perm], rows[perm], return_features=True)
    torch.testing.assert_close(shuffled[0], logits[perm], atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(shuffled[1], features[perm], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("n", [0, 3])
def test_empty_router_batch(n):
    router = CandidateBoardRouter(**SMALL)
    state = torch.randn(n, SMALL["state_width"])
    actions = torch.empty(0, SMALL["action_width"], requires_grad=True)
    rows = torch.empty(0, dtype=torch.long)
    logits, features = router(state, actions, rows, return_features=True)
    assert logits.shape == (0,) and features.shape == (0, SMALL["width"])
    logits.sum().backward()
    assert actions.grad is not None and actions.grad.numel() == 0


@pytest.mark.parametrize("negative_slope", [0., 0.01])
def test_functional_router_matches_live_forward_and_backward(negative_slope):
    config = {**SMALL, "negative_slope": negative_slope}
    router = CandidateBoardRouter(**config)
    state, actions, rows = _sample()
    params = router_parameter_dict(router)
    func_config = {key: val for key, val in config.items()
                   if key not in ("state_width", "action_width")}
    live = router(state, actions, rows, return_features=True)
    functional = run_candidate_board_router_params(params, state, actions, rows,
                                                   **func_config, return_features=True)
    for actual, expected in zip(functional, live):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    # Identical parameters and order; gradient parity as well.
    grads_live = torch.autograd.grad(live[0].sum() + live[1].square().sum(),
                                    tuple(params.values()))
    grads_func = torch.autograd.grad(functional[0].sum() + functional[1].square().sum(),
                                    tuple(params.values()))
    for a, b in zip(grads_live, grads_func):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


def test_validate_router_and_reject_incompatible_modules():
    config = dict(SMALL)
    router = CandidateBoardRouter(**config)
    validate_router(router, **config, eps=1e-5)
    mod = router.rounds[0]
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
    if max(counts) < 1000:
        torch.testing.assert_close(kv_b.grad, kv_b_ref.grad, atol=3e-5, rtol=3e-5)
    else:
        # One slot gradient here accumulates 5000 contributions. Both FP32
        # reductions can miss a near-zero entry through cancellation, even
        # against FP64. Check both against FP64, including each head's norm.
        exact = kv_b.detach().double().requires_grad_()
        fb = feedback_attention(q_x.detach().double(), exact[:, :, 0], exact[:, :, 1], rows)
        expected, = torch.autograd.grad(fb, exact, up_f.double())
        for actual in (kv_b.grad, kv_b_ref.grad):
            for i, count in enumerate(counts):
                grad, ref = actual[i].double(), expected[i]
                if count < 1000:
                    torch.testing.assert_close(grad, ref, atol=3e-5, rtol=3e-5)
                else:
                    torch.testing.assert_close(grad, ref, atol=6e-5, rtol=3e-5)
                    error = torch.linalg.vector_norm(grad - ref, dim=(0, 3))
                    scale = torch.linalg.vector_norm(ref, dim=(0, 3))
                    assert (error < 4e-6 * scale).all()


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 32),
                    reason="NVIDIA CUDA + Triton unavailable")
def test_triton_full_router_forward_backward_and_shuffled_rows():
    device = torch.device("cuda")
    torch.manual_seed(17)
    router_tri = CandidateBoardRouter(64, 32, width=256, heads=8, slots=8, rounds=4,
                                      negative_slope=0.01).to(device)
    router_ref = copy.deepcopy(router_tri)

    # Shuffled/interleaved rows with an empty decision.
    state, actions, rows = _sample(device)
    state = torch.randn(len(state), 64, device=device, requires_grad=True)
    actions = torch.randn(len(actions), 32, device=device, requires_grad=True)
    state_ref = state.detach().clone().requires_grad_()
    actions_ref = actions.detach().clone().requires_grad_()

    l_tri, f_tri = router_tri(state, actions, rows, return_features=True, use_triton=True)
    l_ref, f_ref = router_ref(state_ref, actions_ref, rows, return_features=True,
                              use_triton=False)
    torch.testing.assert_close(l_tri, l_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(f_tri, f_ref, atol=2e-5, rtol=2e-5)

    up_l, up_f = torch.randn_like(l_tri), torch.randn_like(f_tri)
    (l_tri.mul(up_l).sum() + f_tri.mul(up_f).sum()).backward()
    (l_ref.mul(up_l).sum() + f_ref.mul(up_f).sum()).backward()
    torch.testing.assert_close(state.grad, state_ref.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(actions.grad, actions_ref.grad, atol=3e-5, rtol=3e-5)
    for p_tri, p_ref in zip(router_tri.parameters(), router_ref.parameters()):
        torch.testing.assert_close(p_tri.grad, p_ref.grad, atol=5e-5, rtol=5e-5)


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 48),
                    reason="CUDA and Triton required")
@pytest.mark.parametrize("lead", [0, 1, 7, 15, 16, 17])
def test_feedback_tiles_match_original_across_ragged_boundaries(lead):
    from train.history_candidate_router_kernel import _launch_feedback_fwd

    lengths = [lead, 16, 0, 1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 0, 2896, 0]
    n, c = len(lengths), sum(lengths)
    offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
    owner = torch.arange(n).repeat_interleave(torch.tensor(lengths)).cuda()
    q = torch.randn(c, 8, 48, device="cuda", requires_grad=True)
    kv = torch.randn(n, 8, 2, 8, 48, device="cuda", requires_grad=True)
    k, v = kv.unbind(2)
    dy = torch.randn_like(q)
    ref = feedback_attention(q, k, v, owner, offsets=offsets, use_triton=True)
    got = feedback_attention(q, k, v, owner, offsets=offsets, use_triton=True, tiled=True)
    assert torch.equal(ref, got)
    g0 = torch.autograd.grad(ref, (q, k, v), dy)
    g1 = torch.autograd.grad(got, (q, k, v), dy)
    assert all(torch.equal(x, y) for x, y in zip(g0, g1))
    with torch.no_grad():
        # Graph replay has spare capacity. No program may use an owner past
        # offsets[-1], even when those indices name other valid decisions.
        padded = torch.cat([q, torch.randn(127, 8, 48, device="cuda")])
        rows = torch.cat([owner, owner.new_full((127,), 1)]).int()
        expected, lse = _launch_feedback_fwd(q, k, v, offsets, True)
        output, aux = _launch_feedback_fwd(padded, k, v, offsets, True, rows)
        assert torch.equal(output[:c], expected) and torch.equal(aux[:c], lse)
        eager = feedback_attention(q, k, v, owner, offsets=offsets, use_triton=True, tiled=True)
        assert torch.equal(expected, eager)
        with pytest.raises(ValueError, match="decision index"):
            _launch_feedback_fwd(padded, k, v, offsets, True, owner)


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 48),
                    reason="CUDA and Triton required")
@pytest.mark.parametrize("report", [True, False])
@pytest.mark.parametrize("lengths", [
    [0, 0], [1], [16, 0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 0, 2896, 0],
    [17, 333, 1, 0, 126, 9, 4563, 5, 7, 614, 0],
])
def test_candidate_partials_preserve_strided_board_and_candidate_gradients(report, lengths):
    from train.history_candidate_router_kernel import _backward_rows

    n, c = len(lengths), sum(lengths)
    offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
    # Non-contiguous int32 owner, Q and KV slices with different outer strides.
    owners = torch.arange(n).repeat_interleave(torch.tensor(lengths)).int()
    rows = torch.stack([owners, owners], dim=1).cuda()[:, 1]
    board = (n, 8)
    cand = (c,)
    qshape, kvshape = (board, cand) if report else (cand, board)
    q = torch.randn(*qshape, 2, 8, 48, device="cuda", requires_grad=True).select(-3, 1)
    k, v = torch.randn(*kvshape, 2, 8, 48, device="cuda", requires_grad=True).unbind(-3)
    grad = torch.randn_like(q)

    def run(partials, tiled=False):
        if report:
            y = report_attention(q, k, v, rows, n, offsets=offsets, use_triton=True, partials=partials)
        else:
            y = feedback_attention(q, k, v, rows, offsets=offsets, use_triton=True,
                                   partials=partials, tiled=tiled)
        return (y, *torch.autograd.grad(y, (q, k, v), grad))

    reference = run(False)
    for tiled in ([False] if report else [False, True]):
        for actual, expected in zip(run(True, tiled), reference):
            assert torch.equal(actual.contiguous().view(torch.int32),
                               expected.contiguous().view(torch.int32))
    if c:
        b, x = (q, k) if report else (k, q)
        assert _backward_rows(rows, b, x).is_contiguous()
        with pytest.raises(ValueError, match="decision index"):
            _backward_rows(rows.float(), b, x)
        assert _backward_rows(rows, b[..., :16], x[..., :16]) is None
        large = x[:1].expand(131073, -1, -1)
        assert _backward_rows(rows[:1].expand(len(large)), b, large) is None


@pytest.mark.skipif(not router_triton_available(torch.device("cuda"), torch.float32, 8, 48),
                    reason="CUDA and Triton required")
@pytest.mark.parametrize("report", [False, True])
def test_candidate_partials_graph_follows_new_decision_boundaries(report):
    # The total is fixed during graph replay. Neither owner nor span may
    # become a captured constant, even after an empty first or last row.
    layouts = [[64, 31, 0, 17, 17], [0, 1, 128, 0, 0], [65, 0, 0, 1, 63], [1, 15, 33, 64, 16]]
    n, c = len(layouts[0]), sum(layouts[0])
    qshape, kvshape = ((n, 8), (c,)) if report else ((c,), (n, 8))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        q = torch.randn(*qshape, 8, 48, device="cuda", requires_grad=True)
        k = torch.randn(*kvshape, 8, 48, device="cuda", requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        grad = torch.randn_like(q)
        offsets = torch.empty(n + 1, dtype=torch.long, device="cuda")
        owner = torch.empty(c, dtype=torch.long, device="cuda")

        def fill(lengths):
            offsets.copy_(torch.tensor([0, *lengths]).cumsum(0))
            owner.copy_(torch.arange(n).repeat_interleave(torch.tensor(lengths)))
            with torch.no_grad():
                for x in (q, k, v, grad):
                    x.normal_()

        def run(split):
            if report:
                y = report_attention(q, k, v, owner, n, offsets=offsets, use_triton=True, partials=split)
            else:
                y = feedback_attention(q, k, v, owner, offsets=offsets, use_triton=True,
                                       tiled=split, partials=split)
            return (y, *torch.autograd.grad(y, (q, k, v), grad))

        fill(layouts[0])
        for _ in range(2):
            run(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            output = run(True)
        for lengths in layouts[1:]:
            fill(lengths)
            graph.replay()
            for actual, expected in zip(output, run(False), strict=True):
                assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    torch.cuda.current_stream().wait_stream(side)
