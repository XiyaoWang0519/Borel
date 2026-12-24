"""Compact belief-grid attention against the ebce73c dense reference."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tests.support.grid import config
from train.history_config import config_dict
from train.history_grid import AxisMix, BeliefGrid, GridLayer, attend
from train.history_grid_kernel import (
    _dkv_warps,
    _use_review_partials,
    require_grid_triton,
    triton_grid_init_attend,
    triton_grid_review_attend,
)

pytestmark = pytest.mark.usefixtures("exact_torch")
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _axis_reference(axis, x):
    return x + axis.out(attend(*axis.qkv(x).chunk(3, -1)))


def _layer_reference(layer, cells):
    x = _axis_reference(layer.row, cells).transpose(1, 2)
    x = _axis_reference(layer.column, x).transpose(1, 2)
    return x + layer.ff(x)


def _allowed(positions, match, prefix, seat):
    positions = positions.index_select(0, match)
    step = torch.arange(positions.size(1), device=positions.device)
    reader = torch.arange(8, device=positions.device)[None, :, None]
    relative = (positions - 1 - seat[:, None]) % 4
    return (step <= prefix[:, None])[:, None] & ((step == 0) | (reader >= 4)
                                                | (reader == relative[:, None]))


def _dense_attend(query, keys, values, allowed, review):
    scores = (query @ keys.transpose(1, 2)) * query.size(-1) ** -0.5
    if review:
        scores = scores[:, :, None].masked_fill(~allowed[:, None, :4], -torch.inf)
        reviews = scores.softmax(-1).flatten(1, 2) @ values
        return reviews.unflatten(1, (8, 4))
    return scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ values


class _DenseGrid(BeliefGrid):
    def forward(self, state, ranks, memory, positions, match, prefix, seat, cached_kv=None):
        if cached_kv is None:
            keys, values = self.history_kv(memory).index_select(0, match).chunk(2, -1)
        else:
            keys, values = (t.index_select(0, match) for t in cached_kv)
        allowed = _allowed(positions, match, prefix, seat)
        queries = self.readers(state).reshape(len(state), 8, -1)
        readers = queries + _dense_attend(queries, keys, values, allowed, review=False)
        cells = self.rank(ranks)[:, None] + readers[:, :4, None] + readers[:, 4:].mean(1)[:, None, None]
        for layer in self.layers:
            cells = _layer_reference(layer, cells)
        slots = self.norm(torch.cat((cells.flatten(1, 2), readers), 1))
        players = slots[:, 60:64] + self.cells(slots).mean(2)
        summary = torch.cat((players, slots[:, 64:]), 1).flatten(1)
        return state + self.to_state(summary), (slots, keys, values, allowed)

    def exchange(self, index, board, slots, context):
        _, keys, values, allowed = context
        if index in self.review_rounds:
            query = self.review_query[str(index)](board)
            reviews = _dense_attend(query, keys, values, allowed, review=True)
            board = board + self.review_out(reviews.flatten(2))
        if index:
            keys, values = self.write_kv(board).chunk(2, -1)
            slots = slots + self.write_gate * attend(slots, keys, values)
        board = board + self.read_out(attend(self.read_query(board), slots, slots))
        return board, slots


def _metadata(layout, device):
    if layout == "shared":
        contexts, match = 4, [2, 0, 1, 0, 2, 1, 0, 2]
    elif layout == "permuted":
        contexts, match = 8, [1, 0, 2, 3, 4, 5, 6, 7]
    else:
        contexts, match = 8, list(range(8))
    positions = torch.randint(1, 5, (contexts, 70), device=device)[:, ::2]
    positions[:, 0] = 0
    prefix = torch.tensor([0, 1, 15, 16, 17, 34, 2, 32], device=device)
    seat = torch.arange(8, device=device) % 4
    return positions, torch.tensor(match, device=device), prefix, seat


def _grid_outputs(grid, inputs, metadata, cached):
    state, ranks, memory, board, *kv = inputs
    state, ctx = grid(state, ranks, memory, *metadata, cached_kv=tuple(kv) if cached else None)
    slots = ctx[0] if isinstance(ctx, tuple) else ctx.slots
    initial = slots
    rank_tokens = grid.rank_tokens(slots)
    for index in range(4):
        board, slots = grid.exchange(index, board, slots, ctx)
    return (state, initial, rank_tokens, board, slots), ctx


def _compare_grid(device, layout, reviews, cached, use_triton=False):
    torch.manual_seed(11)
    cfg = config(grid_reviews=reviews, grid_width=24).policy_config()
    actual = BeliefGrid(cfg).to(device)
    expected = _DenseGrid(cfg).to(device)
    expected.load_state_dict(actual.state_dict())
    actual.use_triton = use_triton
    metadata = _metadata(layout, device)
    contexts, length = metadata[0].shape
    shapes = [(8, cfg.state_width), (8, 15, cfg.private_rank_width),
              (contexts, length, cfg.width), (8, 8, cfg.candidate_router_width)]
    if cached:
        shapes += [(contexts, length, cfg.grid_width)] * 2

        def reject_projection(*args):
            pytest.fail("cached KV should bypass the projection")

        actual.history_kv.register_forward_pre_hook(reject_projection)
    inputs = [torch.randn(shape, device=device, requires_grad=True) for shape in shapes]
    ref_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    outputs, ctx = _grid_outputs(actual, inputs, metadata, cached)
    refs, ref_ctx = _grid_outputs(expected, ref_inputs, metadata, cached)
    assert ctx.keys.shape == ctx.values.shape == (contexts, length, cfg.grid_width)
    assert torch.equal(ctx.allowed, ref_ctx[-1])
    positions, match, _, _ = metadata
    assert ctx.ctx_dec_idx.tolist() == sorted(range(len(match)), key=match.tolist().__getitem__)
    assert ctx.ctx_offsets.tolist() == [int((match < c).sum()) for c in range(len(positions) + 1)]
    if cached:
        assert ctx.keys is inputs[-2] and ctx.values is inputs[-1]
    torch.testing.assert_close(outputs, refs, atol=3e-6, rtol=2e-5)
    if use_triton:
        with torch.no_grad():
            eager = deepcopy(actual)
            eager.use_triton = False
            eager_outputs, _ = _grid_outputs(eager, inputs, metadata, cached)
        torch.testing.assert_close(outputs, eager_outputs, atol=4e-6, rtol=2e-5)
    grad_outputs = tuple(torch.randn_like(out) for out in outputs)
    torch.autograd.backward(outputs, grad_outputs)
    torch.autograd.backward(refs, grad_outputs)
    for (name, param), (_, ref) in zip(actual.named_parameters(), expected.named_parameters()):
        if cached and name.startswith("history_kv."):
            assert param.grad is None and ref.grad is None
        else:
            torch.testing.assert_close(param.grad, ref.grad, atol=4e-5, rtol=2e-4, msg=name)
    for index, (value, ref) in enumerate(zip(inputs, ref_inputs)):
        if cached and index == 2:
            assert value.grad is None and ref.grad is None
        else:
            torch.testing.assert_close(value.grad, ref.grad, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("layout,reviews,cached", [
    ("identity", "1,3", False), ("permuted", "", False), ("shared", "", False),
    ("shared", "1,3", False), ("shared", "1,3", True), ("identity", "", True),
])
def test_compact_grid_cpu(layout, reviews, cached):
    _compare_grid("cpu", layout, reviews, cached)


@pytest.mark.parametrize("flag", ["grid_review_four_warps", "learner_review_partials",
                                 "grid_review_shared"])
def test_review_launch_is_a_runtime_option(flag):
    options = dict(candidate_router_triton=True, grid_width=128)
    baseline = config(**options)
    enabled = config(**options, **{flag: True})
    assert flag not in config_dict(baseline)
    assert config_dict(enabled)[flag]
    assert enabled.policy_config() == baseline.policy_config()
    for change in (dict(candidate_router_triton=False), dict(grid_width=64), dict(grid_reviews="")):
        with pytest.raises(ValueError, match=flag):
            config(**{**options, **change, flag: True})


def test_review_scratch_is_bounded():
    limit = (64 << 20) // (136 * 4)
    assert _use_review_partials(1, limit, 128)
    assert _use_review_partials(328, 145, 128)
    assert not _use_review_partials(1, limit + 1, 128)
    assert not _use_review_partials(512, 512, 128)
    assert not _use_review_partials(16, 64, 64)


def test_init_derivatives_are_runtime_only_and_bounded():
    enabled = config(candidate_router_triton=True, grid_width=128, learner_grid_init_partials=True)
    base = config(candidate_router_triton=True, grid_width=128)
    assert enabled.policy_config() == base.policy_config()
    assert "learner_grid_init_partials" not in config_dict(base)
    assert config_dict(enabled)["learner_grid_init_partials"]
    for overrides in (dict(grid_width=64, candidate_router_triton=True), dict(grid_width=128)):
        with pytest.raises(ValueError, match="learner_grid_init_partials"):
            config(**overrides, learner_grid_init_partials=True)
    assert _use_review_partials(1024, 1024, 128, review=False)
    assert not _use_review_partials(1024, 1025, 128, review=False)


def test_grid_triton_requires_nvidia_cuda():
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        require_grid_triton(torch.device("cpu"), torch.float32)


def test_grid_review_backward_respects_device_shared_memory(monkeypatch):
    limits = [64, 80, 99]

    def properties(device):
        return SimpleNamespace(shared_memory_per_block_optin=limits[device.index] * 1024)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    devices = [torch.device("cuda", i) for i in range(len(limits))]
    assert [_dkv_warps(device, 8) for device in devices] == [4, 8, 8]
    assert [_dkv_warps(device, 4) for device in devices] == [4, 4, 4]


@pytest.mark.parametrize("kind", ["row", "column", "grid"])
def test_grid_layer_and_axis_cpu(kind):
    torch.manual_seed(12)
    if kind == "grid":
        actual, run_ref = GridLayer(16), _layer_reference
    else:
        actual, run_ref = AxisMix(16), _axis_reference
    expected = deepcopy(actual)
    x = torch.randn(2, 4, 15, 16)
    if kind == "column":
        x = x.transpose(1, 2)
    x.requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    result, ref = actual(x), run_ref(expected, ref_x)
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
    gradient = torch.randn_like(result)
    result.backward(gradient)
    ref.backward(gradient)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    for param, ref_param in zip(actual.parameters(), expected.parameters()):
        # The FF's transposed cell order changes its parameter reduction order.
        if kind == "grid":
            torch.testing.assert_close(param.grad, ref_param.grad, atol=6e-6, rtol=2e-5)
        else:
            torch.testing.assert_close(param.grad, ref_param.grad, rtol=0, atol=0)


@cuda_only
@pytest.mark.parametrize("review", [False, True])
@pytest.mark.parametrize("depth", [13, 128])
def test_grid_triton_attention(review, depth):
    pytest.importorskip("triton")
    torch.manual_seed(13)
    positions, match, prefix, seat = _metadata("shared", "cuda")
    rows = match.argsort(stable=True)
    offsets = torch.searchsorted(match[rows], torch.arange(len(positions) + 1, device="cuda"))
    q = torch.randn(8, 8, depth, device="cuda", requires_grad=True)
    kv = torch.randn(*positions.shape, 2 * depth, device="cuda")
    k, v = (t.detach().requires_grad_() for t in kv.chunk(2, -1))
    operation = triton_grid_review_attend if review else triton_grid_init_attend
    args = q, k, v, positions, match, prefix, seat, offsets, rows
    expected = _dense_attend(q, k[match], v[match], _allowed(positions, match, prefix, seat), review)
    dout = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (q, k, v), dout)
    actual = operation(*args)
    actual_grads = torch.autograd.grad(actual, (q, k, v), dout)
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
    torch.testing.assert_close(actual_grads, expected_grads, atol=8e-6, rtol=3e-5)
    repeated = operation(*args)
    repeated_grads = torch.autograd.grad(repeated, (q, k, v), dout)
    torch.testing.assert_close((actual, actual_grads), (repeated, repeated_grads), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(operation(*args), actual, atol=4e-6, rtol=2e-5)


@cuda_only
@pytest.mark.parametrize("length", [35, 523])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("four_warps,partials", [(True, False), (False, True), (True, True)])
def test_review_matches_original(length, four_warps, partials, shared):
    pytest.importorskip("triton")
    torch.manual_seed(187)
    _, match, prefix, seat = _metadata("shared", "cuda")
    prefix[-2:] = torch.tensor([length - 1, length - 2], device="cuda")
    # Padded public streams, a strided K/V cache and an unused context.
    positions = torch.randint(1, 5, (4, length * 2), device="cuda")[:, ::2]
    positions[:, 0] = 0
    rows = match.argsort(stable=True)
    offsets = torch.searchsorted(match[rows], torch.arange(5, device="cuda"))
    q = torch.randn(8, 8, 128, device="cuda", requires_grad=True)
    kv = torch.randn(4, length, 256, device="cuda")
    k, v = (t.detach().requires_grad_() for t in kv.chunk(2, -1))
    args = q, k, v, positions, match, prefix, seat, offsets, rows
    expected = triton_grid_review_attend(*args)
    flags = dict(four_warps=four_warps, partials=partials, shared=shared)
    actual = triton_grid_review_attend(*args, **flags)
    dout = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (q, k, v), dout)
    actual_grads = torch.autograd.grad(actual, (q, k, v), dout)
    torch.testing.assert_close((actual, actual_grads), (expected, expected_grads), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(triton_grid_review_attend(*args, **flags),
                                   triton_grid_review_attend(*args), rtol=0, atol=0)


@cuda_only
@pytest.mark.parametrize("length", [1, 15, 16, 17, 33, 257])
def test_shared_review_seats_and_prefix_isolation(length):
    pytest.importorskip("triton")
    torch.manual_seed(941)
    device = torch.device("cuda")
    seat = torch.arange(4, device=device).repeat(2)
    match = torch.zeros_like(seat)
    prefix = torch.full_like(seat, length - 1)
    prefix[:4] //= 2
    rows = torch.arange(len(seat), device=device)
    offsets = torch.tensor([0, len(seat)], device=device)
    # The public prefix has actions from a single seat. Other seats see just BOS.
    positions = torch.full((1, length), 3, device=device)
    positions[:, 0] = 0
    q = torch.randn(8, 8, 128, device=device, requires_grad=True)
    k, v = (torch.randn(1, length, 128, device=device, requires_grad=True) for _ in range(2))
    args = q, k, v, positions, match, prefix, seat, offsets, rows
    actual = triton_grid_review_attend(*args, shared=True)
    expected = triton_grid_review_attend(*args)
    grad = torch.randn_like(expected)
    assert torch.equal(actual, expected)
    assert all(torch.equal(a, b) for a, b in zip(
        torch.autograd.grad(actual, (q, k, v), grad),
        torch.autograd.grad(expected, (q, k, v), grad), strict=True))
    with torch.no_grad():
        k[:, int(prefix[0]) + 1:].fill_(123.)
        v[:, int(prefix[0]) + 1:].fill_(-321.)
        again = triton_grid_review_attend(*args, shared=True)
        assert torch.equal(actual[:4], again[:4])
        masked = (torch.arange(4, device=device)[None, :] != ((2 - seat[:, None]) & 3))
        assert torch.equal(actual.transpose(1, 2)[masked], again.transpose(1, 2)[masked])


@cuda_only
@pytest.mark.parametrize("length", [1, 15, 16, 17, 129, 521])
def test_init_partials_match_ordered_gradients(length):
    pytest.importorskip("triton")
    torch.manual_seed(1193)
    n = 101
    match = torch.randint(0, 4, (n,), device="cuda")
    prefix = torch.randint(0, length, (n,), device="cuda")
    prefix[:2] = torch.tensor([0, length - 1], device="cuda")
    seat = torch.arange(n, device="cuda") % 4
    positions = torch.randint(1, 5, (5, length * 2), device="cuda")[:, ::2]
    positions[:, 0] = 0
    order = match.argsort(stable=True)
    offsets = torch.searchsorted(match[order], torch.arange(6, device="cuda"))
    q = torch.randn(n, 8, 128, device="cuda", requires_grad=True)
    kv = torch.randn(5, length, 256, device="cuda", requires_grad=True)
    k, v = kv.chunk(2, -1)
    args = q, k, v, positions, match, prefix, seat, offsets, order
    base = triton_grid_init_attend(*args)
    optimized = triton_grid_init_attend(*args, partials=True)
    dy = torch.randn_like(base)
    a = torch.autograd.grad(base, (q, k, v), dy)
    b = torch.autograd.grad(optimized, (q, k, v), dy)
    torch.testing.assert_close((base, a), (optimized, b), atol=0, rtol=0)


@cuda_only
@pytest.mark.parametrize("cached", [False, True])
def test_grid_triton_model(cached):
    pytest.importorskip("triton")
    _compare_grid("cuda", "shared", "1,3", cached, use_triton=True)
