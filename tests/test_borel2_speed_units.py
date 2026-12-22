"""FP32 parity checks for the Borel 2 learner primitives."""
import gd
import numpy as np
import pytest
import torch
from torch import nn

from tests.helpers import assert_bits
from train import history_critic, history_rank_encoder as rank
from train.history_candidate_router import CandidateBoardRouter
from train.history_transfers import upload_arrays

pytestmark = pytest.mark.usefixtures("single_thread", "no_tf32")


def test_rank_bias_by_level(device):
    layer = rank.RankFieldLayer(width=16, heads=4).to(device)
    with torch.no_grad():
        layer.B_seq.normal_(std=0.2)
        layer.B_power_rel.normal_(std=0.2)
    buckets = torch.as_tensor(rank.POWER_REL_BUCKET, device=device)
    levels = torch.tensor([12, 1, 4, 1, 12, 1], device=device)
    selected = buckets.index_select(0, levels)
    expected = layer.bias(selected)
    actual = layer.bias_for_level(levels, buckets)
    assert_bits(actual, expected)

    params = (layer.B_seq, layer.B_power_rel)
    upstream = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, params, upstream),
                               torch.autograd.grad(expected, params, upstream),
                               atol=1e-5, rtol=1e-5)
    x = torch.randn(len(levels), rank.TOKENS, layer.width, device=device)
    torch.testing.assert_close(layer(x, buckets, level=levels), layer(x, selected))


@pytest.mark.parametrize("critic", [False, True], ids=["actor", "critic"])
def test_rank_encoder_with_precomputed_features(monkeypatch, critic):
    # CPU reductions allow bitwise comparison even with repeated levels.
    gen = torch.Generator().manual_seed(17)
    obs = torch.randn(5, rank.OBS_DIM, generator=gen, requires_grad=True)
    shared = rank.rank_features(obs)
    if critic:
        encoder = history_critic.RankFieldCriticEncoder(
            width=16, layers=2, heads=4, seat_identity=True, negative_slope=0.01)
        hidden = torch.randint(0, 3, (len(obs), 3 * rank.CARD_IDS), generator=gen)
        seats = torch.randn(len(obs), 6, generator=gen)
        args = (obs, hidden, seats)
        module = history_critic
    else:
        encoder = rank.RankFieldPrivateEncoder(
            state_width=24, width=16, layers=2, heads=4, negative_slope=0.01)
        args = (obs,)
        module = rank

    expected = encoder(*args)

    def redundant_rank_features(*args, **kwargs):
        pytest.fail("precomputed features should bypass rank_features")

    monkeypatch.setattr(module, "rank_features", redundant_rank_features)
    actual = encoder(*args, precomputed=shared)
    if critic:
        actual, expected = (actual,), (expected,)

    for a, e in zip(actual, expected, strict=True):
        assert_bits(a, e)
    upstream = tuple(torch.randn(t.shape, generator=gen) for t in expected)
    inputs = (obs, *encoder.parameters())
    for a, e in zip(torch.autograd.grad(actual, inputs, upstream),
                    torch.autograd.grad(expected, inputs, upstream), strict=True):
        assert_bits(a, e)


@pytest.mark.parametrize("rows, boards", [([0, 0, 1, 1], 2), ([], 2), ([], 0)],
                         ids=["plays-and-pass", "empty-candidates", "empty-decisions"])
def test_candidate_rank_addon_embedding_bag(device, rows, boards):
    rows = torch.tensor(rows, dtype=torch.long, device=device)
    cand = torch.zeros(len(rows), gd.ACT_DIM, device=device)
    if len(rows):
        cand[0, [0, 4, 8, 12, 16]] = 1  # straight
        cand[1, [0, rank.CARD_IDS]] = 1  # same card from both decks
        cand[2, 53] = 1  # big joker
        # Row 3 is a pass.
    cand.requires_grad_()
    projected = torch.randn(boards, rank.RANK_SLOTS, 16, device=device, requires_grad=True)
    norm = nn.LayerNorm(16, device=device)
    with torch.no_grad():
        norm.bias.fill_(0.3)
    gate = torch.tensor(0.7, device=device, requires_grad=True)
    idx, weights, has_cards = rank.extract_cand_rank_weights(cand)
    context = (projected[rows[:, None], idx] * weights[..., None]).sum(1)
    expected = gate * norm(context) * has_cards
    actual = rank.candidate_rank_addon(projected, rows, cand, norm, gate)
    torch.testing.assert_close(actual, expected)
    if len(rows):
        assert torch.count_nonzero(actual[3]) == 0

    inputs = (projected, cand, gate, *norm.parameters())
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(expected, inputs, upstream),
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("per_row", [False, True], ids=["single-policy", "per-row"])
def test_candidate_board_router_lerp(device, per_row, monkeypatch):
    router = CandidateBoardRouter(16, 8, width=16, heads=4, slots=3, rounds=1).to(device)
    step = router.rounds[0]
    n, c = 3, 6
    rows = torch.tensor([0, 0, 1, 2, 2, 2], device=device)
    b = torch.randn(n, router.slots, router.width, device=device, requires_grad=True)
    x = torch.randn(c, router.width, device=device, requires_grad=True)
    g_b = torch.rand(n if per_row else 1, router.width, device=device, requires_grad=True)
    g_x = torch.rand(c if per_row else 1, router.width, device=device, requires_grad=True)

    def run(interpolate):
        ends = []

        def gated(start, end, weight):
            ends.append(end)
            return interpolate(start, end, weight)

        with monkeypatch.context() as patch:
            patch.setattr(torch, "lerp", gated)
            outputs = step(b, x, b, x, rows, n, g_b, g_x)
        assert len(ends) == 2
        return outputs, (b, x, g_b, g_x, *ends)

    actual, actual_inputs = run(torch.lerp)
    expected, expected_inputs = run(lambda start, end, weight: start + weight * (end - start))
    torch.testing.assert_close(actual, expected)
    upstream = tuple(torch.randn_like(t) for t in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, actual_inputs, upstream),
                               torch.autograd.grad(expected, expected_inputs, upstream),
                               atol=1e-5, rtol=1e-5)


def test_upload_mixed_arrays_bit_for_bit(device):
    arrays = (
        np.array([0, 127, 255], dtype=np.uint8),
        np.array([-(2**63), 2**63 - 1], dtype=np.int64),
        np.array([0x80000000, 0x7FC12345, 0x3F800000], dtype=np.uint32).view(np.float32),
        np.array([[True, False], [False, True]], dtype=np.bool_),
        np.empty((0, 3), dtype=np.int64),
        np.arange(3, dtype=np.float32)[::2][:1],
    )
    actual = upload_arrays(arrays, device, packed=True, pinned=True)
    for tensor, source in zip(actual, arrays, strict=True):
        uploaded = tensor.cpu().numpy()
        assert uploaded.dtype == source.dtype and uploaded.shape == source.shape
        assert uploaded.tobytes() == source.tobytes()
