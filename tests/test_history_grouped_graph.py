"""Bounded merged-actor graph. No GPU is required to check the tile maps."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.support.grid import grid_layout, setup_grid, grid_streams, config
from tests.support.grid import grid_match as grid_match
from train import history_grouped_graph as graph
from train.history_candidate_router import router_triton_available
from train.history_config import config_dict, parse_resume_overrides
from train.history_paged_cache import merged_encode
from train.history_snapshot_batch import SnapshotHeads, merged_log_probs

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_graph_configuration_is_runtime_only():
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True)
    base = config(**flags)
    enabled = config(**flags, rollout_grouped_graph=True)
    assert "rollout_grouped_graph" not in config_dict(base)
    assert config_dict(enabled)["rollout_grouped_graph"]
    assert enabled.policy_config() == base.policy_config()
    with pytest.raises(ValueError, match="rollout_short_graph"):
        config(**flags, rollout_short_graph=True)
    short = config(**flags, rollout_grouped_graph=True, rollout_short_graph=True)
    assert "rollout_short_graph" not in config_dict(enabled)
    assert config_dict(short)["rollout_short_graph"]
    assert short.policy_config() == base.policy_config()
    for override in (dict(rollout_grouped_router=False), dict(grid_width=192)):
        with pytest.raises(ValueError, match="rollout_grouped_graph"):
            config(**{**flags, **override}, rollout_grouped_graph=True)


def test_fused_readout_configuration_is_runtime_only():
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True, rollout_grouped_graph=True,
                 candidate_router_width=384, candidate_router_heads=8)
    base = config(**flags)
    fast = config(**flags, rollout_fused_readout=True)
    assert config_dict(fast)["rollout_fused_readout"]
    assert "rollout_fused_readout" not in config_dict(base)
    assert base.policy_config() == fast.policy_config()
    for change in (dict(candidate_router_width=256), dict(rollout_grouped_graph=False)):
        with pytest.raises(ValueError, match="rollout_fused_readout"):
            config(**{**flags, **change}, rollout_fused_readout=True)


@pytest.mark.parametrize("name", ["rollout_fused_residual", "rollout_live_norm"])
def test_candidate_graph_options_need_a_graph(name):
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True, rollout_grouped_graph=True,
                 candidate_router_width=384, candidate_router_heads=8)
    changes = parse_resume_overrides([name + "=true"])
    base = config(**flags)
    trial = config(**flags, **changes)
    assert name not in config_dict(base) and config_dict(trial)[name] is True
    assert base.policy_config() == trial.policy_config()
    with pytest.raises(ValueError, match=name):
        config(**{**flags, "rollout_grouped_graph": False}, **changes)
    if name == "rollout_fused_residual":
        with pytest.raises(ValueError, match=name):
            config(**{**flags, "candidate_router_width": 256}, **changes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("block", [64, 128])
@torch.no_grad()
def test_fused_residual_uses_local_gate_with_remapped_projection(shared, block):
    pytest.importorskip("triton")
    from train.history_candidate_gate import require_gate_stack
    from train.history_grouped_router import _TileProjection

    device = torch.device("cuda")
    try:
        require_gate_stack(device, "test")
    except ValueError as e:
        pytest.skip(str(e))
    # Active slots 2 and 0 use distinct biases and gates. The optional
    # shared copy stores their matrices under different physical indices.
    plan = torch.tensor([[2, 0, 9], [0, 9, 46], [0, 0, 0]], device=device, dtype=torch.int32)
    proj = _TileProjection(plan, block, False, padded=True)
    remap = torch.tensor([1, 2, 0], device=device, dtype=torch.int32) if shared else None
    slot = torch.tensor([2] * 9 + [0] * 37, device=device)
    rng = torch.Generator(device=device).manual_seed(27254)

    def rand(*size):
        return torch.randn(*size, generator=rng, device=device)

    gate = rand(3, 4, 384)[:, 2]
    gate[:, :8] = gate.new_tensor([0., -0., .5, -.5, 1., .49999997, -1., .50000006])
    start, x = rand(46, 384), rand(46, 384)
    w, bias = rand(3, 384, 384).transpose(1, 2), rand(3, 384)
    mid = start + proj(x, w, bias, weight_slots=remap)
    trial = proj(x, w, bias, weight_slots=remap, residual=start)
    assert torch.equal(mid.view(torch.int32), trial.view(torch.int32))
    h = rand(46, 1536)
    w = rand(3, 1536, 384).transpose(1, 2)
    end = mid + proj(h, w, bias, weight_slots=remap)
    ref = torch.lerp(start, end, gate.index_select(0, slot))
    got = proj(h, w, bias, weight_slots=remap, residual=mid, start=start, gate=gate)
    assert torch.isfinite(got).all() and torch.equal(ref.view(torch.int32), got.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("capacity", [graph.CANDIDATES, graph.SHORT_CANDIDATES])
@torch.no_grad()
def test_five_rank_readout(capacity):
    pytest.importorskip("triton")
    from train.history_grouped_router import fused_rank_readout, rank_readout

    rng = torch.Generator(device="cuda").manual_seed(33504)
    params = dict(generator=rng, device="cuda")
    projected = torch.randn(128, 15, 384, **params)
    rows = torch.randint(128, (capacity,), **params).sort().values
    top = torch.randint(15, (capacity, 5), **params)
    weights = torch.randint(9, top.shape, **params).float()
    weights[::13] = 0
    weights /= weights.sum(-1, keepdim=True).clamp_min(1.)
    ref = rank_readout(projected, rows, top, weights)
    got = fused_rank_readout(projected, rows, top, weights)
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    with pytest.raises(ValueError, match="rank readout"):
        fused_rank_readout(projected, rows[:-1], top[:-1], weights[:-1])
    with torch.enable_grad(), pytest.raises(ValueError, match="rank readout"):
        fused_rank_readout(projected, rows, top, weights)


def test_grouped_tile_configuration_is_runtime_only():
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True, candidate_router_heads=8,
                 candidate_router_slots=8, candidate_router_width=384)
    base = config(**flags)
    enabled = config(**flags, rollout_grouped_tiles=True)
    assert "rollout_grouped_tiles" not in config_dict(base)
    assert config_dict(enabled)["rollout_grouped_tiles"]
    assert enabled.policy_config() == base.policy_config()
    for override in (dict(rollout_grouped_router=False),
                     dict(candidate_router_width=256)):
        with pytest.raises(ValueError, match="rollout_grouped_tiles"):
            config(**{**flags, **override}, rollout_grouped_tiles=True)


@pytest.mark.parametrize("name", ["candidate_tiled_feedback", "candidate_split_report"])
def test_candidate_tiling_is_runtime_only(name):
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True, candidate_router_heads=8,
                 candidate_router_slots=8, candidate_router_width=384)
    base = config(**flags)
    enabled = config(**flags, **{name: True})
    assert name not in config_dict(base)
    assert config_dict(enabled)[name]
    assert enabled.policy_config() == base.policy_config()
    for override in (dict(rollout_grouped_router=False),
                     dict(candidate_router_heads=4), dict(candidate_router_width=256)):
        with pytest.raises(ValueError, match=name):
            config(**{**flags, **override, name: True})


@pytest.mark.parametrize("sizes,counts", [
    ([1], [1]), ([64, 1, 34], [1537, 2, 4563]),
    ([1] * 31 + [97], [1] * 31 + [graph.CANDIDATES - 31]),
])
@pytest.mark.parametrize("shapes", [graph._SHAPES, graph._WIDE_SHAPES])
def test_graph_tiles_cover_only_their_live_slot(sizes, counts, shapes):
    def bounds(n):
        stop = np.cumsum(n)
        return list(zip(stop - n, stop))

    layout = SimpleNamespace(group_rows=bounds(sizes), group_cands=bounds(counts))
    slots = np.arange(len(sizes)) * 2 + 3
    plan = graph._make_tiles(slots, layout, shapes)
    start = 0
    for repeat, block in shapes:
        end = start + graph._capacity(repeat, block)
        active = []
        expected = np.repeat(slots, np.array(sizes) * repeat if repeat else counts)
        for slot, row, stop in plan[start:end]:
            if stop:
                active.extend((slot, i) for i in range(row, min(row + block, stop)))
            else:
                assert (slot, row) == (0, 0)
        assert active == list(zip(expected, range(len(expected))))
        start = end
    assert start == len(plan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("grouped_tiles,full", [(False, False), (True, False),
                                                (False, True), (True, True)])
def test_graph_weights_padding_replay_and_fallback(match, grouped_tiles, full, monkeypatch):
    device = torch.device("cuda")
    if not router_triton_available(device, torch.float32, 8, 8):
        pytest.skip("Triton required")
    history, records = match
    shape = dict(action_width=256, candidate_router_heads=8, candidate_router_width=384,
                 negative_slope=.01, grid_width=128) if full else {}
    cfg = config(heads=2, **shape).policy_config()
    actors, heads, _, _, caches = setup_grid(cfg, [0, 2, 5], device, backend="triton")

    def check(sizes, slots, first=0, wide=False, shared=False, candidates=None,
              live_norm=False, fused_residual=False):
        for cache in caches.values():
            cache.clear()
        decisions = [records[(i + first) % len(records)] for i in range(sum(sizes))]
        if wide:
            *prefix, cards = decisions[0]
            decisions[0] = (*prefix, np.tile(cards, (graph.CANDIDATES // len(cards) + 1, 1)))
        if candidates is not None:
            *prefix, cards = decisions[0]
            count = candidates - sum(len(d[-1]) for d in decisions[1:])
            assert count > 0
            decisions[0] = (*prefix, np.tile(cards, (count // len(cards) + 1, 1))[:count])
        streams = grid_streams(history, [r[1] for r in decisions])
        groups, layout, fields = grid_layout(decisions, streams, sizes, slots, cfg, device)
        parts = [(caches[g.identity], g.keys, g.streams, g.identity) for g in groups]
        _, ps, pr, kv, grid = merged_encode(
            parts, heads, layout.length, return_pos=True, return_decoder_kv=True,
            rounds=[d[0] for d in decisions], return_grid_kv=True, grouped=True,
            need_memory=False)
        kwargs = dict(pos_seat=ps, pos_round=pr, decoder_kv=kv, grid_kv=grid,
                      group_slots=slots, grouped_router=True, candidate_router_triton=True,
                      return_logits=True)
        ref = merged_log_probs(heads, layout, fields, None, **kwargs)
        kwargs["grid_review_shared"] = shared
        if grouped_tiles:
            eager = merged_log_probs(heads, layout, fields, None, grouped_tiles=True, **kwargs)
            torch.testing.assert_close(eager, ref, atol=0, rtol=0)
        got = merged_log_probs(heads, layout, fields, None, grouped_graph=True,
                               short_graph=candidates is not None, grouped_tiles=grouped_tiles,
                               fused_readout=shared, live_norm=live_norm,
                               fused_residual=fused_residual, **kwargs)
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        return got[1]

    initial = check([3, 1, 2], [0, 2, 5])
    captured = heads.router_graph
    assert captured is not None and captured.replays == 1
    snapshot = initial.clone()
    check([1], [2], first=1)
    assert captured.replays == 2
    assert torch.equal(initial, snapshot)
    # A learner rewrite at a fixed slot must be visible without a recapture.
    actors[0].candidate_router.score_head[2].bias.add_(2)
    assert heads.slot(0, actors[0]) == 0
    changed = check([3, 1, 2], [0, 2, 5])
    assert not torch.equal(changed, snapshot)
    assert captured is heads.router_graph and captured.replays == 3
    check([1], [0], wide=True)
    assert captured.replays == 3
    assert heads.metrics()["graph_attempts"] == 4
    assert heads.metrics()["graph_replays"] == 3
    assert heads.metrics()["graph_captures"] == 2
    for key in ("obs", "cand", "cand_row", "eff_prefix", "seat"):
        assert not captured.fields[key].count_nonzero().item()
    assert not captured.ranks.count_nonzero().item()
    assert not captured.state.count_nonzero().item()
    assert not captured.score_terms.count_nonzero().item()
    if full:
        check([3, 1, 2], [0, 2, 5], shared=True)
        recaptured = heads.router_graph
        assert recaptured is not captured and recaptured.review_shared
        check([3, 1, 2], [0, 2, 5], first=1, shared=True)
        assert recaptured.replays == 2
        # Interleave two capacities in the same pool and exercise the
        # regular graph when the separate small capture limit is reached.
        monkeypatch.setattr(graph, "MAX_SHORT_GRAPHS", 1)
        for total in (5120, 5121, 5119, 8192, 5120):
            check([3, 1, 2], [0, 2, 5], shared=True, candidates=total)
        check([1], [0], shared=True, candidates=42)
        assert heads.router_graph is recaptured
        assert set(recaptured.short_graphs) == {6}
        assert set(recaptured.graphs) == {1, 6}
        assert heads.metrics()["short_graph_replays"] == 3
        assert heads.metrics()["short_graph_captures"] == 1
        assert not recaptured.score_terms.count_nonzero().item()
        assert heads.metrics()["readout_replays"] == 8
        assert heads.readout_checks == 3 and heads.readout_rejected == 0
        from train import history_grouped_router as grouped

        monkeypatch.setattr(grouped, "fused_rank_readout",
                            lambda *args: grouped.rank_readout(*args) + 1.)
        check([1, 1], [0, 2], shared=True)
        check([1, 1], [0, 2], first=1, shared=True)
        assert heads.readout_checks == 4 and heads.readout_rejected == 1
        assert heads.readout_replays == 8
        for count in (8123, 153, 5121, 241):
            check([3, 1, 2], [0, 2, 5], shared=True, candidates=count, live_norm=True)
        assert heads.router_graph is not recaptured and heads.router_graph.live_norm
        assert heads.router_graph.replays == 4
    if full and torch.cuda.get_device_capability()[0] >= 8:
        from tests.helpers import torch_mode

        previous = heads.router_graph
        with torch_mode(tf32=True):
            check([3, 1, 2], [0, 2, 5])
            assert heads.router_graph is not previous and heads.router_graph.tf32
            check([3, 1, 2], [0, 2, 5], first=1)
            assert heads.router_graph.replays == 2
        check([3, 1, 2], [0, 2, 5])
        assert not heads.router_graph.tf32
    for i in range(6, 12):
        heads.slot(i, actors[0])
    assert heads.router_graph is None
    heads._invalidate()
    assert heads.router_graph is None


def test_candidate_partials_do_not_affect_collection_or_checkpoint_layout():
    flags = dict(candidate_router_triton=True, candidate_router_heads=8,
                 candidate_router_slots=8, candidate_router_width=384)
    base = config(**flags)
    enabled = config(**flags, learner_candidate_partials=True)
    assert "learner_candidate_partials" not in config_dict(base)
    assert config_dict(enabled)["learner_candidate_partials"]
    assert enabled.policy_config() == base.policy_config()
    for override in (dict(candidate_router_triton=False),
                     dict(candidate_router_heads=4), dict(candidate_router_width=256)):
        with pytest.raises(ValueError, match="learner_candidate_partials"):
            config(**{**flags, **override}, learner_candidate_partials=True)


def test_router_columns_only_change_the_grouped_stack():
    flags = dict(batch_snapshot_policies=True, candidate_router_triton=True,
                 rollout_grouped_router=True, candidate_router_heads=8,
                 candidate_router_slots=8, candidate_router_width=384)
    base = config(**flags)
    enabled = config(**flags, rollout_router_columns=True)
    assert "rollout_router_columns" not in config_dict(base)
    assert config_dict(enabled)["rollout_router_columns"]
    assert enabled.policy_config() == base.policy_config()
    for override in (dict(rollout_grouped_router=False),
                     dict(candidate_router_heads=4), dict(candidate_router_width=256)):
        with pytest.raises(ValueError, match="rollout_router_columns"):
            config(**{**flags, **override}, rollout_router_columns=True)


def test_router_columns_survive_growth_and_trim_without_extra_weights():
    stack = SnapshotHeads(router_columns=True)
    keys = {"cr.rounds.1.kv_proj_x.weight": (768, 384), "cr.rounds.1.cand_ffn.2.weight": (384, 1536),
            "cr.rounds.0.q_proj_x.weight": (384, 384), "cr.rounds.0.cand_ffn.0.weight": (1536, 384)}
    shapes = dict(keys, other=(384, 384), **{"cr.score_head.2.weight": (1, 384),
                                           "cr.cand_in_proj.weight": (384, 256)})
    values = {k: torch.randn(s) for k, s in shapes.items()}
    stack._allocate(values, 4)
    for name, v in values.items():
        stack.tensors[name][0].copy_(v)

    def check():
        for name, v in values.items():
            n, k = v.shape
            weights = stack.by_span[2][name]
            assert weights.stride() == ((n*k, 1, n) if name in keys else (n*k, k, 1))
            assert torch.equal(weights[0], v)
            assert not weights[1].count_nonzero()
        assert stack.bytes == stack.capacity * sum(x.numel() * x.element_size() for x in values.values())

    check()
    stack._allocate(values, 12)
    check()
    stack.retain([])
    assert stack.capacity == 4
    check()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_router_columns_on_live_and_rewritten_slots(match):
    device = torch.device("cuda")
    if not router_triton_available(device, torch.float32, 8, 8):
        pytest.skip("Triton required")
    history, records = match
    cfg = config(heads=2, action_width=256, candidate_router_heads=8,
                 candidate_router_width=384, negative_slope=.01, grid_width=128).policy_config()
    actors, ordinary, _, _, caches = setup_grid(cfg, [0, 2, 5], device, backend="triton")
    packed = SnapshotHeads(encoder=True, device=device, router_columns=True)
    for i in range(6):
        assert packed.slot(i, caches.get(i, caches[0]).actor) == i
    packed.retain([0, 2, 5])
    name = "cr.rounds.0.kv_proj_x.weight"
    assert packed.tensors[name].stride(1) == 1 and ordinary.tensors[name].stride(2) == 1
    assert packed.bytes == ordinary.bytes
    for step, slots in enumerate(([0, 2, 5], [5, 0, 2], [2, 5, 0])):
        if step:
            actors[0].candidate_router.rounds[0].v_proj_x.weight.add_(.001)
            for table in (ordinary, packed):
                assert table.slot(0, actors[0]) == 0
                assert not table.stale(0, actors[0])
        for cache in caches.values():
            cache.clear()
        decisions = [records[(i + step) % len(records)] for i in range(6)]
        streams = grid_streams(history, [r[1] for r in decisions])
        groups, layout, fields = grid_layout(decisions, streams, [1, 3, 2], slots, cfg, device)
        parts = [(caches[g.identity], g.keys, g.streams, g.identity) for g in groups]
        _, ps, pr, kv, grid = merged_encode(
            parts, ordinary, layout.length, return_pos=True, return_decoder_kv=True,
            rounds=[d[0] for d in decisions], return_grid_kv=True, grouped=True, need_memory=False)
        args = dict(pos_seat=ps, pos_round=pr, decoder_kv=kv, grid_kv=grid, group_slots=slots,
                    grouped_router=True, candidate_router_triton=True, return_logits=True)
        ref = merged_log_probs(ordinary, layout, fields, None, **args)
        for capture in (False, True):
            got = merged_log_probs(packed, layout, fields, None, grouped_graph=capture, **args)
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert packed.graph_captures == 1 and packed.graph_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_wide_grouped_tiles_preserve_real_fp32_projections():
    pytest.importorskip("triton")
    from train.history_grouped_router import _Projection

    torch.manual_seed(9286)
    device = torch.device("cuda")
    slots = [2, 0, 4, 1]
    ranges = [(0, 513), (513, 518), (518, 728), (728, 951)]
    for board in (False, True):
        base = _Projection(slots, ranges, device, 32 if board else 64)
        tuned = _Projection(slots, ranges, device, 32 if board else 128, wide_board=board)
        for k, n in [(384, 1536), (1536, 384), (384, 768), (384, 384), (256, 384),
                     (32, 64), (32, 128)]:
            x = torch.randn(951, k, device=device)
            w = torch.randn(5, n, k, device=device)
            b = torch.randn(5, n, device=device)
            torch.testing.assert_close(tuned(x, w, b, .01), base(x, w, b, .01), atol=0, rtol=0)
