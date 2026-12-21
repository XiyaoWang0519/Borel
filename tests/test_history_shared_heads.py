"""Only projection weights may follow the IPC index, even inside CUDA graphs."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from scripts.velocity.borel2_run import recipe
from test_history_grid_rollout import _layout as layout_for, _setup, _streams, match  # noqa: F401
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_model import HistoryActor
from train.history_paged_cache import merged_encode
from train.history_rank_encoder import rank_field_stacked
from train.history_shared_router import HEAD_WEIGHTS, SharedRouter, _head_weights, _layout, _matrices
from train.history_snapshot_batch import SnapshotHeads, _linear, merged_log_probs

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_share_head_switch_only_uses_the_existing_borel2_graph_recipe():
    base = recipe(21, 12, 4)
    opts = parse_resume_overrides(["ddp_shared_head_weights=true"])
    assert opts == {"ddp_shared_head_weights": True}
    assert "ddp_shared_head_weights" not in config_dict(base)
    active = replace(base, rollout_router_columns=True, ddp_shared_router=True,
                     rollout_rank_graph=True, rollout_decoder_graph=True, **opts)
    for key in ("ddp_shared_router", "rollout_rank_graph", "rollout_decoder_graph"):
        with pytest.raises(ValueError, match="ddp_shared_head_weights requires"):
            replace(active, **{key: False})
    assert active.policy_config() == base.policy_config()
    assert HistoryPPOConfig.from_payload(config_dict(active)) == active


def _remap(heads):
    # Remap two distinct live actors, with a physical hole and independent biases.
    r = SharedRouter(SimpleNamespace(rank=0, local=[0, 1]), head_weights=True)
    r.capacity = 4
    r.index = torch.tensor([2, 0, 3, 1], device=heads.device, dtype=torch.int32)
    values = {k: v[0] for k, v in heads.tensors.items()}
    matrices = _matrices(values, heads=True)
    assert matrices.keys() - _matrices(values).keys() == HEAD_WEIGHTS
    size, _ = _layout(matrices, r.capacity)
    r.flat = torch.zeros(size, device=heads.device)
    _, r.table = _layout(matrices, r.capacity, r.flat)
    for i, physical in enumerate(r.index.tolist()):
        r._write(physical, {k: v[i] for k, v in heads.tensors.items()})
    separate = SnapshotHeads(capacity=4, encoder=True, router_columns=True, decoder_graph=True,
                             device=heads.device, shared_router=r)
    separate.config, separate.eps = heads.config, heads.eps
    separate.tensors = {k: v for k, v in heads.tensors.items() if k not in r.table}
    separate._index_spans(4)
    return separate


@torch.no_grad()
def test_dense_projection_remap_and_rank_fallback_have_identical_bits():
    cfg = recipe(3, 6, 4).policy_config()
    heads = SnapshotHeads(encoder=True, decoder_graph=True, router_columns=True, device="cpu")
    actors = []
    for slot in range(2):
        torch.manual_seed(492 + slot)
        actor = HistoryActor(cfg).requires_grad_(False)
        actor.trunk[2].weight.normal_(std=.01)
        actors.append(actor)
        assert heads.slot(slot, actor) == slot
        values = heads._values(actor)
        matrices = _head_weights(actor)
        assert matrices.keys() == HEAD_WEIGHTS and len(matrices) == 21
        for key, v in matrices.items():
            assert torch.equal(values[key].view(torch.int32), v.view(torch.int32))
            assert v.shape == values[key].shape and v.data_ptr() == values[key].data_ptr()
    compact = _remap(heads)
    router = compact.shared_router
    assert len(router.table) == 73 and all(w.ndim == 3 for w in router.table.values())
    assert compact.metrics()["shared_matrix_head_bytes"] == 4 * 43.75 * 2**20
    assert compact.metrics()["shared_matrix_bytes"] == 4 * (43.75 + 77.4375) * 2**20
    for name in HEAD_WEIGHTS:
        assert torch.equal(router.dense_weight(name, 2), heads.tensors[name][:2])
    with pytest.raises(ValueError, match="dense head"):
        router.dense_weight("rk.op_b", 1)
    assert torch.equal(router.dense_weight("t1_w", 6)[5], heads.tensors["t1_w"][1])
    for name in ("t0", "t1", "bg.readers", "bg.to_state"):
        x = torch.randn(2, 3, heads.tensors[name + "_w"].size(1))
        assert torch.equal(_linear(x, heads, name, 2), _linear(x, compact, name, 2))
    x = torch.randn(6, 1849)
    opts = dict(layers=4, heads=8, eps=heads.eps, slope=.01)
    dense = rank_field_stacked(heads.tensors, x, 2, 3, **opts)
    got = rank_field_stacked(compact.tensors, x, 2, 3, shared_router=router, **opts)
    for a, b in zip(dense, got, strict=True):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    assert router._matches_learner(router._projections(actors[1]))
    actors[1].rank_encoder.out_proj.weight.data[0, 0] += .25
    assert not router._matches_learner(router._projections(actors[1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.no_grad()
def test_shared_head_graph_and_fallback_with_real_prefixes(match):
    pytest.importorskip("triton")
    from train.history_rank_graph import replay_ranks
    device = torch.device("cuda")
    cfg = recipe(7, 3, 4).policy_config()
    history, records = match
    actors, _, _, _, caches = _setup(cfg, [0, 3], device, backend="triton")
    ordinary = SnapshotHeads(encoder=True, decoder_graph=True, router_columns=True, device=device)
    for actor in actors.values():
        actor.trunk[2].weight.normal_(std=.01)
    for slot in range(4):
        assert ordinary.slot(slot, actors.get(slot, actors[0])) == slot
    ordinary.retain(actors)
    compact = _remap(ordinary)
    for i, (sizes, slots) in enumerate([([7, 4], [3, 0]), ([76, 36], [0, 3]), ([85, 27], [3, 0])]):
        for cache in caches.values():
            cache.clear()
        decisions = [records[(i + k) % len(records)] for k in range(sum(sizes))]
        streams = _streams(history, [r[1] for r in decisions])
        groups, layout, fields = layout_for(decisions, streams, sizes, slots, cfg, device)
        if i:
            # Also force the unpadded plan used with many active identities.
            pad = fields["row_pad"]
            obs = fields["obs"].float()
            s, m = layout.slots, layout.rows_per_slot
            opts = dict(layers=4, heads=8, eps=ordinary.eps, slope=.01,
                        groups=(pad // m, slots, layout.group_rows))
            ref = rank_field_stacked(ordinary.tensors, obs, s, m, **opts)
            mapped = rank_field_stacked(compact.tensors, obs, s, m, **opts,
                                        shared_router=compact.shared_router)
            replay = replay_ranks(compact, layout, slots, obs, pad, True)
            for a, b, c in zip(ref, mapped, replay, strict=True):
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))
                assert torch.equal(a.view(torch.int32), c.view(torch.int32))
        parts = [(caches[g.identity], g.keys, g.streams, g.identity) for g in groups]
        _, ps, pr, kv, grid = merged_encode(
            parts, ordinary, layout.length, return_pos=True, return_decoder_kv=True,
            rounds=[d[0] for d in decisions], return_grid_kv=True, grouped=True,
            need_memory=False)
        for graph in (False, True):
            options = dict(group_slots=slots, pos_seat=ps, pos_round=pr, decoder_kv=kv, grid_kv=grid,
                           grouped_router=True, candidate_router_triton=True, return_logits=True,
                           grouped_graph=graph, rank_graph=graph, grid_review_shared=True)
            ref = merged_log_probs(ordinary, layout, fields, None, **options)
            got = merged_log_probs(compact, layout, fields, None, **options)
            for a, b in zip(got, ref, strict=True):
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    assert set(compact.rank_graphs) == {False, True}
    assert compact.decoder_graph_replays and compact.graph_replays
