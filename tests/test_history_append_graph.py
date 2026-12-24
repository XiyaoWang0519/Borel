"""Bounded public append, with actual engine history and independent K/V pools."""
import numpy as np
import pytest
import torch

from scripts.velocity.borel2_run import recipe
from tests.support.grid import setup_grid, config
from tests.support.grid import grid_match as grid_match
from train import history_append_graph as graph
from train.history_candidate_router import router_triton_available
from train.history_config import HistoryPPOConfig, config_dict
from train.history_paged_cache import KVPagePool, PagedEntry, PagedHistoryCache, _merged_append
from train.public_history import TOKEN_DIM

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_append_graph_is_runtime_only():
    cfg = recipe(5, 6, 1)
    enabled = HistoryPPOConfig(**dict(vars(cfg), rollout_append_graph=True))
    assert "rollout_append_graph" not in config_dict(cfg)
    assert config_dict(enabled)["rollout_append_graph"]
    assert enabled.policy_config() == cfg.policy_config()
    for key in ("tf32", "rollout_triton_paged_attention", "rollout_grouped_router"):
        with pytest.raises(ValueError, match="rollout_append_graph"):
            HistoryPPOConfig(**{**vars(enabled), key: not getattr(enabled, key)})


def test_ordered_event_tiles_and_bound():
    slots = [4, 4, 0, 4, 3]
    counts = [5, 37, 55, 6, 34]
    plan = graph._plan(slots, counts)
    owners = np.full(graph.EVENTS, -1, np.int64)
    for slot, start, end in plan:
        if end:
            region = owners[start:min(start + graph.BLOCK, end)]
            assert len(region) and np.all(region == -1)
            region.fill(slot)
    assert plan[0].tolist() == [4, 0, 42]
    np.testing.assert_array_equal(owners[:sum(counts)], np.repeat(slots, counts))
    assert np.all(owners[sum(counts):] == 4)
    assert graph._plan([0], [graph.EVENTS + 1]) is None
    assert graph._plan(list(range(33)), [1] * 33) is None


def test_pack_real_public_events_and_inert_destination_tail():
    tokens = np.arange(2 * 3 * TOKEN_DIM, dtype=np.int64).reshape(2, 3, -1).astype(np.uint8)
    r = np.array([[1, 1, 1], [0, 2, 0]])
    batch, local = np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1])
    starts, ends = np.array([63, 0]), np.array([66, 2])
    table = np.array([[3, 5], [7, 0]])
    rows = np.array([255, 320, 321, 448, 449])
    meta = np.array([1, 3, 4, 0, 2]), np.array([1, 1, 1, 0, 2])
    fields, items, bounds = graph._pack([3, 1], tokens, r, r + 1, table, starts, ends,
                                        batch, local, rows, starts[batch] + local, meta, 64)
    np.testing.assert_array_equal(fields[0, :5], [3, 3, 3, 1, 1])
    np.testing.assert_array_equal(fields[1, :5], [63, 64, 65, 0, 1])
    np.testing.assert_array_equal(fields[2, :5], [0, 1, 2, graph.QUERY, graph.QUERY + 1])
    np.testing.assert_array_equal(fields[3, :5], rows)
    np.testing.assert_array_equal(fields[6:, :5], meta)
    np.testing.assert_array_equal(items[:5], tokens[batch, local])
    np.testing.assert_array_equal(bounds[2:].reshape(graph.STREAMS, -1)[:2, :2], table)
    assert np.all(fields[2:4, 5:] == -1)
    assert not bounds[:2, 2:].any() and not items[5:].any()


def _compare_pages(a, b):
    for p, q in zip(a.kv, b.kv, strict=True):
        assert torch.equal(p, q)
        assert not p[:a.page_tokens].count_nonzero()
    for name in ("memory", "decoder_kv", "grid_kv", "pos_seat", "pos_round"):
        p, q = getattr(a, name), getattr(b, name)
        assert torch.equal(p, q), name
        assert not p[:a.page_tokens].count_nonzero()
    assert a.free == b.free


@pytest.mark.skipif(not torch.cuda.is_available() or
                    not router_triton_available(torch.device("cuda"), torch.float32, 8, 16),
                    reason="CUDA and Triton required")
@torch.no_grad()
def test_append_replay_all_pages_with_growth_and_weight_changes(match):
    history, _ = match
    cfg = config(width=64, heads=4, layers=2).policy_config()
    actors, heads, pool, _, merged = setup_grid(cfg, [0, 9], "cuda", backend="triton")
    other = KVPagePool.for_actor(actors[0], decoder_layers=cfg.private_decoder_layers, pages=2)
    reference = PagedHistoryCache(actors[0], other, attention_backend="triton")
    slots = [0] * 12 + [9] * 3
    a = [PagedEntry(history, i) for i in range(len(slots))]
    b = [PagedEntry(history, i) for i in range(len(slots))]
    for step, counts in enumerate(([53] + [5] * 14, [22] + [2] * 14, [8] + [3] * 14,
                                   [9] * 14 + [4])):
        if step == 2:
            other._grow(other.pages + 10)
            pool._grow(pool.pages + 10)
            heads.tensors["e0_in_b"][9].normal_()
        heads.append_graph_enabled = False
        _merged_append(reference, a, counts, slots, heads, True)
        heads.append_graph_enabled = True
        _merged_append(merged[0], b, counts, slots, heads, True)
        _compare_pages(other, pool)
        assert [(e.length, e.pages) for e in a] == [(e.length, e.pages) for e in b]
        assert heads.append_graph_replays == step + 1
    assert 2 <= heads.append_graph_captures < heads.append_graph_replays
    assert reference.attention_kernel_calls == merged[0].attention_kernel_calls
    heads.retain([0])
    assert heads.append_graph is None
