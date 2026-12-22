"""Active private rank rows must match the original merged actor across slot reuse."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.velocity.borel2_run import recipe
from train import history_rank_graph as graph
from train.history_candidate_router import router_triton_available
from train.history_config import config_dict, HistoryPPOConfig, parse_resume_overrides
from train.history_rank_encoder import RankFieldPrivateEncoder, rank_encoder_values, rank_field_stacked
from train.history_snapshot_batch import SnapshotHeads, _pad

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_rank_graph_is_runtime_only():
    cfg = recipe(5, 6, 1)
    values = config_dict(cfg)
    assert "rollout_rank_graph" not in values
    enabled = HistoryPPOConfig(**dict(vars(cfg), rollout_rank_graph=True))
    assert config_dict(enabled)["rollout_rank_graph"]
    assert enabled.policy_config() == cfg.policy_config()
    for change in (dict(tf32=True), dict(rollout_grouped_router=False), dict(private_rank_width=160)):
        with pytest.raises(ValueError, match="rollout_rank_graph"):
            HistoryPPOConfig(**dict(vars(enabled), **change))


def test_early_ranks_require_merged_public_pages():
    cfg = recipe(34, 112, 1)
    assert "rollout_early_ranks" not in config_dict(cfg)
    opts = parse_resume_overrides(["rollout_rank_graph=true", "rollout_early_ranks=true"])
    full = HistoryPPOConfig(**(vars(cfg) | opts))
    assert config_dict(full)["rollout_early_ranks"]
    assert full.policy_config() == cfg.policy_config()
    with pytest.raises(ValueError, match="rollout_early_ranks"):
        HistoryPPOConfig(**(vars(full) | {"rollout_rank_graph": False}))
    with pytest.raises(ValueError):
        HistoryPPOConfig(**(vars(full) | {"rollout_snapshot_decoder_kv_cache": False}))


@torch.no_grad()
def test_early_rank_schedule_keeps_public_encoder_argument_free(monkeypatch):
    from train import history_snapshot_batch as merged

    cfg = recipe(34, 112, 1).policy_config()
    layout = SimpleNamespace(rows=[0, 1], slots=2, rows_per_slot=1, cands_per_slot=2)
    heads = SimpleNamespace(config=cfg, by_span={2: {"seat": torch.zeros(1)}},
                            router_columns=False, shared_router=None)
    calls = []
    fields = {"obs": torch.zeros(2, 1849, dtype=torch.uint8), "row_pad": torch.tensor([0, 1])}

    def read(h, plan, slots, obs, pad, grouped):
        assert plan is layout and h is heads and slots == [0, 1] and not grouped
        assert obs.dtype == torch.float32 and pad is fields["row_pad"]
        calls.append("hand")
        return torch.zeros(2, 1, 1024), torch.zeros(2, 1, 15, 192)

    def public():
        calls.append("public")
        return (None,) * 5

    monkeypatch.setattr(merged, "require_router_triton", lambda *_: None)
    monkeypatch.setattr(graph, "replay_ranks", read)
    opts = dict(group_slots=[0, 1], grouped_router=True, rank_graph=True,
                candidate_router_triton=True, load_public=public)
    with pytest.raises(ValueError, match="exclusive"):
        merged.merged_log_probs(heads, layout, fields, torch.empty(1), **opts)
    assert calls == []
    with pytest.raises(ValueError, match="load_public must return"):
        merged.merged_log_probs(heads, layout, fields, None, **opts)
    assert calls == ["hand", "public"]


def _layout(slots, counts):
    edges = np.cumsum([0, *counts]).tolist()
    return SimpleNamespace(rows=range(edges[-1]), slots=max(slots) + 1, rows_per_slot=max(counts),
                           group_rows=list(zip(edges[:-1], edges[1:])))


@pytest.mark.parametrize("grouped", [True, False])
def test_plans_own_every_token_including_shorter_calls(grouped):
    slots = [31, *range(30, -1, -1)] if grouped else [11, 5, 1, 0]
    counts = [70] + [1] * (len(slots) - 1)
    layout = _layout(slots, counts)
    plan = graph._tiles(slots, layout.group_rows, grouped)
    start = 0
    for repeat, block in graph._shapes(grouped):
        stop = start + graph._capacity(repeat, block)
        rows = np.full(graph.ROWS * repeat, -1, dtype=int)
        for owner, lo, end in plan[start:stop]:
            if end:
                region = rows[lo:min(lo + block, end)]
                assert len(region) and np.all(region == -1)
                region[:] = owner
        expected = np.repeat(slots, counts)
        expected = np.pad(expected, (0, graph.ROWS - len(expected)), constant_values=slots[0])
        np.testing.assert_array_equal(rows, np.repeat(expected, repeat))
        start = stop
    assert start == len(plan)


def test_rank_graph_falls_back_and_cache_clear():
    assert not graph._fits(_layout(range(4), [7, 1, 3, 9]), False)
    assert not graph._fits(_layout(range(4), [50, 30, 30, 20]), True)
    assert not graph._fits(_layout([0, 12], [50, 50]), False)
    assert graph._fits(_layout([0, 5], [75, 25]), False)
    heads = SnapshotHeads()
    heads.rank_graphs[True] = object()
    heads._allocate({"a": torch.tensor([1.])}, 4)
    assert not heads.rank_graphs
    heads.rank_graphs[False] = object()
    heads._invalidate()
    assert not heads.rank_graphs


def _heads(capacity=20):
    heads = SnapshotHeads(capacity=capacity, device="cuda")
    heads.config = recipe(11, 10, 1).policy_config()
    heads.eps = 1e-5
    module = RankFieldPrivateEncoder(1024, 192, 4, 8, .01).cuda()
    sample = rank_encoder_values(module)
    heads._allocate(sample, capacity)
    for key, value in sample.items():
        table = heads.tensors[key]
        table.normal_(std=.013).add_(value)
    return heads


def _compare(heads, slots, counts, obs):
    layout = _layout(slots, counts)
    s, m = layout.slots, layout.rows_per_slot
    grouped = s * m >= 6 * len(obs)
    pad = torch.tensor([owner * m + i for owner, count in zip(slots, counts, strict=True)
                        for i in range(count)], device="cuda")
    assert len(obs) == len(pad)
    kwargs = dict(layers=4, heads=8, eps=heads.eps, slope=.01)
    if grouped:
        ref = rank_field_stacked(heads.tensors, obs, s, m,
                                 groups=(pad // m, slots, layout.group_rows), **kwargs)
    else:
        full = rank_field_stacked(heads.tensors, _pad(obs, pad, s * m), s, m, **kwargs)
        ref = tuple(t.flatten(0, 1).index_select(0, pad).unsqueeze(1) for t in full)
    got = graph.replay_ranks(heads, layout, slots, obs, pad, grouped)
    assert got is not None
    for actual, expected in zip(got, ref, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return got


@pytest.mark.skipif(not torch.cuda.is_available() or
                    not router_triton_available(torch.device("cuda"), torch.float32, 8, 48),
                    reason="CUDA and Triton required")
@torch.no_grad()
def test_rank_graph_new_inputs_slots_and_weight_writes():
    torch.manual_seed(132)
    heads = _heads()
    for slots, counts in [([0, 6, 3, 5], [80, 13, 17, 11]), ([4, 7, 2], [72, 18, 11]),
                          ([3, 17, 8, 1], [92, 10, 17, 9]), ([9, 2, 19], [68, 23, 19])]:
        x = torch.randn(sum(counts), 1849, device="cuda")
        first = _compare(heads, slots, counts, x)
        saved = tuple(t.clone() for t in first)
        x[counts[0]:].normal_()
        heads.tensors["rk.2_f1_b"][slots[1]].normal_()
        new = _compare(heads, slots, counts, x)
        for original, keep, current in zip(first, saved, new, strict=True):
            assert torch.equal(original, keep)
            assert torch.equal(original[:counts[0]], current[:counts[0]])
            assert not torch.equal(original[counts[0]:], current[counts[0]:])
    assert heads.rank_graph_captures == 2 and heads.rank_graph_replays == 8
    for plan in heads.rank_graphs.values():
        for x in (plan.obs, plan.slot, plan.pad, plan.tiles, *plan.outputs):
            assert not x.count_nonzero().item()
