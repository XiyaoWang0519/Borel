"""Bounded public-only summaries keep the normal identity and event masks."""
from types import SimpleNamespace

import pytest
import torch

from scripts.velocity.borel2_run import recipe
from train import history_summary_graph as sg
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_round_summary import RoundSummarizer
from train.history_snapshot_batch import SUMMARIZER_PREFIX, SnapshotHeads, merged_summarize

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_summary_graph_config_and_bounds():
    cfg = recipe(29, 9, 1)
    assert "rollout_summary_graph" not in config_dict(cfg)
    flag = parse_resume_overrides(["rollout_summary_graph=true"])
    chosen = HistoryPPOConfig(**dict(vars(cfg), **flag))
    assert chosen.rollout_summary_graph and chosen.policy_config() == cfg.policy_config()
    for values in (dict(tf32=True), dict(round_summary_layers=1), dict(rollout_grouped_router=False)):
        with pytest.raises(ValueError, match="rollout_summary_graph"):
            HistoryPPOConfig(**dict(vars(chosen), **values))
    for shape in ((1, 1, 65), (16, 2, 128), (8, 4, 107)):
        assert sg._fits(*shape)
    for shape in ((1, 1, 64), (2, 3, 129), (1, 5, 95), (17, 1, 90), (9, 4, 104)):
        assert not sg._fits(*shape)


def _heads(device):
    heads = SnapshotHeads(8, device=device, encoder=True, summary_graph=True)
    heads.config = SimpleNamespace(width=128, heads=8, round_summary_tokens=4,
                                   round_summary_layers=2, max_rounds=16, negative_slope=.01)
    values = [RoundSummarizer(128, 8, 4, 2, 16, .01).to(device).values() for _ in range(8)]
    heads.tensors = {SUMMARIZER_PREFIX + k: torch.stack([v[k] for v in values]) for k in values[0]}
    heads._index_spans(heads.capacity)
    return heads


def _batch(slots, t, device):
    n = len(slots)
    memory = torch.randn(n, t, 128, device=device)
    lengths = torch.randint(0, t, (n,), device=device)
    lengths[0] = t - 1
    seats = torch.randint(0, 5, (n, t), dtype=torch.uint8, device=device)
    seats[:, 0] = 0
    rounds = torch.arange(n, device=device) * 5 % 16
    return memory, lengths, seats, rounds


def _compare(heads, slots, fields):
    heads.summary_graph_enabled = False
    ref = merged_summarize(heads, slots, *fields)
    heads.summary_graph_enabled = True
    got = merged_summarize(heads, slots, *fields)
    assert torch.equal(ref.view(torch.int32), got.view(torch.int32))
    return got


@torch.no_grad()
def test_summary_graph_cpu_and_oversize_fallback(device):
    heads = _heads(device)
    for slots, size in [([0, 1], 129), ([2], 64), ([0] * 5, 81)]:
        _compare(heads, slots, _batch(slots, size, device))
    assert heads.summary_graph is None
    assert heads.summary_graph_attempts == 3 and not heads.summary_graph_replays
    if torch.device(device).type == "cpu":
        _compare(heads, [1, 0], _batch([1, 0], 99, device))
        assert heads.summary_graph is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_summary_graph_preserves_every_replayed_shape_and_slot_write():
    torch.manual_seed(30321)
    heads = _heads("cuda")
    layouts = [([0], 128), ([1, 0], 87), ([0, 1, 7, 0], 107), ([4, 4, 4, 4], 119),
               ([0, 0, 0, 0, 7, 3], 65), ([4, 0, 4, 6, 7], 107), ([7, 7, 6, 2], 128)]
    kept = []
    for k in range(3):
        if k:
            # New contents at the same addresses, all prior graph keys revisited.
            for v in heads.tensors.values():
                v[0].copy_(v[5 if k == 1 else 6])
        for slots, t in layouts[::1 if k % 2 == 0 else -1]:
            fields = _batch(slots, t, "cuda")
            y = _compare(heads, slots, fields)
            if not kept:
                kept.append((y, y.clone()))
    assert torch.equal(*kept[0])
    graph = heads.summary_graph
    assert graph.checked[1, 1, 128] and graph.checked[8, 2, 128]
    assert heads.summary_graph_checks == len(graph.checked)
    assert heads.summary_graph_replays > heads.summary_graph_checks
    assert heads.summary_graph_captures == len(graph.graphs)
    assert all(not x.count_nonzero() for x in (graph.memory, graph.seats, graph.lengths, graph.rounds))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    calls = heads.summary_graph_replays
    with torch.cuda.stream(stream):
        _compare(heads, [0], _batch([0], 128, "cuda"))
    torch.cuda.current_stream().wait_stream(stream)
    assert heads.summary_graph_replays == calls
    heads._drop_graphs()
    assert heads.summary_graph is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_summary_graph_rejects_a_different_first_result(monkeypatch):
    heads = _heads("cuda")
    slots = [3, 0, 3]
    fields = _batch(slots, 113, "cuda")
    original = sg._Summaries._body

    def corrupt(self, *args):
        return original(self, *args) + .05

    monkeypatch.setattr(sg._Summaries, "_body", corrupt)
    for _ in range(2):
        _compare(heads, slots, fields)
    assert heads.summary_graph_rejected == heads.summary_graph_checks == heads.summary_graph_replays == 1
    assert heads.summary_graph.checked == {(4, 2, 113): False}
