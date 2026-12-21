"""Direct summary pages must preserve unused pages, sparse slots and version changes."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.velocity.borel2_run import recipe
from train import history_summary_pages as pages
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_model import HistoryActor, PublicStream
from train.history_paged_cache import (KVPagePool, PagedEntry, PagedHistoryCache,
                                       _merged_project_summary_kv, merged_encode)
from train.history_snapshot_batch import SnapshotHeads, merged_summarize
from test_history_model import valid_token

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_summary_pages_config_and_stack(monkeypatch):
    cfg = recipe(926, 9, 1)
    assert "rollout_summary_pages" not in config_dict(cfg)
    options = parse_resume_overrides(["rollout_summary_graph=true", "rollout_summary_pages=true"])
    chosen = HistoryPPOConfig(**(vars(cfg) | options))
    assert config_dict(chosen)["rollout_summary_pages"] and chosen.policy_config() == cfg.policy_config()
    for changes in (dict(rollout_summary_graph=False), dict(private_decoder_layers=2),
                    dict(grid_width=64), dict(rollout_snapshot_decoder_kv_cache=False)):
        with pytest.raises(ValueError, match="rollout_summary_pages"):
            HistoryPPOConfig(**(vars(chosen) | changes))
    with pytest.raises(ValueError, match="rollout_summary_pages"):
        pages.require_page_stack(torch.device("cpu"))
    from train import history_candidate_gate

    monkeypatch.setattr(history_candidate_gate, "require_gate_stack", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA L4")
    with pytest.raises(ValueError, match="requires NVIDIA L40S"):
        pages.require_page_stack(torch.device("cuda"))


def test_summary_pages_padding_frontiers():
    accepted = 0
    # Independent failed intervals from the two full L40S sweeps.
    bad = {8: (129, 180), 9: (129, 160), 10: (129, 144), 11: (129, 130), 12: (65, 120)}
    for s in range(27):
        for m in range(35):
            for n in range(64, 194):
                value = pages._padded_length(s, m, n)
                short = 1 <= s <= 24 and 1 <= m <= 4 and s * m <= 32
                extended = s == 1 and 5 <= m <= 12 or s == 2 and m in (6, 8)
                unsafe = s == 1 and m in bad and bad[m][0] <= n <= bad[m][1]
                if (short or extended) and 65 <= n <= 192 and not unsafe:
                    assert value == (128 if n <= 128 else 192)
                    accepted += 1
                else:
                    assert value is None
    assert accepted == 8546


def test_summary_pages_descriptor_zeros_holes_and_extra_pages():
    entries = [PagedEntry(PublicStream(i), 0, n, [9, 13, 2], round=18 + i, sum_pages=[7 + i])
               for i, n in enumerate((1, 64, 65, 128, 129, 192))]
    idx = np.asarray([7, 0, 1, 2, 4, 6])
    meta = pages._describe(entries, idx, 9)
    assert not meta[[3, 5, 8]].any() and meta.dtype == np.int32 and meta.flags.c_contiguous
    for i, e in enumerate(entries):
        assert meta[idx[i]].tolist() == [e.length, e.round, 9, 13 if i >= 2 else 0,
                                        2 if i >= 4 else 0, 7 + i]


def _actors(device):
    torch.manual_seed(1623)
    cfg = recipe(97, 6, 1).policy_config()
    return [HistoryActor(cfg).eval().to(device) for _ in range(2)]


def _stack(actors):
    heads = SnapshotHeads(4, device=actors[0].bos.device, encoder=True)
    for i, actor in enumerate([actors[0], actors[0], actors[1]]):
        assert heads.slot(11 + i, actor) == i
    return heads


def _wave(actors, heads, length, salt, *, fast):
    heads.summary_graph_enabled = heads.summary_pages_enabled = fast
    pool = KVPagePool.for_actor(actors[0], decoder_layers=3, pages=2 + salt)
    parts = []
    for group, indices in enumerate(((0, 1), (2,))):
        cache = PagedHistoryCache(actors[group], pool, chunk_size=64)
        streams = []
        for i in indices:
            stream = PublicStream(i)
            for j in range(length - 1 - i * 19):
                stream.append_token(valid_token((j + i + salt) % 4, 7 + (j + salt) % 90, j % 28),
                                    0, j % 4)
            streams.append(stream)
        parts.append((cache, [(i, i) for i in indices], streams, 2 * group))
    out = merged_encode(parts, heads, 5, rounds=[1] * 3, return_pos=True,
                        return_decoder_kv=True, return_grid_kv=True)
    assert all(e.round == 1 and len(e.sum_pages) == 1 and e.length == 1
               for cache, *_ in parts for e in cache.entries.values())
    assert pool.grows >= 2 and pool.used_pages == 6
    return (*out[:3], pool.memory, pool.pos_seat, pool.pos_round, pool.decoder_kv, pool.grid_kv, *pool.kv)


def _compare(actors, heads, length, salt):
    with torch.no_grad():
        control = _wave(actors, heads, length, salt, fast=False)
        actual = _wave(actors, heads, length, salt, fast=True)
        for a, b in zip(actual, control, strict=True):
            assert a.is_contiguous() and b.is_contiguous()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return actual[0]


def test_summary_pages_cpu_fallback():
    actors = _actors("cpu")
    heads = _stack(actors)
    _compare(actors, heads, 85, 0)
    assert not heads.summary_page_graphs and heads.summary_page_attempts == 1
    assert not heads.summary_page_writes and not heads.summary_page_checks


@pytest.fixture
def stack(no_tf32):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        pages.require_page_stack(torch.device("cuda"))
    except ValueError:
        pytest.skip("outside the measured L40S stack")
    actors = _actors("cuda")
    return actors, _stack(actors)


def test_summary_pages_replay_after_pool_and_weight_change(stack):
    actors, heads = stack
    for i, length in enumerate((128, 150, 65, 192, 129)):
        before = _compare(actors, heads, length, i)
        with torch.no_grad():
            actors[1].round_summarizer.slot_embed.normal_(0, .05)
            assert heads.slot(13, actors[1]) == 2
        # Force the first-use result to be available before the next probe.
        torch.cuda.synchronize()
        after = _compare(actors, heads, length, i)
        assert torch.equal(before[:2], after[:2])
        assert not torch.equal(before[2], after[2])
        _compare(actors, heads, length, i + 1)  # new events, seats and allocations
    metrics = heads.metrics()
    assert metrics["summary_page_captures"] == 2 and metrics["summary_page_rejected"] == 0
    assert metrics["summary_page_writes"] == 10 and metrics["summary_page_checks"] == 5
    heads._drop_graphs()
    assert not heads.summary_page_graphs


def test_summary_pages_reject_changed_projection(stack, monkeypatch):
    actors, heads = stack
    compute = pages._PageGraphs._compute

    def corrupt(self, *args):
        x, a, grid = compute(self, *args)
        return x, a, grid + 1.

    monkeypatch.setattr(pages._PageGraphs, "_compute", corrupt)
    _compare(actors, heads, 150, 1)
    torch.cuda.synchronize()
    _compare(actors, heads, 150, 2)
    assert heads.summary_page_rejected == heads.summary_page_checks == 1
    assert not heads.summary_page_writes and not heads.summary_page_graphs[192].pending


@torch.no_grad()
def test_summary_pages_wrap_and_stream_guard(stack):
    actors, heads = stack
    pool = KVPagePool.for_actor(actors[0], decoder_layers=3, pages=8)
    cache = PagedHistoryCache(actors[0], pool)
    entries = [PagedEntry(PublicStream(i), 0, 129 - i * 33, pool.allocate(3),
                          round=17 + i) for i in range(2)]
    slots = [2, 0]
    pool.memory[64:].normal_()
    pool.pos_seat[64:].random_(1, 5)
    heads.summary_pages_enabled = heads.summary_graph_enabled = True
    trial = pages.prepare_pages(cache, heads, entries, slots)
    assert trial is not None and not trial.verified
    memory, seats, _, _ = cache._gather_outputs(entries, 129, decoder_kv=False)
    summary = merged_summarize(heads, slots, memory, torch.tensor([128, 95], device="cuda"),
                               seats, torch.tensor([17, 18], device="cuda"), check_pages=True)
    cache._store_summaries(entries, summary, project_kv=lambda rows, flat:
                           _merged_project_summary_kv(pool, heads, rows, flat, slots, 4))
    trial.check(pool, heads, entries)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        assert pages.prepare_pages(cache, heads, entries, slots) is None
    trial = pages.prepare_pages(cache, heads, entries, slots)
    assert trial is not None and trial.verified
    buffers = pool.memory, pool.pos_seat, pool.pos_round, pool.decoder_kv, pool.grid_kv
    control = [t.clone() for t in buffers]
    for e in entries:
        rows = cache._summary_rows(e, e.round)
        assert np.array_equal(rows, 64 * e.sum_pages[0] + 4 * (e.round - 16) + np.arange(4))
        for t in buffers:
            t[rows] = 0
    trial.write(pool, heads)
    for t, ref in zip(buffers, control, strict=True):
        assert torch.equal(t.view(torch.uint8), ref.view(torch.uint8))
