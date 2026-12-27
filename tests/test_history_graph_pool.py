"""Exercise the real capture boundaries on CPU with replaceable CUDA scratch."""
from contextlib import nullcontext
import gc
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.test_history_adam_graph import _create
from train.history_adam_graph import AdamStepGraph
from train.history_append_graph import _AppendGraph
from train.history_clip_graph import GradientClipGraph
from train.history_decoder_graph import _DecoderGraph
from train.history_gradients import ActorGradientClipper
from train.history_graph_pool import GraphPool
from train.history_grouped_graph import _RouterGraph
from train.history_rank_graph import _RankGraph
from train.history_snapshot_weights import SnapshotHeads
from train.history_summary_graph import _Summaries
from train.history_summary_pages import _PageGraphs


@pytest.fixture
def cuda(monkeypatch):
    waits, handles = [], []

    class Stream:
        def wait_stream(self, other):
            waits.append((self, other))

    class Graph:
        def capture_begin(self, *, pool):
            handles.append(pool)

        def capture_end(self):
            pass

    current = Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: current)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: Stream())
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setitem(sys.modules, "train.history_grouped_router", SimpleNamespace(
        _TileProjection=lambda *a, **kw: None, fused_rank_readout=object(), rank_readout=object()))
    return current, waits, handles


def test_owner_and_last_graph_release(cuda, monkeypatch):
    current, waits, handles = cuda
    pool = GraphPool()
    device = torch.device("cuda")
    assert pool.accepts(device)
    assert not handles
    first = torch.cuda.CUDAGraph()
    with pool.capture_stream(), pool.record(first):
        pass
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "current_stream", lambda d: object())
        assert not pool.accepts(device)
    with monkeypatch.context() as m:
        m.setattr("train.history_graph_pool.get_ident", lambda: -1)
        assert not pool.accepts(device)
    assert pool.accepts(device)
    del first
    gc.collect()
    with pytest.raises(RuntimeError, match="abort"):
        with pool.capture_stream(), pool.record(torch.cuda.CUDAGraph()):
            raise RuntimeError("abort")
    assert handles[0] is not handles[1]
    assert waits == [(pool.stream, current), (current, pool.stream)] * 2


@pytest.mark.parametrize("shared", [False, True])
@torch.no_grad()
def test_all_capture_destinations_survive_scratch_reuse(cuda, shared):
    current, waits, handles = cuda
    heads = SnapshotHeads()
    heads.config = SimpleNamespace(candidate_router_width=2)
    options = dict(graph_pool=heads.graph_pool) if shared else {}
    x = torch.zeros(1, 128)
    pages = SimpleNamespace(memory=x, device=x.device, page_tokens=64, width=128)
    fields = dict(obs=x, cand=x, cand_row=x[:, 0], eff_prefix=x[:, 0], seat=x[:, 0])
    rank = _RankGraph(heads, x, True, **options)
    decoder = _DecoderGraph(x, **options)
    append = _AppendGraph(pages, **options)
    summary = _Summaries(x, **options)
    paged = _PageGraphs(x, 192, **options)
    grouped = _RouterGraph(fields, x, x, (x, x), False, **options)
    params, opts = _create("cpu")
    for p in params:
        p.grad = torch.ones_like(p)
    clip = GradientClipGraph(ActorGradientClipper(params[:3], params[:2]), params[3:], 1.,
                             fixed_grads=True, **options)
    adam = AdamStepGraph(*opts, fixed_grads=True, **options)
    wrappers = rank, decoder, append, summary, paged, grouped, clip, adam
    for wrapper in wrappers:
        assert wrapper.pool.accepts(x.device)
    if shared:
        assert all(w.pool is heads.graph_pool for w in wrappers)
    else:
        assert len({w.pool for w in wrappers}) == len(wrappers)

    # Poison every simulated graph allocation after capture, including views.
    scratch = []

    def result(*shape):
        value = torch.full(shape, 7.)
        scratch.append(value)
        return value

    rank._body = lambda h: (result(128, 1, 1024), result(128, 1, 15, 192))
    decoder._body = lambda h, p: result(128, 1024)
    append._body = lambda h, p, l: p.memory.copy_(result(1, 128))
    summary._compute = lambda h, s, m: result(s * m, 4, 128)
    paged._compute = lambda h, s, m: (result(s, m * 4, 128), result(s * m * 4, 3, 2, 128),
                                     result(s, m * 4, 256))

    def router(tensors, cfg, eps, layout, capacity, *args):
        grouped.score_terms[:capacity].copy_(result(capacity, 2))
        return result(capacity)

    grouped._body = router
    rank._capture(heads)
    decoder._capture(heads, x)
    append._capture(heads, pages, None)
    summary._capture(heads, 2, 1)
    paged._capture(heads, 3, 2)
    graph, bias, _ = grouped._capture(heads, None, 12)
    assert clip._prepare([p.grad for p in params])
    clip._eager = lambda: (result(), result(), (result(), result()))
    clip._capture()
    for opt in opts:
        opt.step()  # initialize the optimizer state outside capture
        opt.step = lambda: None  # CPU Adam cannot run in capturable mode
    assert adam._capture([p.grad for p in params])
    assert len(handles) == len(wrappers)
    assert len(set(handles)) == (1 if shared else len(wrappers))
    assert waits == [pair for w in wrappers for pair in
                     ((w.pool.stream, current), (current, w.pool.stream))]
    for t in scratch:
        t.fill_(float("nan"))
    a, c, encoder = clip.outputs
    for out in (*rank.outputs, decoder.output, pages.memory, summary.graphs[2, 1][1],
                *paged.graphs[3, 2][1], grouped.score_terms[:12], bias, a, c, *encoder):
        assert (out == 7).all()
    assert graph is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
@torch.no_grad()
def test_mixed_buckets_match_eager_and_reserve_less(monkeypatch, exact_torch):
    """Use real Borel 2 kernels. Keep private results live across unrelated public work."""
    pytest.importorskip("triton")
    from scripts.velocity.borel2_run import recipe
    from tests.support.grid import grid_layout
    from tests.test_history_adam_graph import _same
    from tests.test_history_full_hand_graph import _full_batch
    from tests.test_history_summary_graph import _batch
    from train import history_grouped_graph as router
    from train.history_model import fresh_player
    from train.history_paged_cache import (KVPagePool, PagedEntry, PagedHistoryCache,
                                           _merged_append, merged_encode)
    from train.history_snapshot_batch import merged_log_probs, merged_summarize

    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("depends on native CUDA allocator segment accounting")
    device = torch.device("cuda")
    cfg = recipe(991, 300, 1).policy_config()
    actor = fresh_player(cfg, 711)[0].eval()
    heads = SnapshotHeads(encoder=True, device=device, decoder_graph=True)
    slots = [0, 2, 7]
    for i in range(8):
        assert heads.slot(i, actor) == i
    records, streams = _full_batch(False)
    batches = []
    kv = KVPagePool.for_actor(actor, device=device, decoder_layers=3)
    # 8 * 88 padded rows straddle the dense/grouped rank cutoff at 6 * real rows.
    for n in (120, 112):
        start = 0 if n == 120 else 2
        items = records[start:start + n]
        groups, layout, fields = grid_layout(items, streams[start:start + n],
                                              [88, 18, n - 106], slots, cfg, device)
        parts = [(PagedHistoryCache(actor, kv, device=device, attention_backend="triton"),
                  g.keys, g.streams, g.identity) for g in groups]
        _, ps, pr, decoder, grid = merged_encode(
            parts, heads, layout.length, return_pos=True, return_decoder_kv=True,
            rounds=[r[0] for r in items], return_grid_kv=True, grouped=True, need_memory=False)
        batches.append((layout, fields, dict(pos_seat=ps, pos_round=pr, decoder_kv=decoder,
                                              grid_kv=grid, group_slots=slots)))
    summary = _batch(slots, 128, device)
    replay = router.replay_grouped

    def trial(mode):
        fast = mode != "eager"
        heads._drop_graphs()
        heads.decoder_graph_enabled = heads.append_graph_enabled = heads.summary_graph_enabled = fast
        pool = heads.graph_pool
        pages = KVPagePool.for_actor(actor, device=device, decoder_layers=3, pages=16)
        cache = PagedHistoryCache(actor, pages, device=device, attention_backend="triton")
        params, opts = _create(device)
        actor_clip = ActorGradientClipper(params[:3], params[:2])
        clip = GradientClipGraph(actor_clip, params[3:], .5, fixed_grads=False, graph_pool=pool)
        adam = AdamStepGraph(*opts, fixed_grads=True, graph_pool=pool)
        results = []

        def public():
            # An independent public wave between decoder and router, never
            # overwriting the pages the current decision will read.
            entries = [PagedEntry(streams[4], i) for i in range(4)]
            _merged_append(cache, entries, [53, 3, 3, 3], [0, 0, 0, 7], heads, True)
            results.append(merged_summarize(heads, slots, *summary))
            for entry in reversed(entries):
                pages.release(entry.pages)

        def interleave(*args, **kwargs):
            public()
            return replay(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(router, "replay_grouped", interleave)
            if mode == "private":
                # Same kernels, same stream, independent allocator pool per capture.
                m.setattr(pool, "record", lambda graph: GraphPool().record(graph))
            for step, (layout, fields, kwargs) in enumerate(batches * 2):
                if not fast:
                    public()
                results.extend(merged_log_probs(
                    heads, layout, fields, None, **kwargs, grouped_router=True, compact_kv=True,
                    candidate_router_triton=True, grouped_graph=fast, short_graph=fast,
                    rank_graph=fast, return_logits=True))
                for p in params:
                    p.grad = torch.full_like(p, .1 * (step + 1))
                if fast:
                    a, c, e = clip()
                    adam.step()
                else:
                    a, e = actor_clip(.5)
                    c = torch.nn.utils.clip_grad_norm_(params[3:], .5)
                    for opt in opts:
                        opt.step()
                results.append(torch.stack((a, c, *e)))
        if fast:
            assert set(heads.rank_graphs) == {True, False}
            assert heads.router_graph.graphs and heads.router_graph.short_graphs
            assert clip.replays == adam.replays == 3
            wrappers = (*heads.rank_graphs.values(), heads.decoder_graph, heads.append_graph,
                        heads.summary_graph, heads.router_graph, clip, adam)
            assert all(w.pool is pool for w in wrappers)
        if mode == "shared":
            # All graph inputs and staging destinations must be outside the
            # shared scratch segments, including diagnostic views used after Adam.
            segments = [s for s in torch.cuda.memory_snapshot()
                        if tuple(s["segment_pool_id"]) == tuple(pool.handle)]
            assert segments
            for t in (*results, *clip.inputs, *adam.inputs, a, c, *e, pages.memory,
                      pages.decoder_kv, pages.grid_kv, *pages.kv, heads.decoder_graph.output,
                      heads.router_graph.bias, heads.router_graph.score_terms,
                      heads.summary_graph.output, *(v for g in heads.rank_graphs.values()
                                                     for v in g.outputs)):
                assert not any(s["address"] <= t.data_ptr() < s["address"] + s["total_size"]
                               for s in segments)
        results.extend((pages.memory, pages.decoder_kv, pages.grid_kv, *pages.kv))
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved()
        return [t.contiguous().view(torch.uint8).cpu() for t in results], (params, opts), reserved

    reference, eager, _ = trial("eager")
    reserved = {}
    for mode in ("private", "shared"):
        outputs, trained, reserved[mode] = trial(mode)
        _same(eager, trained)
        for got, ref in zip(outputs, reference, strict=True):
            assert torch.equal(got, ref)
        del trained
    assert reserved["shared"] < reserved["private"], reserved
