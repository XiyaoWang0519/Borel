"""Check the private state sent to every candidate and board update."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.velocity.borel2_run import recipe
from tests.support.grid import config
from train import history_decoder_graph as graph
from train import history_snapshot_batch as sb
from train.history_activation import activate
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_model import fresh_player
from train.history_paged_cache import PagedDecoderKV

pytestmark = pytest.mark.usefixtures("exact_torch")


def test_decoder_graph_requires_the_paged_borel2_recipe():
    cfg = recipe(13, 10, 1)
    assert "rollout_decoder_graph" not in config_dict(cfg)
    flag = parse_resume_overrides(["rollout_decoder_graph=true"])
    chosen = HistoryPPOConfig(**dict(vars(cfg), **flag))
    assert chosen.rollout_decoder_graph and chosen.policy_config() == cfg.policy_config()
    for values in (dict(tf32=True), dict(trunk_hidden=1536), dict(rollout_grouped_router=False),
                   dict(rollout_snapshot_decoder_kv_cache=False)):
        with pytest.raises(ValueError, match="rollout_decoder_graph"):
            HistoryPPOConfig(**dict(vars(chosen), **values))


def test_decoder_plans_cover_real_rows_and_dummy_rows_once():
    slots = list(range(31, -1, -1))
    sizes = [73] + [1] * 31
    ends = np.cumsum([0, *sizes]).tolist()
    plan = graph._tiles(slots, list(zip(ends, ends[1:])))
    owners = np.repeat(slots + slots[:1], sizes + [128 - sum(sizes)])
    pos = 0
    for repeat, block in graph._SHAPES:
        end = pos + graph._capacity(repeat, block)
        actual = []
        for slot, lo, hi in plan[pos:end]:
            if hi:
                assert lo == len(actual)
                actual.extend([slot] * min(block, hi - lo))
        np.testing.assert_array_equal(actual, np.repeat(owners, repeat))
        pos = end
    assert pos == len(plan)


def test_decoder_packed_weights_refresh_and_stale_detection():
    actor, _ = fresh_player(config().policy_config(), 442)
    heads = sb.SnapshotHeads(decoder_graph=True)
    slot = heads.slot(12, actor)
    layer = actor.private_decoder.layers[0]
    for part, value in zip(("w", "b"), layer.combined_query_projection(), strict=True):
        stored = heads.tensors[f"d0_queries_{part}"][slot]
        expected = value.t() if part == "w" else value[None]
        assert torch.equal(stored, expected)
    layer.rel_seat_proj.weight.data.add_(.25)
    assert set(heads.stale(12, actor)) == {"d0_queries_w", "d0_rs_w"}
    with torch.no_grad():
        layer.q_proj.bias.mul_(2)
    assert heads.slot(12, actor) == slot
    assert not heads.stale(12, actor)


def _reference(heads, layout, fields, private, ps, pr, slots, kv):
    span, m = layout.slots, layout.rows_per_slot
    t = heads.by_span[span]
    slope = heads.config.negative_slope
    query = sb._linear(private, heads, "pq", span)
    query = query + t["seat"].reshape(span * 4, -1)[fields["seat_pad"]].view(span, m, -1)
    base = sb._merged_decode_states(heads, layout, fields, None, query, ps, pr, slots, False,
                                    decoder_kv=kv)
    f = sb._linear(activate(sb._linear(base, heads, "f0", span), slope), heads, "f1", span)
    state = sb._norm(base + f, heads, "n2", span, heads.eps)
    combined = sb._norm(torch.cat((private, state), dim=-1), heads, "tn", span, heads.eps)
    hidden = activate(sb._linear(combined, heads, "t0", span), slope)
    return sb._norm(private + sb._linear(hidden, heads, "t1", span), heads, "sn", span, heads.eps)


def _call(heads, pool, sizes, slots, length, *, fallback=False):
    span, m, n = max(slots) + 1, max(sizes), sum(sizes)
    ends = np.cumsum([0, *sizes]).tolist()
    layout = SimpleNamespace(slots=span, rows_per_slot=m, identity_streams=True,
                             rows=range(n), streams=n, group_rows=list(zip(ends, ends[1:])))
    pad = torch.tensor([s * m + j for s, count in zip(slots, sizes, strict=True)
                        for j in range(count)], device="cuda")
    seat = torch.randint(4, (n,), device="cuda")
    seat_pad = pad.new_zeros(span * m)
    seat_pad[pad] = (pad // m) * 4 + seat
    prefix = torch.randint(length, (n,), device="cuda")
    prefix[0], prefix[-1] = 0, length - 1
    fields = dict(seat=seat, seat_pad=seat_pad, row_pad=pad, eff_prefix=prefix,
                  round_index=torch.randint(23, (n,), device="cuda"))
    private = torch.randn(span, m, 1024, device="cuda")
    ps = torch.randint(5, (n, length), device="cuda", dtype=torch.uint8)
    pr = torch.randint(24, (n, length), device="cuda", dtype=torch.uint8)
    pages = torch.randint(1, len(pool.decoder_kv), (n, length), device="cuda")
    pages[torch.arange(length, device="cuda")[None] > prefix[:, None]] = 0
    kv = PagedDecoderKV(pool, pages.flatten(), n, length)
    actual = graph.replay_decoder(heads, layout, slots, fields, private, ps, pr, kv)
    if fallback:
        assert actual is None
        return
    expected = _reference(heads, layout, fields, private, ps, pr, slots, kv)
    live = lambda x: x.flatten(0, 1).index_select(0, pad)
    torch.testing.assert_close(live(actual), live(expected), atol=0, rtol=0)
    return actual


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.no_grad()
def test_decoder_state_parity_across_contexts_and_reallocations():
    pytest.importorskip("triton")
    cfg = recipe(71, 2, 1).policy_config()
    actor, _ = fresh_player(cfg, 3199)
    heads = sb.SnapshotHeads(decoder_graph=True, device="cuda")
    heads.config, heads.eps = cfg, actor.attention_norm.eps
    keep = ("d", "f0", "f1", "n1", "n2", "pq", "seat", "sn", "tn", "t0", "t1")
    sample = {k: v for k, v in heads._values(actor).items() if k.startswith(keep)}
    heads._allocate(sample, 12)
    for key, value in sample.items():
        if "_queries_" not in key:
            heads.tensors[key].normal_(std=.003).add_(value.cuda())
    graph.pack_queries(heads.tensors, cfg.private_decoder_layers)
    heads._index_spans(12)
    pool = SimpleNamespace(heads=8, depth=16, decoder_layers=3,
                           decoder_kv=torch.randn(1600, 3, 2, 8, 16, device="cuda"))
    pool.decoder_kv[0].zero_()
    before = pool.decoder_kv.clone()
    _call(heads, pool, [128], [0], 72, fallback=True)
    _call(heads, pool, [80, 15], [0, 3], 97, fallback=True)
    _call(heads, pool, [70, 40], [1, 3], 161, fallback=True)
    assert heads.decoder_graph is None
    first = _call(heads, pool, [90, 1, 37], [8, 0, 3], 160)
    saved = first.clone()
    for length in (1, 7, 39, 63, 64, 97, 121, 159):
        _call(heads, pool, [51, 45], [1, 0], length)
    assert torch.equal(first, saved)
    assert torch.equal(before, pool.decoder_kv)
    assert heads.metrics()["decoder_graph_replays"] == 9
    assert heads.decoder_graph_captures == 1
    heads.tensors["d1_q_w"][1].mul_(1.4)
    packed = dict(heads.tensors)
    graph.pack_queries(packed, 3)
    heads.tensors["d1_queries_w"].copy_(packed["d1_queries_w"])
    _call(heads, pool, [73, 41, 8], [1, 2, 9], 111)
    assert heads.decoder_graph_captures == 1
    scratch = heads.decoder_graph
    for x in (scratch.meta, scratch.private, scratch.pages, scratch.positions, scratch.output):
        assert not torch.count_nonzero(x)
    with torch.cuda.stream(torch.cuda.Stream()):
        _call(heads, pool, [73, 41, 8], [1, 2, 9], 117, fallback=True)
    pool.decoder_kv = torch.randn_like(pool.decoder_kv)
    pool.decoder_kv[0].zero_()
    _call(heads, pool, [85, 14], [4, 1], 86)
    assert heads.decoder_graph_captures == 2
    heads._drop_graphs()
    assert heads.decoder_graph is None
