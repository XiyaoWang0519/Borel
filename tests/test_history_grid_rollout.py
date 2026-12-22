"""BeliefGrid parity across snapshot slots and public cache round boundaries."""
from copy import deepcopy
import random

import gd
import numpy as np
import pytest
import torch

from eval import q_offline
from eval.history_policy import HistoryPolicy
from tests.helpers import torch_mode
from test_history_grid import config
from test_history_rollout import make_env
from train.history_candidate_router import router_triton_available
from train.history_model import DecisionInputs, StreamBatch, fresh_player
from train.history_paged_cache import KVPagePool, PagedHistoryCache, merged_encode
from train.history_population import HistoryPopulation
from train.history_rollout import HistoryCollector, MatchEventStore, SequenceRolloutBuffer, _PolicyBatch
from train.history_snapshot_batch import (
    LAYOUT_FIELDS, SnapshotHeads, decoder_extra_arrays, head_signature, merged_layout,
    merged_log_probs, validate_actor,
)
from train.public_history import PublicStream

pytestmark = pytest.mark.usefixtures("exact_torch")
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_grid_snapshot_validation_and_invalidation():
    actor, _ = fresh_player(config().policy_config(), 7)
    population = HistoryPopulation(actor, "test", 1, snapshot_device="cpu")
    snapshot = population.models[population.snapshot(0)]
    del snapshot.teaching_head
    validate_actor(actor)
    validate_actor(snapshot)
    table = SnapshotHeads(encoder=True)
    a, b = table.slot(10, actor), table.slot(20, snapshot)
    grid = {name for name in table.tensors if name.startswith("bg.")}
    assert len(grid) == len(list(actor.grid.parameters()))
    assert {"bg.history_kv_w", "bg.rev1_q_w", "bg.rev3_q_w", "bg.write_gate"} <= grid
    assert all(torch.equal(t[a], t[b]) for t in table.tensors.values())
    assert all("teaching" not in name for name in table.tensors)
    for weight in actor.grid.parameters():
        before = head_signature(actor)
        with torch.no_grad():
            weight.add_(1)
            assert before != head_signature(actor)
            weight.sub_(1)
    table.slot(10, actor)
    before = head_signature(actor)
    actor.grid.write_gate.data.add_(1)
    assert head_signature(actor) == before
    assert table.stale(10, actor) == ["bg.write_gate"]

    with pytest.raises(RuntimeError, match="changed during frozen collection"):
        with table.frozen_interval(), torch.no_grad():
            table.slot(10, actor)
            actor.grid.history_kv.bias.add_(1)


@pytest.mark.parametrize("batch_encoder", [False, True])
def test_grid_collector_matches_per_identity_and_refreshes_learner(batch_encoder, monkeypatch):
    cfg = config().policy_config()

    def setup(merged, host_bytes=False):
        actor, _ = fresh_player(cfg, 11)
        population = HistoryPopulation(actor, "test", 1, snapshot_device="cpu")
        first = population.snapshot(0)
        with torch.no_grad():
            actor.grid.history_kv.bias.add_(0.1)
        second = population.snapshot(1)
        collector = HistoryCollector(
            make_env(4, 23), actor, MatchEventStore(), SequenceRolloutBuffer(),
            torch.Generator().manual_seed(31), device="cpu", record_choices=True,
            seat_policy=lambda env, match: [0, first, 0, second], resolve_policy=population.resolve,
            kv_cache=True, paged_cache=True, decoder_kv_cache=True, snapshot_decoder_kv_cache=True,
            prefill_learner_cache=True, page_span=True, batch_snapshot_policies=merged,
            host_bytes=host_bytes,
            batch_snapshot_encoder=merged and batch_encoder, joint_learner=merged and batch_encoder)
        logp = []
        store = collector._store

        def record(rows, stats):
            assert rows.cand.dtype == rows.obs.dtype == (np.uint8 if host_bytes else np.float32)
            logp.append(rows.logp.copy())
            store(rows, stats)

        monkeypatch.setattr(collector, "_store", record)
        for _ in range(2):
            collector.collect(48)
        assert all(cache.pool.grid_width == cfg.grid_width for cache in collector.caches.values())
        assert set(collector.policy_decisions) == {0, first, second}
        return collector, logp

    reference, expected = setup(False)
    collector, actual = setup(True)
    packed, packed_logp = setup(True, host_bytes=True)
    np.testing.assert_array_equal(collector.choice_log, packed.choice_log)
    np.testing.assert_array_equal(actual, packed_logp)
    assert torch.equal(collector.generator.get_state(), packed.generator.get_state())
    baseline, optimized = collector.buffer.compact(), packed.buffer.compact()
    assert baseline.keys() == optimized.keys()
    for key in baseline:
        np.testing.assert_array_equal(baseline[key], optimized[key], err_msg=key)
    for choices, target in zip(collector.choice_log, reference.choice_log, strict=True):
        np.testing.assert_array_equal(choices, target)
    for logp, target in zip(actual, expected, strict=True):
        np.testing.assert_allclose(logp, target, atol=4e-5, rtol=0)
    assert torch.equal(collector.generator.get_state(), reference.generator.get_state())
    if batch_encoder:
        assert collector.learner_pool is None
        heads = collector.snapshot_heads
        collector.actor.grid.history_kv.bias.data.add_(1)
        assert heads.stale(0, collector.actor) == ["bg.history_kv_b"]
        with pytest.raises(RuntimeError, match="stacked inference weights are stale"):
            collector.collect(8)
        opponents = heads.slots.copy()
        collector.invalidate_learner_cache()
        assert not collector.caches[0].entries
        collector.collect(8)
        assert heads.stale(0, collector.actor) == []
        assert all(heads.slots[identity] is slot for identity, slot in opponents.items())


def test_grid_rollout_flags():
    cfg = config(batch_snapshot_policies=True, batch_snapshot_encoder=True,
                 rollout_kv_cache=True, rollout_paged_cache=True, rollout_joint_learner=True,
                 rollout_decoder_kv_cache=True, rollout_snapshot_decoder_kv_cache=True,
                 rollout_grouped_router=True, candidate_router_triton=True)
    assert cfg.grid_layers and cfg.rollout_joint_learner and not cfg.tf32


@pytest.mark.parametrize("broken", ["eps", "width", "reviews", "dtype", "layer"])
def test_grid_snapshot_rejects_nonstandard_grid(broken):
    actor, _ = fresh_player(config().policy_config(), 7)
    grid = actor.grid
    if broken == "eps":
        grid.layers[0].column.qkv[0].eps *= 2
    elif broken == "width":
        grid.to_rank = torch.nn.Linear(2, actor.config.private_rank_width)
    elif broken == "reviews":
        grid.review_rounds = frozenset({3})
    elif broken == "dtype":
        grid.rank.double()
    else:
        grid.layers[0].ff[2] = torch.nn.GELU(approximate="tanh")
    with pytest.raises(ValueError, match="grid|FP32"):
        validate_actor(actor)


@pytest.fixture(scope="module")
def match():
    """Actual engine prefixes and legal decisions from multiple rounds of one match."""
    env = make_env(1, seed=27)
    env.reset()
    stream = PublicStream()
    records = []
    seen = set()
    for _ in range(500):
        batch = env.pending()
        for event in env.drain_public_actions():
            stream.append(event)
        round_ = int(batch.round_index[0])
        if int(batch.phase[0]) == int(gd.Phase.Play) and round_ not in seen:
            cand = np.array(batch.cand[:batch.offsets[1]])
            passed = np.flatnonzero(~cand[:, :108].any(axis=1))
            if len(passed) and len(cand) >= 3:
                # Keep a small ragged subset of legal candidates, including pass.
                play = np.flatnonzero(cand[:, :108].any(axis=1))
                cand = cand[np.r_[passed[0], play[:2 + round_]]]
                records.append((round_, stream.prefix, int(batch.seat[0]),
                                np.array(batch.obs[0]), cand))
                seen.add(round_)
                if len(seen) == 3:
                    break
        env.step(np.array(batch.greedy_choice, dtype=np.int32))
    assert [r[0] for r in records] == [0, 1, 2]
    return stream, records


def _streams(history, prefixes):
    streams = [PublicStream(i) for i in range(len(prefixes))]
    _advance(streams, history, prefixes)
    return streams


def _advance(streams, history, prefixes):
    for stream, prefix in zip(streams, prefixes):
        stream.extend_tokens(*(a[stream.prefix:prefix] for a in history.arrays()))


def _layout(records, streams, sizes, slots, cfg, device, *, owners=None):
    rounds, prefixes, seats, obs, cand = zip(*records)
    counts = np.array([len(x) for x in cand])
    offsets = np.r_[0, counts.cumsum()]
    groups = []
    env = np.arange(len(records)) if owners is None else np.asarray(owners)
    end = 0
    for slot, count in zip(slots, sizes, strict=True):
        rows = np.arange(end, end + count)
        keys = [(i, i) for i in dict.fromkeys(env[rows])]
        groups.append(_PolicyBatch(slot, rows, keys, [streams[i] for i, _ in keys],
                                   len(keys) == count, int(counts[rows].max())))
        end += count
    effective = np.array([p - np.searchsorted(streams[i].rounds, r)
                          + min(r, cfg.max_rounds) * cfg.round_summary_tokens
                          for i, (r, p) in zip(env, zip(rounds, prefixes))])
    layout = merged_layout(
        groups, slots, np.array(prefixes), np.stack(obs), np.array(seats), np.concatenate(cand),
        offsets, counts, env, env, padded_candidates=False, context_prefix=effective)
    fields = dict(zip(LAYOUT_FIELDS, layout.arrays))
    fields.update(zip(("round_index", "stream_pad", "eff_prefix"),
                      decoder_extra_arrays(layout, slots, np.array(rounds), effective)))
    fields = {k: torch.as_tensor(v, device=device) for k, v in fields.items()}
    return groups, layout, fields


def _setup(cfg, slots, device, *, backend=None):
    actors = {slot: fresh_player(cfg, 100 + slot)[0].to(device).eval() for slot in slots}
    first = actors[slots[0]]
    pool = KVPagePool.for_actor(first, decoder_layers=cfg.private_decoder_layers, pages=2)
    heads = SnapshotHeads(encoder=True, device=device)
    stacked = {i: deepcopy(actor).cpu() for i, actor in actors.items()}
    # Interleave live policies with inactive slots, using no extra weight copies.
    for slot in range(max(slots) + 1):
        actor = stacked.get(slot, stacked[slots[0]])
        assert heads.slot(slot, actor) == slot
    heads.retain(slots)
    plain = {s: PagedHistoryCache(a, KVPagePool.for_actor(
        a, decoder_layers=cfg.private_decoder_layers), attention_backend=backend)
        for s, a in actors.items()}
    merged = {s: PagedHistoryCache(a, pool, device=device, attention_backend=backend)
              for s, a in stacked.items()}
    return actors, heads, pool, plain, merged


def _assert_grid_kv(current, memory, actor, prefixes, *, atol):
    expected = actor.grid.history_kv(memory).chunk(2, -1)
    visible = torch.arange(memory.shape[1], device=memory.device) <= prefixes[:, None]
    for actual, target in zip(current, expected):
        torch.testing.assert_close(actual[visible], target[visible], atol=atol, rtol=0)
        assert torch.count_nonzero(actual[~visible]) == 0


def _compare_rollout(match, reviews, sizes, slots, *, device="cpu", grouped=False, tf32=False,
                     shared=False):
    history, records = match
    cfg = config(grid_reviews=reviews, **({"heads": 2} if grouped else {})).policy_config()
    actors, heads, pool, plain, merged = _setup(
        cfg, slots, device, backend="triton" if grouped else None)
    decisions = [records[i % len(records)] for i in range(sum(sizes))]
    owners = list(range(len(decisions)))
    if shared:
        decisions[1] = decisions[0]
        owners[1] = owners[0]
    streams = _streams(history, [r[1] for r in decisions])
    groups, layout, fields = _layout(decisions, streams, sizes, slots, cfg, device, owners=owners)
    rounds = [decisions[i][0] for g in groups for i, _ in g.keys]
    parts = [(merged[g.identity], g.keys, g.streams, g.identity) for g in groups]
    options = dict(return_pos=True, return_decoder_kv=True, rounds=rounds,
                   grouped=grouped, return_grid_kv=True)
    memory, ps, pr, decoder_kv, grid_kv = merged_encode(parts, heads, layout.length, **options)
    assert pool.grid_kv is not None
    atol = 4e-3 if tf32 else 4e-5
    refs, logits = [], []
    for g, (start, end), (begin, stop), (c0, c1) in zip(
            groups, layout.group_streams, layout.group_rows, layout.group_cands, strict=True):
        actor = actors[g.identity]
        cache = plain[g.identity]
        meta, original = cache.encode(g.keys, g.streams, decision_rounds=rounds[start:end])
        length = layout.length
        local = min(original.shape[1], length)
        torch.testing.assert_close(memory[start:end, :local], original[:, :local], atol=atol, rtol=0)
        assert torch.equal(ps[start:end, :local], meta.pos_seat[:, :local])
        assert torch.equal(pr[start:end, :local], meta.pos_round[:, :local])
        prefixes = meta.context_prefix
        _assert_grid_kv(meta.grid_kv, original, actor, prefixes, atol=atol)
        _assert_grid_kv(tuple(k[start:end] for k in grid_kv), memory[start:end], actor,
                        prefixes, atol=atol)
        for k, own in zip(grid_kv, meta.grid_kv):
            torch.testing.assert_close(k[start:end, :local], own[:, :local], atol=atol, rtol=0)
        rows = fields["cand_row"][c0:c1] - begin
        inp = DecisionInputs(
            streams=StreamBatch.from_streams(g.streams, device),
            match_index=fields["stream"][begin:stop] - start, prefix=fields["prefix"][begin:stop],
            obs=fields["obs"][begin:stop], seat=fields["seat"][begin:stop],
            cand=fields["cand"][c0:c1], round_index=fields["round_index"][begin:stop],
            offsets=torch.searchsorted(rows, torch.arange(stop - begin + 1, device=device)),
            one_decision_per_stream=g.one_decision_per_stream)
        refs.append(actor.candidate_log_probs(inp))
        rank_out = actor.rank_out()
        state = actor.decision_states(None, inp, rank_out=rank_out)
        logits.append(actor.candidate_logits(state, inp.cand, inp.offsets, obs=inp.obs,
                                             rank_tokens=actor.rank_tokens(rank_out)))
    settings = dict(pos_seat=ps, pos_round=pr, group_slots=slots, return_logits=True,
                    grouped_router=grouped, candidate_router_triton=grouped)
    projected = merged_log_probs(heads, layout, fields, memory, **settings)
    cached = merged_encode(parts, heads, layout.length, **options, need_memory=False)
    assert cached[0] is None
    assert torch.equal(cached[1], ps) and torch.equal(cached[2], pr)
    for i in range(len(decoder_kv)):
        for actual, expected in zip(cached[3][i], decoder_kv[i]):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual, expected in zip(cached[4], grid_kv):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    cached_output = merged_log_probs(heads, layout, fields, None, **settings,
                                     decoder_kv=cached[3], grid_kv=cached[4])
    for output in (projected, cached_output):
        for value, reference in zip(output, (torch.cat(refs), torch.cat(logits))):
            torch.testing.assert_close(value, reference, atol=atol, rtol=0)


@pytest.mark.parametrize("reviews", ["", "1,3"])
@pytest.mark.parametrize("sizes,slots,shared", [([3], [0], True), ([3, 1, 2], [0, 2, 5], False)])
@torch.no_grad()
def test_grid_merged_cpu(match, reviews, sizes, slots, shared):
    _compare_rollout(match, reviews, sizes, slots, shared=shared)


@torch.no_grad()
def test_grid_paged_rollovers_and_reset(match, monkeypatch):
    history, records = match
    cfg = config(max_rounds=2).policy_config()
    actors, heads, pool, plain, merged = _setup(cfg, [0], "cpu")
    actor = actors[0]
    without_grid = KVPagePool.for_actor(actor, decoder_layers=cfg.private_decoder_layers, grid_width=0)
    assert pool.grid_width == cfg.grid_width and without_grid.grid_kv is None
    assert pool.page_bytes - without_grid.page_bytes == pool.page_tokens * cfg.grid_width * 2 * 4
    streams = [PublicStream()]
    keys = [(0, 0)]
    parts = [(merged[0], keys, streams, 0)]
    size = 32
    for r, prefix, *_ in records:
        _advance(streams, history, [prefix])
        meta, own = plain[0].encode(keys, streams, decision_rounds=[r])
        memory, ps, pr, kv, grid = merged_encode(
            parts, heads, size, rounds=[r], return_pos=True, return_decoder_kv=True,
            return_grid_kv=True)
        _assert_grid_kv(grid, memory, actor, meta.context_prefix, atol=2e-6)
        for a, b in zip(grid, meta.grid_kv):
            torch.testing.assert_close(a, b[:, :size], atol=2e-6, rtol=0)

    # A warm step needs positions and cached projections, with one row map.
    index_select = torch.Tensor.index_select
    context_rows = merged[0]._context_rows
    row_maps = 0

    def guard(tensor, dim, index):
        assert tensor is not pool.memory
        return index_select(tensor, dim, index)

    def count(entries, size):
        nonlocal row_maps
        row_maps += 1
        return context_rows(entries, size)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "index_select", guard)
        patch.setattr(merged[0], "_context_rows", count)
        result = merged_encode(parts, heads, size, rounds=[r], return_pos=True,
                               return_decoder_kv=True, return_grid_kv=True, need_memory=False)
        assert result[0] is None and row_maps == 1
    merged[0].clear()
    pool.reset()
    assert pool.grid_kv is None
    _, _, _, _, rebuilt = merged_encode(
        parts, heads, size, rounds=[r], return_pos=True, return_decoder_kv=True,
        return_grid_kv=True, need_memory=False)
    for a, b in zip(rebuilt, grid):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=0)


@torch.no_grad()
def test_grid_merge_and_cache_respect_hidden_hands():
    cfg = config().policy_config()
    actors, heads, _, plain, merged = _setup(cfg, [0], "cpu")
    actor = actors[0]
    engine, policy = gd.Engine(), HistoryPolicy(actor)
    deal = q_offline.make_deal(random.Random(0), 0.0)
    outputs = []
    for trial in range(2):
        state = gd.MatchState()
        engine.set_deal(state, deal)
        inp = policy.decision_inputs(engine, state, engine.legal_actions(state)[:12])
        record = (0, 0, int(inp.seat[0]), inp.obs[0].numpy(), inp.cand.numpy())
        groups, layout, fields = _layout([record], [policy.stream], [1], [0], cfg, "cpu")
        g = groups[0]
        merged[0].clear()
        plain[0].clear()
        meta, _ = plain[0].encode(g.keys, g.streams, decision_rounds=[0])
        _, ps, pr, kv, grid = merged_encode(
            [(merged[0], g.keys, g.streams, 0)], heads, layout.length, rounds=[0],
            return_pos=True, return_decoder_kv=True, return_grid_kv=True, need_memory=False)
        logp, logits = merged_log_probs(heads, layout, fields, None, pos_seat=ps, pos_round=pr,
                                        decoder_kv=kv, grid_kv=grid, return_logits=True)
        outputs.append((logp, logits, *grid, *meta.grid_kv))
        if trial == 0:
            hands = deal.hands
            a, b = ((deal.leader + j) % 4 for j in (1, 2))
            assert hands[a] != hands[b]
            hands[a], hands[b] = hands[b], hands[a]
            deal.hands = hands
    assert all(torch.equal(a, b) for a, b in zip(*outputs))


@CUDA
@pytest.mark.parametrize("tf32", [False, True])
@torch.no_grad()
def test_grid_merged_cuda(match, tf32):
    device = torch.device("cuda")
    if not router_triton_available(device, torch.float32, 8, 8):
        pytest.skip("needs router Triton")
    if tf32 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("TF32 needs Ampere")
    with torch_mode(tf32=tf32):
        _compare_rollout(match, "1,3", [3, 1, 2], [0, 4, 15], device=device,
                         grouped=True, tf32=tf32)
