"""Full legal actions on both sides of a trick, with hidden cards and long prefixes."""
import random

import gd
import numpy as np
import pytest
import torch

from scripts.velocity.borel2_run import recipe
from test_history_grid import config
from test_history_grid_rollout import _layout, _setup, _streams
from train.history_model import fresh_player
from train.history_paged_cache import KVPagePool, PagedHistoryCache, merged_encode
from train.history_snapshot_batch import SnapshotHeads, merged_greedy, merged_log_probs
from train.public_history import PublicStream

pytestmark = pytest.mark.usefixtures("exact_torch")


def _all_seats(swap: bool) -> tuple[list, list]:
    # Every spade, two heart nines at level nine, and both copies of each joker.
    hand = [*range(0, 52, 4), 1, 2, 3, 13, 14, 15, 29, 29, 52, 52, 53, 53, 48, 51]
    deck = list(range(54)) * 2
    for card in hand:
        deck.remove(card)
    random.Random(6891).shuffle(deck)
    others = [sorted(deck[lo:lo + 27]) for lo in range(0, 81, 27)]
    if swap:
        others[0], others[1] = others[1], others[0]
    engine = gd.Engine(actions=gd.ActionConfig.full())
    results, ordered = [], []
    for seat in range(4):
        spec = gd.DealSpec()
        spec.hands = [*others[:seat], sorted(hand), *others[seat:]]
        spec.level, spec.team_levels, spec.leader = 7, [7, 7], seat
        state = gd.MatchState()
        engine.set_deal(state, spec)
        actions = engine.legal_actions(state)
        assert state.to_move == seat
        assert any(a.as_tuple()[0] == "StraightFlush" and a.wilds for a in actions)
        assert any(a.as_tuple()[0] == "JokerBomb" for a in actions)
        ordered.append([a.as_tuple() for a in actions])
        cand = np.stack([engine.encode_action(a, state, seat) for a in actions])
        results.append((0, 0, seat, np.asarray(state.observation(seat)), cand))
    return results, ordered


def _late_tricks() -> tuple[list, list]:
    """Keep pass and every reply for one decision in each of four later rounds."""
    env = gd.VecEnv(1, seed=27, actions=gd.ActionConfig.full(), log_public_actions=True)
    env.reset()
    history = PublicStream()
    records = []
    for _ in range(1100):
        batch = env.pending()
        for event in env.drain_public_actions():
            history.append(event)
        r = int(batch.round_index[0])
        if r == len(records) + 2 and int(batch.phase[0]) == int(gd.Phase.Play):
            cand = np.array(batch.cand[:batch.offsets[1]])
            played = cand[:, :108].any(axis=1)
            if played.any() and not played.all() and np.sum(history.rounds == r) >= 40:
                records.append((r, history.prefix, int(batch.seat[0]), np.array(batch.obs[0]), cand))
                if len(records) == 4:
                    break
        env.step(np.array(batch.greedy_choice, dtype=np.int32))
    assert len(records) == 4 and records[-1][1] > 256
    return records, _streams(history, [r[1] for r in records])


def test_all_suits_wilds_and_hidden_seats():
    original, order = _all_seats(False)
    swapped, other = _all_seats(True)
    assert order == other
    for a, b in zip(original, swapped, strict=True):
        assert a[:3] == b[:3]
        assert len(a[4]) > 1500
        np.testing.assert_array_equal(a[3], b[3])
        np.testing.assert_array_equal(a[4], b[4])


def test_pass_and_replies_after_several_rounds():
    decisions, streams = _late_tricks()
    for (r, prefix, _, _, candidates), stream in zip(decisions, streams, strict=True):
        assert np.count_nonzero(~candidates[:, :108].any(axis=1)) == 1
        assert prefix == stream.prefix and np.array_equal(np.unique(stream.rounds), np.arange(r + 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_all_suits_merged_scores_and_public_cache():
    pytest.importorskip("triton")
    device = torch.device("cuda")
    cfg = config(heads=2, action_width=256, candidate_router_heads=8, candidate_router_width=384,
                 negative_slope=.01, grid_width=128).policy_config()
    _, heads, _, _, caches = _setup(cfg, [0, 2], device, backend="triton")
    results = []
    for swap in (False, True, None):
        for cache in caches.values():
            cache.clear()
        if swap is None:
            seats, streams = _late_tricks()
        else:
            seats, _ = _all_seats(swap)
            streams = [PublicStream() for _ in seats]
        groups, layout, fields = _layout(seats, streams, [2, 2], [0, 2], cfg, device)
        parts = [(caches[g.identity], g.keys, g.streams, g.identity) for g in groups]
        _, ps, pr, kv, grid = merged_encode(
            parts, heads, layout.length, return_pos=True, return_decoder_kv=True,
            rounds=[row[0] for row in seats], return_grid_kv=True, grouped=True, need_memory=False)
        kwargs = dict(pos_seat=ps, pos_round=pr, decoder_kv=kv, grid_kv=grid, group_slots=[0, 2],
                      grouped_router=True, candidate_router_triton=True, return_logits=True)
        ref = merged_log_probs(heads, layout, fields, None, **kwargs)
        actual = merged_log_probs(
            heads, layout, fields, None, grouped_graph=True, grouped_tiles=True,
            grid_review_shared=True, tiled_feedback=True, **kwargs)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        assert len(actual[1]) == sum(len(row[4]) for row in seats)
        results.append(tuple(x.clone() for x in (*actual, *grid)))
    assert heads.graph_replays == 3
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def _short_response():
    env = gd.VecEnv(1, seed=81, actions=gd.ActionConfig.full(), log_public_actions=True)
    env.reset()
    history = PublicStream()
    for _ in range(100):
        batch = env.pending()
        for event in env.drain_public_actions():
            history.append(event)
        if batch.round_index[0]:
            break
        if history.prefix > 8 and batch.offsets[1] == 2:
            record = (0, history.prefix, int(batch.seat[0]), np.array(batch.obs[0]),
                      np.array(batch.cand[:2]))
            return record, history
        env.step(np.array(batch.greedy_choice, dtype=np.int32))
    pytest.fail("missing a two-candidate response")


def _full_batch(swap):
    opening, _ = _all_seats(swap)
    late, histories = _late_tricks()
    short, brief = _short_response()
    records = opening + late + [short] * 112
    public = [PublicStream() for _ in opening] + histories + [brief] * 112
    assert len(records) == 120 and 8000 < sum(len(r[-1]) for r in records) <= 8192
    return records, public


def test_combined_graph_real_batch_fits_and_includes_all_seats():
    records, public = _full_batch(False)
    assert set(r[2] for r in records) == set(range(4))
    assert all(r[1] == stream.prefix for r, stream in zip(records, public, strict=True))
    assert max(r[1] for r in records) > 400


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize(("residual", "early", "pages", "reserve"), [
    (False, False, False, False), (True, False, False, False), (False, True, False, False),
    (False, False, True, False), (False, False, True, True),
])
def test_combined_graph_full_recipe_sampling_and_cache_isolation(residual, early, pages, reserve):
    """Make every fast path work on real prefixes, large sets and short replies together."""
    pytest.importorskip("triton")
    device = torch.device("cuda")
    if pages:
        from train.history_summary_pages import require_page_stack
        try:
            require_page_stack(device)
        except ValueError as e:
            pytest.skip(str(e))
    if residual:
        from train.history_candidate_gate import require_gate_stack
        try:
            require_gate_stack(device, "test")
        except ValueError as e:
            pytest.skip(str(e))
    cfg = recipe(991, 300, 1).policy_config()
    split_report = residual or pages
    slots, sizes = [0, 2, 7], [88, 18, 14]
    actors = {i: fresh_player(cfg, 711 + i)[0].eval() for i in slots}

    def setup(fast):
        heads = SnapshotHeads(encoder=True, device=device, decoder_graph=fast,
                              append_graph=fast, summary_graph=fast, router_columns=fast,
                              summary_pages=fast and pages, reserve_slots=fast and reserve)
        for slot in range(max(slots) + 1):
            assert heads.slot(slot, actors.get(slot, actors[0])) == slot
        heads.retain(slots)
        pool = KVPagePool.for_actor(actors[0], decoder_layers=cfg.private_decoder_layers,
                                    device=device, pages=2)
        caches = {i: PagedHistoryCache(a, pool, attention_backend="triton", page_span=True,
                                       compact_context=fast, device=device) for i, a in actors.items()}
        return heads, caches

    def score(records, public, heads, caches, fast):
        for cache in caches.values():
            cache.clear()
        streams = [PublicStream(i) for i in range(len(records))]
        for stream, source in zip(streams, public, strict=True):
            stream.extend_tokens(*(x[:-1] for x in source.arrays()))
        groups, layout, fields = _layout(records, public, sizes, slots, cfg, device)
        parts = [(caches[g.identity], g.keys, [streams[i] for i in g.rows], g.identity) for g in groups]
        options = dict(return_pos=True, return_decoder_kv=True, return_grid_kv=True, grouped=True,
                       rounds=[r[0] for r in records], need_memory=False)
        merged_encode(parts, heads, layout.length, **options)
        for stream, source in zip(streams, public, strict=True):
            stream.extend_tokens(*(x[-1:] for x in source.arrays()))
        public_batches = []
        previous = heads.rank_graph_replays

        def load():
            assert not public_batches and heads.rank_graph_replays == previous + int(early and fast)
            public_batches.append(merged_encode(parts, heads, layout.length, **options))
            return public_batches[0]

        _, ps, pr, kv, grid = (None,) * 5 if early and fast else load()
        logp, scores = merged_log_probs(
            heads, layout, fields, None, pos_seat=ps, pos_round=pr, decoder_kv=kv, grid_kv=grid,
            load_public=load if early and fast else None,
            group_slots=slots, compact_kv=True, grouped_router=True, candidate_router_triton=True,
            grouped_graph=fast, short_graph=fast, fused_readout=fast, rank_graph=fast,
            fused_residual=fast and residual, live_norm=fast and residual,
            grid_review_shared=fast, tiled_feedback=fast, split_report=fast and split_report,
            return_logits=True)
        if fast:
            assert heads.router_graph.split_report is split_report
        assert len(public_batches) == 1
        _, ps, pr, kv, grid = public_batches[0]
        rng = torch.Generator(device=device).manual_seed(2181)
        choices, chosen = merged_greedy(logp, scores, layout, fields,
                                        learner_width=groups[0].max_candidates, generator=rng)
        assert len(scores) == sum(len(r[-1]) for r in records)
        assert torch.isfinite(logp).all()
        decoder = [item for layer in kv for item in layer]
        assert len(decoder) == 2 * cfg.private_decoder_layers
        return tuple(x.clone() for x in (ps, pr, *decoder, *grid, logp, scores, choices, chosen,
                                         rng.get_state()))

    normal = setup(False)
    fast = setup(True)
    records, public = _full_batch(False)
    original = score(records, public, *normal, False)
    for swap in (False, True):
        actual = score(*_full_batch(swap), *fast, True)
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
        if pages:
            for new, old in zip(actual, original, strict=True):
                assert torch.equal(new.contiguous().view(torch.uint8), old.contiguous().view(torch.uint8))
    heads, caches = fast
    assert heads.rank_graph_replays == heads.decoder_graph_replays == heads.graph_replays == 2
    assert heads.readout_replays == 2 and heads.readout_rejected == 0
    assert heads.append_graph_replays
    if pages:
        assert heads.summary_page_checks and heads.summary_page_writes
        assert not heads.summary_page_rejected
        if reserve:
            assert heads.capacity >= 24 and set(heads.slots) == set(slots)
    else:
        assert heads.summary_graph_replays
    assert sum(c.compact_context_calls for c in caches.values()) > 0
