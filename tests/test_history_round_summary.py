"""Route A (``round_summary_tokens > 0``): the whole current round as raw events, finished
rounds as per-seat summaries. Acceptance for ``train/history_round_summary.py``:

1. default off changes nothing (config record, parameters);
2. strict causality, including a new round's first decision and a match spanning
   several rounds in one learner minibatch;
3. 4-seat circular equivariance of the summarizer;
4. the reference forward, ``BatchedHistoryCache``, ``PagedHistoryCache`` (page span,
   decoder K/V pages), the merged snapshot encoder and the collector agree over 4+ rounds;
5. old-round pages are recycled (the pool stays bounded);
6. gradients from a late round reach the early rounds' events and every summarizer weight;
7. two training updates (router4, auxiliary heads, TF32), checkpoint and resume;
8. rejected combinations and the DanLM round-0 slab cache.

Tolerances. A cache and the uncached reference run different kernels on the same inputs
(observed 6e-7 .. 1.2e-6); batched and paged storage run the same kernels (bitwise on the CPU,
``float_atol = 2e-6`` on CUDA, as in ``tests/test_history_paged_cache.py``).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
import torch

from tests.support.history import make_env, valid_token
from tests.support.rounds import (
    PER_ROUND,
    SMALL,
    build_stream,
    cut,
    decision_inputs,
    make_caches,
    policy_config,
    round_events,
    round_start,
)
from tests.support.snapshots import assert_same_collection
from train import history_rollout as rollout
from train.history_config import RESUME_OVERRIDES, build_parser, config_from_args, parse_resume_overrides
from train.history_inference import BatchedHistoryCache, ForkedHistoryCache
from train.history_model import HistoryPolicyConfig, PublicStream, config_record, fresh_player
from train.history_paged_cache import KVPagePool, PagedHistoryCache, merged_encode
from train.history_ppo import HistoryPPOConfig
from train.history_round_summary import MAX_SUMMARY_ROUND, RoundSummarizer, plan_rounds, round_bounds
from train.history_snapshot_batch import SnapshotHeads

pytestmark = pytest.mark.usefixtures("exact_torch")


TOLERANCE = dict(rtol=3e-5, atol=3e-6)  # cache vs uncached reference, FP32
ROUTER = dict(candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
              candidate_router_slots=4)


def route_a_actor(seed=1, device="cpu", **extra):
    return fresh_player(policy_config(**extra), seed)[0].to(device).eval()


@torch.no_grad()
def states(actor, streams, picks, device="cpu", seed=0) -> torch.Tensor:
    return actor.decision_states(None, decision_inputs(streams, picks, device, seed))


def worst(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max())


# ---- 1. default off ----------------------------------------------------------------------

def test_default_off_leaves_config_and_parameters_alone():
    off, on = policy_config(0), policy_config(4)
    assert "round_summary_tokens" not in config_record(off)
    assert "round_summary_layers" not in config_record(off)
    assert config_record(on)["round_summary_tokens"] == 4 and config_record(on)["round_summary_layers"] == 2
    assert HistoryPolicyConfig().round_summary_tokens == 0
    assert HistoryPPOConfig().round_summary_tokens == 0
    actor_off, actor_on = fresh_player(off, 7)[0], fresh_player(on, 7)[0]
    assert actor_off.round_summarizer is None
    assert not any("round_summar" in name for name in actor_off.state_dict())
    keys_off, keys_on = set(actor_off.state_dict()), set(actor_on.state_dict())
    assert keys_off < keys_on and all(k.startswith("round_summarizer.") for k in keys_on - keys_off)
    # The decoder gains exactly one step bucket (the summary bucket) per head.
    for name, tensor in actor_on.state_dict().items():
        if name in keys_off and "rel_step_proj" in name:
            assert tensor.shape[0] == actor_off.state_dict()[name].shape[0] + 2, name
    # With the flag off the decision round is still read off the stream (pre-existing behavior):
    # mid-round decisions agree with an explicit round index.
    events = round_events(3)
    stream = build_stream(events)
    picks = [(0, 1, cut(events, 1, 4)), (0, 2, cut(events, 2, 3))]
    plain = decision_inputs([stream], picks)
    other = decision_inputs([stream], picks)
    other.round_index = None
    with torch.no_grad():
        actor_off.eval()
        assert torch.equal(actor_off.decision_states(None, plain),
                           actor_off.decision_states(None, other))


@pytest.mark.parametrize("kwargs", [
    dict(round_summary_tokens=6), dict(round_summary_tokens=-4),
    dict(round_summary_tokens=4, private_decoder_layers=0),
    dict(round_summary_tokens=4, round_summary_layers=0)])
def test_policy_config_validation(kwargs):
    with pytest.raises(ValueError):
        HistoryPolicyConfig(**{**SMALL, **kwargs})


def test_ppo_config_validation_and_cli():
    base = dict(width=32, layers=1, heads=4, private_decoder_layers=1)
    with pytest.raises(ValueError, match="multiple of 4"):
        HistoryPPOConfig(**base, round_summary_tokens=6)
    with pytest.raises(ValueError, match="private_decoder_layers"):
        HistoryPPOConfig(width=32, layers=1, heads=4, round_summary_tokens=4)
    cfg = HistoryPPOConfig(**base, round_summary_tokens=4, rollout_kv_cache=True,
                           rollout_prefill_learner_cache=True)
    assert cfg.rollout_prefill_learner_cache
    args = build_parser().parse_args(["--output", "run"])
    assert (args.round_summary_tokens, args.round_summary_layers) == (0, 2)
    args = build_parser().parse_args(["--output", "run", "--round-summary-tokens", "4",
                                      "--round-summary-layers", "3", "--private-decoder-layers", "1"])
    config = config_from_args(args)
    assert (config.round_summary_tokens, config.round_summary_layers) == (4, 3)
    policy = config.policy_config()
    assert (policy.round_summary_tokens, policy.round_summary_layers) == (4, 3)
    # An architecture choice: no resume may change it.
    assert "round_summary_tokens" not in RESUME_OVERRIDES
    assert "round_summary_layers" not in RESUME_OVERRIDES
    with pytest.raises(ValueError, match="resume-set"):
        parse_resume_overrides(["round_summary_tokens=8"])


# ---- 2. causality ------------------------------------------------------------------------

LOCALS = [(0, 0), (0, 5), (1, 0), (1, 6), (2, 0), (2, 3), (3, 0), (3, 10), (4, 2), (5, 0), (5, 4)]


def tamper(events, index):
    seat = int(np.argmax(events[index][0][:4]))
    changed = list(events)
    changed[index] = (valid_token((seat + 1) % 4, 90 - index % 70, 5 + index % 20),
                      events[index][1], events[index][2])
    return changed


def test_a_decision_reads_only_its_own_past():
    actor = route_a_actor(3)
    events, alien = round_events(6), round_events(6, salt=5)
    full = build_stream(events)
    picks = [(0, r, cut(events, r, p)) for r, p in LOCALS]
    base = states(actor, [full], picks)
    for i, (_, r, prefix) in enumerate(picks):
        local = prefix - round_start(events, r)
        truncated = states(actor, [build_stream(events, upto=prefix)], [picks[i]])
        assert worst(truncated[0], base[i]) < 1e-6, ("future must not exist", r, local)
        scrambled = states(actor, [build_stream(events[:prefix] + alien[prefix:])], [picks[i]])
        assert worst(scrambled[0], base[i]) < 1e-6, ("future must not be read", r, local)
        if r >= 1:       # a finished round enters through its summary
            changed = states(actor, [build_stream(tamper(events, round_start(events, r - 1)))],
                             [picks[i]])
            assert worst(changed[0], base[i]) > 1e-5, ("last finished round unread", r, local)
        if local > 0:    # the current round enters as raw events
            changed = states(actor, [build_stream(tamper(events, prefix - 1))], [picks[i]])
            assert worst(changed[0], base[i]) > 1e-5, ("current event unread", r, local)
        # max_rounds = 4 rounds are kept: round r - 4 is read, r - 5 and older are not.
        if r >= 4:
            kept = states(actor, [build_stream(tamper(events, round_start(events, r - 4)))],
                          [picks[i]])
            assert worst(kept[0], base[i]) > 1e-5, ("oldest kept round unread", r, local)
        if r >= 5:
            dropped = states(actor, [build_stream(tamper(events, round_start(events, r - 5)))],
                             [picks[i]])
            assert worst(dropped[0], base[i]) < 1e-6, ("older rounds must be forgotten", r, local)


def test_new_round_first_decision_summarizes_the_finished_round():
    """``p_local == 0`` of round ``r >= 1``: no event of round ``r`` exists, so the last token
    names round ``r - 1``; only ``round_index`` can say the round changed."""
    actor = route_a_actor(4)
    events = round_events(6)
    full = build_stream(events)
    for r in range(1, 6):
        prefix = cut(events, r, 0)
        base = states(actor, [full], [(0, r, prefix)])
        only_past = build_stream(events, upto=prefix)
        assert only_past.rounds[prefix - 1] == r - 1
        assert worst(states(actor, [only_past], [(0, r, prefix)]), base) < 1e-6
        # The same prefix read as the end of round r - 1 is a different decision.
        assert worst(states(actor, [only_past], [(0, r - 1, prefix)]), base) > 1e-5
        # No raw event of round r - 1 is in the context: tampering with a summarized
        # round changes it (through Z) and the decoder sees exactly n * K positions.
        context = actor.round_summarizer.tokens * min(r, actor.config.max_rounds)
        inputs = decision_inputs([only_past], [(0, r, prefix)])
        plan = plan_rounds([(only_past.rounds, only_past.prefix)], inputs.match_index.numpy(),
                           inputs.prefix.numpy(), inputs.round_index.numpy(),
                           summary_tokens=4, max_summary_rounds=actor.config.max_rounds)
        assert plan.effective_prefix.tolist() == [context]


def test_round_index_is_required_and_checked():
    actor = route_a_actor(5)
    events = round_events(3)
    stream = build_stream(events)
    inputs = decision_inputs([stream], [(0, 1, cut(events, 1, 2))])
    inputs.round_index = None
    with pytest.raises(ValueError, match="round_index"):
        actor.decision_states(None, inputs)
    with pytest.raises(ValueError, match="later round"):
        actor.decision_states(None, decision_inputs([stream], [(0, 0, cut(events, 1, 2))]))
    with pytest.raises(ValueError, match="earlier rounds"):
        actor.decision_states(None, decision_inputs([stream], [(0, 2, cut(events, 1, 2))]))
    with pytest.raises(ValueError, match=str(MAX_SUMMARY_ROUND)):
        actor.decision_states(None, decision_inputs([stream], [(0, MAX_SUMMARY_ROUND + 1,
                                                                 stream.prefix)]))


def test_matches_and_rounds_in_one_minibatch_are_isolated():
    actor = route_a_actor(6)
    events_a, events_b = round_events(6), round_events(5, salt=2)
    picks = [(0, 0, cut(events_a, 0, 3)), (0, 1, cut(events_a, 1, 2)), (0, 2, cut(events_a, 2, 0)),
             (0, 5, cut(events_a, 5, 4)), (1, 0, 0), (1, 3, cut(events_b, 3, 5)),
             (1, 4, cut(events_b, 4, 0))]
    streams = [build_stream(events_a, 0), build_stream(events_b, 1)]
    together = states(actor, streams, picks)
    for i, pick in enumerate(picks):
        alone = states(actor, streams, [pick])
        assert worst(alone[0], together[i]) < 1e-6, pick
    # Rewrite round 2 of match A: only decisions that read it may move.
    changed = [build_stream(tamper(events_a, round_start(events_a, 2) + 3), 0), streams[1]]
    after = states(actor, changed, picks)
    moved = [i for i in range(len(picks)) if worst(after[i], together[i]) > 1e-5]
    # (0, 2, p=0) has seen rounds 0 and 1 only; round 5 reads Z_2 (rounds 1..4 are kept).
    assert moved == [3]


# ---- 3. equivariance ---------------------------------------------------------------------

@pytest.mark.parametrize("tokens", [4, 8])
def test_summarizer_is_circularly_equivariant_over_seats(tokens):
    torch.manual_seed(11)
    width, B, T = 32, 5, 23
    summarizer = RoundSummarizer(width, 2, tokens, 2, 4).eval()
    with torch.no_grad():   # biases start at zero (trivially equivariant): make them matter
        for name, p in summarizer.named_parameters():
            if "bias" in name and p.ndim > 1:
                p.normal_(0.0, 1.0)
    encoded = torch.randn(B, T + 1, width)
    lengths = torch.tensor([T, 17, 5, 1, 0])
    seats = torch.randint(0, 4, (B, T + 1)) + 1
    valid = torch.arange(T + 1)[None] >= 1
    valid = valid & (torch.arange(T + 1)[None] <= lengths[:, None])
    pos_seat = torch.where(valid, seats, torch.zeros_like(seats))
    rounds = torch.tensor([0, 1, 2, 3, 2])
    slots = tokens // 4
    with torch.no_grad():
        base = summarizer(encoded, lengths, pos_seat, rounds).view(B, 4, slots, width)
        # The seat blocks differ from one another: the test would pass for a constant too.
        assert float((base[:, 0] - base[:, 1]).abs().max()) > 1e-2
        for shift in range(1, 4):
            moved = torch.where(pos_seat > 0, (pos_seat - 1 + shift) % 4 + 1, pos_seat)
            out = summarizer(encoded, lengths, moved, rounds).view(B, 4, slots, width)
            # Event seats rotated by `shift` rotate the summary blocks by `shift`.
            assert float((out.roll(-shift, dims=1) - base).abs().max()) < 1e-6, shift
            assert float((out - base).abs().max()) > 1e-3, "unrotated output must differ"


def test_summarizer_ignores_padding_and_other_rows():
    torch.manual_seed(2)
    summarizer = RoundSummarizer(32, 2, 4, 2, 4).eval()
    encoded = torch.randn(3, 12, 32)
    lengths = torch.tensor([11, 4, 0])
    pos_seat = (torch.arange(12)[None] % 4 + 1).expand(3, 12).clone()
    pos_seat[:, 0] = 0
    pos_seat[torch.arange(12)[None] > lengths[:, None]] = 0
    rounds = torch.tensor([1, 1, 1])
    with torch.no_grad():
        base = summarizer(encoded, lengths, pos_seat, rounds)
        dirty = encoded.clone()
        dirty[1, 5:] = 99.0           # beyond row 1's four events
        dirty[2, 1:] = -7.0           # row 2 has no events
        out = summarizer(dirty, lengths, pos_seat, rounds)
        assert float((out - base).abs().max()) < 1e-6
        assert float((summarizer(encoded[:1], lengths[:1], pos_seat[:1], rounds[:1])
                      - base[:1]).abs().max()) < 1e-6


# ---- 4. caches against the reference -----------------------------------------------------


def walk(actor, caches, device="cpu", count=4, rounds=6, seed=0, steps=80, after=None,
         twins=(), float_atol=0.0):
    """Advance ``count`` matches at different speeds. At every step a random subset decides;
    each cache's contexts must reproduce the uncached reference forward. ``twins`` pairs
    caches whose memories must agree exactly (CPU) or to ``float_atol``."""
    rng = np.random.default_rng(seed)
    matches = [round_events(rounds, salt=i) for i in range(count)]
    streams = [PublicStream(i) for i in range(count)]
    fed = [0] * count
    done = lambda: all(f == len(m) for f, m in zip(fed, matches))
    worst_ref, step = 0.0, 0
    while not done() and step < steps:
        step += 1
        pick = [int(i) for i in rng.permutation(count)[:rng.integers(1, count + 1)]]
        rds = [matches[i][fed[i]][1] if fed[i] < len(matches[i]) else rounds - 1 for i in pick]
        picks = [(j, r, streams[i].prefix) for j, (i, r) in enumerate(zip(pick, rds))]
        batch = [streams[i] for i in pick]
        with torch.no_grad():
            reference = actor.decision_states(None, decision_inputs(batch, picks, device, seed=step))
        outputs = {}
        for name, cache in caches.items():
            keys = [(i, streams[i].match_id) for i in pick]
            meta, memory = cache.encode(keys, batch, decision_rounds=rds)
            inputs = decision_inputs(batch, picks, device, seed=step, one_decision_per_stream=True)
            inputs.streams = meta
            with torch.no_grad():
                got = actor.decision_states(memory, inputs)
            torch.testing.assert_close(got, reference, **TOLERANCE, msg=lambda m, n=name: f"{n}: {m}")
            worst_ref = max(worst_ref, worst(got, reference))
            outputs[name] = (meta, memory)
        for first, second in twins:
            (m1, a), (m2, b) = outputs[first], outputs[second]
            span = min(a.shape[1], b.shape[1])
            assert torch.equal(m1.context_prefix, m2.context_prefix)
            for left, right in ((a[:, :span], b[:, :span]),
                                (m1.pos_seat[:, :span], m2.pos_seat[:, :span]),
                                (m1.pos_round[:, :span], m2.pos_round[:, :span])):
                if float_atol and left.dtype.is_floating_point:
                    torch.testing.assert_close(left, right, rtol=0.0, atol=float_atol)
                else:
                    assert torch.equal(left, right), (first, second, step)
        if after is not None:
            after(step, streams, caches)
        for i in pick:
            for _ in range(int(rng.integers(0, 7))):
                if fed[i] < len(matches[i]):
                    streams[i].append_token(*matches[i][fed[i]])
                    fed[i] += 1
    assert done(), "the walk should finish every match"
    return worst_ref


@pytest.mark.parametrize("kinds", [("batched", "paged"), ("batched", "page-span"),
                                   ("batched", "paged-decoder-kv")])
def test_caches_reproduce_the_reference_over_six_rounds(device, kinds):
    actor = route_a_actor(7, device)
    caches = {kind: make_caches(actor, kind, device) for kind in kinds}
    # Paged storage runs the same kernels as the batched cache (bitwise on the CPU). A page span
    # narrows the attention width, so it is tier 2 (FP32 summation order) on every device.
    atol = 1e-5 if kinds[1] == "page-span" else (2e-6 if device == "cuda" else 0.0)
    deviation = walk(actor, caches, device, twins=[kinds], float_atol=atol)
    print(f"max |cache - reference| {kinds} {device}: {deviation:.3e}")
    assert deviation < 2e-5
    assert caches[kinds[0]].rebuilds == caches[kinds[1]].rebuilds


@pytest.mark.parametrize("summaries", [0, 4])
@torch.no_grad()
def test_grouped_cuda_new_events_across_pages_and_rounds(summaries, monkeypatch):
    """Compare all cached K/V and positions across holes, page growth and mixed prefix lengths."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs NVIDIA Ampere or newer")
    pytest.importorskip("triton")
    from tests.helpers import torch_mode
    from train import history_grouped_router as grouped

    calls = []
    projection = grouped._Projection

    def watch(*args):
        calls.append(args[0])
        return projection(*args)

    monkeypatch.setattr(grouped, "_Projection", watch)
    with torch_mode(tf32=True):
        cfg = policy_config(tokens=summaries, width=64, heads=4, max_rounds=8, negative_slope=.01)
        actors = [fresh_player(cfg, i)[0].cuda().eval() for i in (4, 8)]
        heads = SnapshotHeads(encoder=True, capacity=12)
        for i in range(12):
            heads.slot(i, actors[i % 2])
        heads.retain({0, 11})
        caches = []
        for _ in range(2):
            pool = KVPagePool.for_actor(actors[0], pages=2, page_tokens=16, decoder_layers=2)
            caches.append([PagedHistoryCache(a, pool, chunk_size=17, page_span=True,
                                             attention_backend="triton") for a in actors])
        games = [round_events(6, salt=i) for i in range(6)]
        streams = [PublicStream(i) for i in range(6)]
        for step in range(6):
            for i, (events, stream) in enumerate(zip(games, streams)):
                for event in events[stream.prefix:step * 7 + i * 4]:
                    stream.append_token(*event)
            rounds = [g[min(s.prefix, len(g) - 1)][1] for s, g in zip(streams, games)]
            outputs = []
            for mode, (a, b) in enumerate(caches):
                parts = [(a, [(i, i) for i in range(4)], streams[:4], 0),
                         (b, [(4, 4), (5, 5)], streams[4:], 11)]
                before = len(calls)
                memory, seat, rd, kv = merged_encode(
                    parts, heads, 64, return_pos=True, return_decoder_kv=True,
                    rounds=rounds if summaries else None, grouped=bool(mode))
                if not mode:
                    assert len(calls) == before
                outputs.append((memory, seat, rd, *kv[0], *kv[1]))
            for expected, actual in zip(*outputs, strict=True):
                torch.testing.assert_close(actual, expected, rtol=.004, atol=.004)
        assert any(set(ids) == {0, 11} for ids in calls)


@pytest.mark.parametrize("with_decoder_kv", [False, True])
def test_merged_snapshot_encoding_matches_per_identity_caches(device, with_decoder_kv):
    actors = [route_a_actor(seed, device) for seed in (1, 2, 3)]
    pool = KVPagePool.for_actor(actors[0], page_tokens=16, pages=2,
                                decoder_layers=2 if with_decoder_kv else 0)
    merged = [PagedHistoryCache(a, pool, chunk_size=16) for a in actors]
    separate = [PagedHistoryCache(a, chunk_size=16) for a in actors]
    heads = SnapshotHeads(encoder=True)
    slots = [heads.slot(identity, a) for identity, a in zip((5, 9, 11), actors)]
    use, use_slots = [0, 2], [slots[0], slots[2]]
    matches = [round_events(6, salt=i) for i in range(5)]
    streams = [PublicStream(i) for i in range(5)]
    fed = [0] * 5
    rng = np.random.default_rng(3)
    deviation = 0.0
    complete = 0
    for step in range(60):
        if all(n == len(match) for n, match in zip(fed, matches)):
            # Exercise each saturated assignment twice, including the no-op cache hit.
            if complete == 4:
                break
            complete += 1
        picks = [[0, 2, 3], [1, 4]] if step % 2 == 0 else [[1, 3], [0, 4, 2]]
        rds = {i: matches[i][fed[i]][1] if fed[i] < len(matches[i]) else 5
               for pick in picks for i in pick}
        parts = [(merged[a], [(i, i) for i in pick], [streams[i] for i in pick], slot, )
                 for a, pick, slot in zip(use, picks, use_slots)]
        size = max(min(rds[i], 4) * 4 + streams[i].prefix
                   - round_bounds(streams[i].rounds, streams[i].prefix, rds[i])[0] + 1
                   for pick in picks for i in pick)
        out = merged_encode(parts, heads, size, return_pos=True, return_decoder_kv=with_decoder_kv,
                            rounds=[rds[i] for pick in picks for i in pick])
        memory, pos_seat, pos_round = out[:3]
        row = 0
        for a, pick in zip(use, picks):
            meta, expected = separate[a].encode([(i, i) for i in pick], [streams[i] for i in pick],
                                                decision_rounds=[rds[i] for i in pick])
            n, span = len(pick), min(size, expected.shape[1])
            deviation = max(deviation, worst(memory[row:row + n, :span], expected[:, :span]))
            assert torch.equal(pos_seat[row:row + n, :span], meta.pos_seat[:, :span])
            assert torch.equal(pos_round[row:row + n, :span], meta.pos_round[:, :span])
            row += n
        for pick in picks:
            for i in pick:
                for _ in range(int(rng.integers(1, 6))):
                    if fed[i] < len(matches[i]):
                        streams[i].append_token(*matches[i][fed[i]])
                        fed[i] += 1
        assert pool.used_pages < 120
    assert complete == 4
    print(f"max |merged - per-identity| decoder_kv={with_decoder_kv} {device}: {deviation:.3e}")
    assert deviation < 2e-5
    for a in use:
        assert merged[a].encoded_tokens == separate[a].encoded_tokens


@torch.no_grad()
def test_cold_first_slot_rebuild_keeps_slot_and_cache_indices(device):
    actors = [route_a_actor(seed, device) for seed in (1, 2)]
    heads = SnapshotHeads(encoder=True)
    pool = KVPagePool.for_actor(actors[0], page_tokens=8, pages=2, decoder_layers=2)
    streams = [build_stream(round_events(3, i), i, 27) for i in range(10)]
    parts = []
    for a, (start, stop) in enumerate(((0, 8), (8, 10))):
        cache = PagedHistoryCache(actors[a], pool, chunk_size=8)
        keys = [(i, i) for i in range(start, stop)]
        parts.append((cache, keys, streams[start:stop], heads.slot(a, actors[a])))

    snapshots = parts[1][0]
    for _ in range(2):
        out = merged_encode(parts, heads, 13, return_pos=True, return_decoder_kv=True,
                            rounds=[2] * len(streams))
        for actor, (cache, keys, group, slot), start in zip(actors, parts, (0, 8)):
            ref = PagedHistoryCache(actor, chunk_size=8)
            meta, expected = ref.encode(keys, group, decision_rounds=[2] * len(keys))
            rows = slice(start, start + len(group))
            torch.testing.assert_close(out[0][rows], expected[:, :13], **TOLERANCE)
            assert torch.equal(out[1][rows], meta.pos_seat[:, :13])
            assert torch.equal(out[2][rows], meta.pos_round[:, :13])
        parts[0][0].clear()
    assert snapshots.encoded_tokens == 2 * (27 + 3)


def test_old_round_pages_are_recycled():
    """Eight rounds, four kept: the pool never holds more than the summaries' ring plus
    the current round, and a finished round's pages go back to the pool."""
    actor = route_a_actor(8)
    P, K, R = 8, 4, actor.config.max_rounds
    pool = KVPagePool.for_actor(actor, page_tokens=P, pages=2,
                                decoder_layers=actor.config.private_decoder_layers)
    cache = PagedHistoryCache(actor, pool, chunk_size=16)
    longest = max(PER_ROUND)
    bound = -(-(R * K) // P) + -(-(1 + longest) // P)       # ring of summaries + current round
    whole_match = -(-(1 + sum(PER_ROUND[r % len(PER_ROUND)] for r in range(8))) // P)
    used = []

    def check(step, streams, caches):
        entries = list(cache.entries.values())
        assert pool.used_pages == sum(len(e.pages) + len(e.sum_pages) for e in entries)
        owned = [p for e in entries for p in e.pages + e.sum_pages]
        assert len(set(owned)) == len(owned) and 0 not in owned and not set(owned) & set(pool.free)
        assert not pool.memory[:P].any(), "the null page stays zero"
        for e in entries:
            assert len(e.pages) <= -(-(1 + longest) // P) and len(e.sum_pages) <= -(-(R * K) // P)
        used.append(pool.used_pages)

    walk(actor, {"paged": cache}, count=1, rounds=8, steps=200, after=check)
    assert used and max(used) <= bound < whole_match
    # Without recycling the last decision would hold the whole match.
    cache.clear()
    assert pool.used_pages == 0


@pytest.mark.parametrize("changed", ["encoder", "summarizer"])
def test_weight_updates_refresh_cached_rounds_and_summaries(device, changed):
    """A cache built on old weights must not serve stale rounds or stale summaries: after
    either the public encoder or only the summarizer changes it equals a fresh cache."""
    actor = route_a_actor(9, device)
    cache = make_caches(actor, "paged-decoder-kv", device)
    events = round_events(5)
    stream = build_stream(events, upto=cut(events, 3, 4))
    keys, rounds = [(0, 0)], [3]
    cache.encode(keys, [stream], decision_rounds=rounds)
    with torch.no_grad():
        if changed == "encoder":
            actor.public.weight.add_(1e-2)
        else:
            actor.round_summarizer.output_norm.weight.mul_(1.5)
            actor.round_summarizer.slot_embed.add_(0.1)
    meta, memory = cache.encode(keys, [stream], decision_rounds=rounds)
    fresh_meta, fresh = make_caches(actor, "paged-decoder-kv", device).encode(
        keys, [stream], decision_rounds=rounds)
    torch.testing.assert_close(memory, fresh, rtol=1e-5, atol=1e-6)
    picks = [(0, 3, stream.prefix)]
    with torch.no_grad():
        expected = actor.decision_states(None, decision_inputs([stream], picks, device))
        inputs = decision_inputs([stream], picks, device, one_decision_per_stream=True)
        inputs.streams = meta
        torch.testing.assert_close(actor.decision_states(memory, inputs), expected, **TOLERANCE)


@pytest.mark.parametrize("r,local,tokens", [(0, 0, 4), (1, 0, 4), (5, 3, 8)])
@torch.no_grad()
def test_forked_search_reuses_summaries_and_only_appends_public_events(r, local, tokens):
    actor = route_a_actor(10, tokens=tokens)
    root = BatchedHistoryCache(actor, chunk_size=8)
    events = round_events(r + 1)
    events = events[:cut(events, r, local)]
    stream = build_stream(events)
    key = (0, 0)
    root.prefill([key], [stream], decision_rounds=[r])
    source = root.entries[key]
    original = [t for t in (*source.keys, *source.values, source.memory, source.pos_seat,
                            source.pos_round, source.sums, source.sum_round) if t is not None]
    saved = [t.clone() for t in original]
    branches = [build_stream(events) for _ in range(3)]
    fork = ForkedHistoryCache(root, key, branches)
    assert fork.capacity == 32  # round-local, even after the summary ring wrapped
    initial = root.encoded_tokens
    for extra, rows in [((0, 0, 0), [0]), ((1, 2, 0), [2, 0, 0]),
                        ((1, 0, 39), [2, 1, 2, 0]), ((0, 3, 0), [1, 0])]:
        for i, n in enumerate(extra):
            for j in range(n):
                branches[i].append_token(valid_token(i, j + 1), r, 3)
        meta, memory = fork.encode(rows)
        batch = [branches[i] for i in rows]
        assert root.encoded_tokens == initial + sum(fork.lengths - local - 1)
        assert meta.lengths.tolist() == meta.context_prefix.tolist() == [
            min(r, actor.config.max_rounds) * tokens + b.prefix - source.start for b in batch]
        ref, expected = BatchedHistoryCache(actor).encode(
            [(j, 0) for j in range(len(rows))], batch, decision_rounds=[r] * len(rows))
        assert torch.equal(meta.pos_seat, ref.pos_seat)
        assert torch.equal(meta.pos_round, ref.pos_round)
        torch.testing.assert_close(memory, expected, **TOLERANCE)
        picks = [(j, r, b.prefix) for j, b in enumerate(batch)]
        inputs = decision_inputs(batch, picks, one_decision_per_stream=True)
        inputs.streams = meta
        torch.testing.assert_close(actor.decision_states(memory, inputs),
                                   states(actor, batch, picks), **TOLERANCE)
    assert list(root.entries) == [key] and root.entries[key] is source
    assert source.length == local + 1
    assert all(torch.equal(a, b) for a, b in zip(original, saved))
    # The live cache can advance and overwrite its ring without touching a fork.
    root.prefill([key], [stream], decision_rounds=[r + 1])
    after, again = fork.encode(rows)
    assert torch.equal(again, memory) and torch.equal(after.pos_round, meta.pos_round)


def test_forked_search_checks_the_full_prefix_and_refuses_cross_round_extensions():
    actor = route_a_actor(10)
    root = BatchedHistoryCache(actor)
    events = round_events(3)
    stream = build_stream(events)
    key = (0, 0)
    root.prefill([key], [stream], decision_rounds=[2])
    token, r, phase = events[0]
    for wrong in (tamper(events, 0), tamper(events, -1), events[:-1],
                  [(token, 1, phase)] + events[1:], [(token, r, 3)] + events[1:]):
        with pytest.raises(ValueError, match="extend"):
            ForkedHistoryCache(root, key, [build_stream(wrong)])
    other = build_stream(events)
    fork = ForkedHistoryCache(root, key, [other])
    other.append_token(valid_token(), 3, 3)
    with pytest.raises(ValueError, match="root round"):
        fork.encode([0])
    with pytest.raises(ValueError, match="root round"):
        ForkedHistoryCache(root, key, [other])
    other.reset()
    with pytest.raises(ValueError, match="reset"):
        fork.encode([0])
    with torch.no_grad():
        actor.public.weight.add_(0.1)
    with pytest.raises(RuntimeError, match="weights"):
        fork.encode([0])


# ---- collector, all sampling caches ------------------------------------------------------

def collector_players(device, ids=(0, 1, 2, 3), heads=4, **extra):
    config = HistoryPolicyConfig(width=32, layers=1, heads=heads, action_width=16, fusion_width=24,
                                 critic_width=16, critic_layers=1, max_rounds=4,
                                 private_decoder_layers=1, round_summary_tokens=4, **extra)
    return {i: fresh_player(config, 40 + i)[0].to(device) for i in ids}


@lru_cache(maxsize=None)
def collect(device, arm, steps=480, router=False, heads=4):
    players = collector_players(device, heads=heads, **(ROUTER if router else {}))
    kwargs = dict(ARMS[arm])
    collector = rollout.HistoryCollector(
        make_env(6, 23), players[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator(device=device).manual_seed(31), device=device,
        seat_policy=lambda env, match: [0, 1 + env % 3, 2, 1 + (env + match) % 3],
        resolve_policy=players.__getitem__, record_choices=True, **kwargs)
    collector.test_stats = [collector.collect(steps // 3) for _ in range(3)]
    return collector


ARMS = {
    "uncached": dict(kv_cache=False),
    "kv-cache": dict(kv_cache=True),
    "paged": dict(kv_cache=True, paged_cache=True),
    "paged-page-span": dict(kv_cache=True, paged_cache=True, page_span=True),
    "paged-decoder-kv": dict(kv_cache=True, paged_cache=True, decoder_kv_cache=True),
    "merged-snapshots": dict(kv_cache=True, batch_snapshot_policies=True),
    "merged-encoder": dict(kv_cache=True, paged_cache=True, batch_snapshot_policies=True,
                           batch_snapshot_encoder=True),
    "merged-encoder-snapshot-decoder-kv": dict(
        kv_cache=True, paged_cache=True, batch_snapshot_policies=True, batch_snapshot_encoder=True,
        decoder_kv_cache=True, snapshot_decoder_kv_cache=True),
}
CAUSAL = {"merged-snapshots", "merged-encoder", "merged-encoder-snapshot-decoder-kv",
          "paged-page-span", "paged-decoder-kv"}


def test_collection_reaches_the_rounds_route_a_needs(device):
    rounds = collect(device, "uncached").buffer.compact()["round"]
    assert int(rounds.max()) >= 5, "need rounds beyond max_rounds to exercise forgetting"


def test_kv_cache_collection_matches_the_uncached_reference(device):
    # Float noise of a cache vs the reference forward (learner rows); choices are identical.
    collector = collect(device, "kv-cache")
    assert_same_collection(collect(device, "uncached"), collector, float_atol=2e-5)
    # mean_prefix counts the whole match; the effective prefix is what the decoder reads.
    # The streams have grown past each row since, so cut every row at its own prefix.
    data = collector.buffer.compact()
    expected = np.asarray([
        min(r, 4) * 4 + p - round_bounds(collector.store.stream(e, m).rounds, p, r)[0]
        for e, m, r, p in zip(data["env"].tolist(), data["match"].tolist(),
                              data["round"].tolist(), data["prefix"].tolist())])
    stats = collector.test_stats
    assert sum(s.effective_prefix_sum for s in stats) == int(expected.sum())
    assert max(s.effective_prefix_max for s in stats) == int(expected.max())
    assert all(s.mean_effective_prefix < s.mean_prefix for s in stats)


@pytest.mark.parametrize("arm", ["paged-decoder-kv", "merged-encoder-snapshot-decoder-kv"])
def test_collector_arms_match_the_plain_kv_cache(device, arm):
    plain, fast = collect(device, "kv-cache"), collect(device, arm)
    # Paged storage runs the same kernels: bitwise on the CPU. Merged snapshot arms and page
    # spans are tier 2 (FP32 reduction order); on these seeds they flip no choice.
    atol = 2e-6 if device == "cuda" else (2e-5 if arm in CAUSAL else 0.0)
    assert_same_collection(plain, fast, float_atol=atol)
    if arm.startswith("merged-encoder"):
        assert fast.kv_pool is not None and fast.snapshot_heads.encoder
        assert fast.cache_metrics()["pool_used_pages"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA Triton paged attention")
def test_triton_paged_attention_arm_matches():
    pytest.importorskip("triton")
    ARMS["paged-triton"] = dict(kv_cache=True, paged_cache=True, triton_paged_attention=True)
    # Triton paged attention supports head depth in (16, 32, 64, 128); width=32, heads=2 -> depth=16.
    assert_same_collection(collect("cuda", "kv-cache", heads=2),
                           collect("cuda", "paged-triton", heads=2),
                           float_atol=2e-5)


@pytest.mark.parametrize("joint", [False, True])
def test_round_summary_learner_prefill_rebuilds_after_update(device, joint):
    def run(prefill):
        players = collector_players(device, heads=2)
        cache = ARMS["merged-encoder-snapshot-decoder-kv"] if joint else ARMS["kv-cache"]
        col = rollout.HistoryCollector(
            make_env(4, 23), players[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
            torch.Generator(device=device).manual_seed(31), device=device,
            seat_policy=lambda env, match: [0 if env else 1, 2, 1, 3],
            resolve_policy=players.__getitem__, record_choices=True, joint_learner=joint,
            prefill_learner_cache=prefill, **cache)
        with col.frozen_weights():
            col.collect(192)
        # The old cache must be invalidated even when prefill is the first
        # operation on the new weights. Opponent-only seats need no learner.
        with torch.no_grad():
            players[0].bos.add_(.02)
        with col.frozen_weights():
            col.collect(24)
        assert max(col.buffer.compact()["round"]) > 0
        assert all(key[0] for key in col.caches[0].entries)
        return col

    assert_same_collection(run(False), run(True), float_atol=2e-5)


def test_round_summary_prefill_stops_at_the_last_public_event():
    actor = route_a_actor()
    col = rollout.HistoryCollector(
        make_env(2, 1), actor, rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator(), kv_cache=True, paged_cache=True, prefill_learner_cache=True)
    keys = [(0, 0), (1, 0)]
    streams = [build_stream([]), build_stream(round_events(2))]
    col.store.streams.update(zip(keys, streams))
    col.assignments.update({k: np.zeros(4, np.int64) for k in keys})
    col.collect(steps=0)  # Run the actual prefill without advancing either match.
    cache = col.caches[0]
    assert [cache.entries[k].round for k in keys] == [0, 1]
    # The next decision can start a new round before that round emits any event.
    cache.prefill(keys, streams, decision_rounds=[0, 2])
    assert cache.entries[keys[1]].round == 2 and cache.entries[keys[1]].length == 1


def test_candidate_router_collection_matches(device):
    reference = collect(device, "uncached", steps=160, router=True)
    plain = collect(device, "kv-cache", steps=160, router=True)
    assert_same_collection(reference, plain, float_atol=2e-5)
    assert_same_collection(plain,
                           collect(device, "merged-encoder-snapshot-decoder-kv", steps=160, router=True),
                           float_atol=2e-5 if device == "cpu" else 2e-6)


# ---- 6. gradients ------------------------------------------------------------------------

def test_a_late_decision_trains_the_early_rounds_and_the_summarizer():
    actor = route_a_actor(12).train()
    # Zero-initialised seat biases make the four seat states identical at init, so the seat
    # self-attention's own bias has no gradient until the first step breaks the symmetry.
    with torch.no_grad():
        for name, p in actor.round_summarizer.named_parameters():
            if "bias" in name and p.ndim > 1:
                p.normal_(0.0, 1.0)
    events = round_events(6)
    stream = build_stream(events)
    inputs = decision_inputs([stream], [(0, 2, cut(events, 2, 3))])
    collect_list: list = []
    out = actor.decision_states(None, inputs, collect=collect_list)
    (encoded, _targets), = collect_list
    encoded.retain_grad()
    out.square().sum().backward()
    assert encoded.shape[0] == 3                       # rounds 0, 1 and 2, each encoded once
    for entry, length in ((0, PER_ROUND[0]), (1, PER_ROUND[1])):
        grad = encoded.grad[entry, 1:1 + length]
        assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0, entry
    assert float(encoded.grad[2, 1:4].abs().sum()) > 0          # the 3 current events it saw
    assert float(encoded.grad[2, 4:].abs().sum()) == 0          # the future of round 2: nothing
    for name, parameter in actor.round_summarizer.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().sum()) > 0, name
    assert float(actor.public.weight.grad.abs().sum()) > 0
    # Forgotten rounds are not even encoded: a round-5 decision reads rounds 1..5.
    inputs = decision_inputs([stream], [(0, 5, cut(events, 5, 4))])
    collect_list = []
    actor.decision_states(None, inputs, collect=collect_list)
    assert collect_list[0][0].shape[0] == 5


# ---- 8. boundaries -----------------------------------------------------------------------

def test_unsupported_consumers_refuse_route_a():
    from eval.botzone.numpy_actor import validate_architecture

    actor = route_a_actor(13)
    record = config_record(actor.config)
    with pytest.raises(ValueError, match="round summaries"):
        validate_architecture(record)


def test_danlm_round_zero_slab_cache_matches_the_batched_cache():
    """The DanLM arena plays single rounds: a route A actor's context there is BOS plus the
    round's events, exactly what its whole-stream slab cache holds."""
    import random

    from eval.danlm.batched_arena import SlabHistoryCache, Uploader
    from tests.support.rounds import play_streams

    actor = route_a_actor(14)
    rounds = play_streams(4, 60, seed=11)
    streams = [PublicStream() for _ in rounds]
    reference = BatchedHistoryCache(actor)
    slab = SlabHistoryCache(actor, slots=len(rounds) + 2, upload=Uploader("cpu"), capacity=32)
    slots, rng, fed = [2, 0, 5, 1], random.Random(0), [0] * len(rounds)
    for step in range(10):
        for i, events in enumerate(rounds):
            for _ in range(rng.randrange(0, 9)):
                if fed[i] < len(events):
                    streams[i].append(events[fed[i]])
                    fed[i] += 1
        chosen = sorted(rng.sample(range(len(rounds)), 3))
        sub = [streams[i] for i in chosen]
        prefix = torch.tensor([s.prefix for s in sub])
        with torch.no_grad():
            meta_ref, memory_ref = reference.encode([(i, s.generation) for i, s in zip(chosen, sub)],
                                                    sub, decision_rounds=[0] * len(sub))
            meta, memory = slab.encode([slots[i] for i in chosen], sub,
                                       torch.tensor([slots[i] for i in chosen]), prefix)
        assert torch.equal(meta.context_prefix, meta_ref.context_prefix)
        assert torch.equal(meta.context_prefix, prefix)
        for row, s in enumerate(sub):
            n = s.prefix + 1
            torch.testing.assert_close(memory[row, :n], memory_ref[row, :n], rtol=1e-5, atol=1e-5)
            assert torch.equal(meta.pos_seat[row, :n], meta_ref.pos_seat[row, :n])
            assert torch.equal(meta.pos_round[row, :n], meta_ref.pos_round[row, :n])
        # And the decision states agree with the uncached reference forward.
        picks = [(j, 0, s.prefix) for j, s in enumerate(sub)]
        expected = actor.decision_states(None, decision_inputs(sub, picks, seed=step))
        inputs = decision_inputs(sub, picks, seed=step, one_decision_per_stream=True)
        inputs.streams = meta
        with torch.no_grad():
            torch.testing.assert_close(actor.decision_states(memory, inputs), expected, **TOLERANCE)


def test_danlm_arena_refuses_later_rounds(monkeypatch):
    from types import SimpleNamespace

    from eval.danlm import batched_arena

    actor = route_a_actor(15)
    monkeypatch.setitem(batched_arena._W, "cache", None)
    monkeypatch.setitem(batched_arena._W, "actor_dev", actor)
    monkeypatch.setitem(batched_arena._W, "upload", None)
    request = SimpleNamespace(payload=[SimpleNamespace(stream=None, slot=0), None, None, [0], 0,
                                       None, None, 1])
    with pytest.raises(ValueError, match="round 0 only"):
        batched_arena._queue_ours([request])
