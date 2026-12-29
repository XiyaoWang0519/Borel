"""C3 v0 information boundary and bounded rollout checks."""
import random

import gd
import pytest

from eval.policies import GreedyPolicy, load_policy
from eval.search import SearchConfig, SearchPolicy


def late_state(seed=33):
    engine = gd.Engine()
    state = gd.MatchState()
    engine.new_match(state, seed)
    for _ in range(200):
        assert state.phase == gd.Phase.Play
        unseen = 108 - len(state.hand(state.to_move)) - sum(len(state.played(s)) for s in range(4))
        if unseen <= 12 and len(engine.legal_actions(state)) >= 2:
            return engine, state
        actions = engine.legal_actions(state)
        engine.apply(state, actions[engine.greedy(state)])
    raise AssertionError("fixture did not reach a searchable endgame")


def test_sampler_conserves_cards_and_public_seat_sizes():
    _, state = late_state()
    original = state.serialize()
    seat = state.to_move
    for seed in range(20):
        sample = state.determinize_uniform(seat, seed)
        assert sample.hand(seat) == state.hand(seat)
        assert [len(sample.hand(s)) for s in range(4)] == [len(state.hand(s)) for s in range(4)]
        counts = [0] * 54
        for s in range(4):
            for card in sample.hand(s) + sample.played(s):
                counts[card] += 1
        assert counts == [2] * 54
    assert state.serialize() == original


def test_same_visible_information_same_sample_and_search_choice():
    engine, state = late_state()
    seat = state.to_move
    alternate_truth = state.determinize_uniform(seat, 991)
    assert state.observation(seat).tolist() == alternate_truth.observation(seat).tolist()
    for seed in range(10):
        a = state.determinize_uniform(seat, seed)
        b = alternate_truth.determinize_uniform(seat, seed)
        assert [a.hand(s) for s in range(4)] == [b.hand(s) for s in range(4)]
    config = SearchConfig(time_ms=2000, max_worlds=2, max_actions=3)
    choices = []
    for source in (state, alternate_truth):
        policy = SearchPolicy(GreedyPolicy(), config)
        actions = engine.legal_actions(source)
        choices.append(policy.select(engine, source, actions, random.Random(765)))
        assert policy.completed == 1 and policy.worlds_completed == [2]
    assert choices[0] == choices[1]


def test_clone_play_matches_serial_replay_and_time_fallback():
    engine, state = late_state()
    world = state.determinize_uniform(state.to_move, 73)
    copy = gd.MatchState.deserialize(world.serialize())
    for _ in range(50):
        if world.phase == gd.Phase.RoundEnd:
            break
        action = engine.legal_actions(world)[0]
        engine.apply(world, action)
        engine.apply(copy, action)
        assert world.hash() == copy.hash()
    actions = engine.legal_actions(state)
    policy = SearchPolicy(GreedyPolicy(), SearchConfig(time_ms=0.000001,
                                                       min_worlds=2, max_worlds=2))
    rng = random.Random(17)
    assert policy.select(engine, state, actions, rng) == engine.greedy(state)
    assert policy.fallbacks == 1 and policy.completed == 0


def test_custom_blueprint_cannot_inspect_live_hidden_hands():
    class CheatingPolicy(GreedyPolicy):
        pass

    with pytest.raises(TypeError, match="audited built-in"):
        SearchPolicy(CheatingPolicy())


@pytest.mark.parametrize("field,value", [
    ("time_ms", float("inf")), ("time_ms", float("nan")),
    ("prior_blueprint", float("inf")), ("kl_temperature", float("inf")),
    ("value_margin", float("nan")),
])
def test_nonfinite_search_parameters_are_rejected(field, value):
    with pytest.raises(ValueError, match="invalid search configuration"):
        SearchConfig(**{field: value})


def test_search_spec_takes_config_overrides():
    from eval.policies import load_policy

    assert load_policy("search:greedy").config == SearchConfig()
    assert load_policy("search@unseen_threshold=30,time_ms=250.0:greedy").config == SearchConfig(
        unseen_threshold=30, time_ms=250.0)
    for bad in ("search@no_such_field=1:greedy", "search@unseen_threshold=:greedy",
                "search@unseen_threshold=30:"):
        with pytest.raises(ValueError):
            load_policy(bad)


def test_history_search_isolates_branches_and_hidden_truth():
    import numpy as np
    import torch

    from eval.history_policy import HistoryPolicy, apply_and_observe, resolve_forced_passes
    from train.history_model import HistoryPolicyConfig, fresh_player

    torch.set_num_threads(1)
    actor, _ = fresh_player(HistoryPolicyConfig(width=16, layers=1, heads=2,
        action_width=16, fusion_width=16, critic_width=16, critic_layers=1), seed=3)
    base = HistoryPolicy(actor)
    search = SearchPolicy(base, SearchConfig(time_ms=10000, max_worlds=2, max_actions=3))
    search.start_match()
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.new_match(state, 33)
    for _ in range(300):
        resolve_forced_passes(engine, state, [search])
        assert state.phase == gd.Phase.Play
        actions = engine.legal_actions(state)
        unseen = 108 - len(state.hand(state.to_move)) - sum(len(state.played(s)) for s in range(4))
        if unseen <= 12 and len(actions) >= 2:
            break
        apply_and_observe(engine, state, actions[engine.greedy(state)], [search])
    else:
        raise AssertionError('no late decision')
    before = [a.copy() for a in base.stream.arrays()]
    serialized = state.serialize()
    alternate = state.determinize_uniform(state.to_move, 991)
    choices = []
    for source in (state, alternate):
        choices.append(search.select(engine, source, engine.legal_actions(source), random.Random(765)))
        for expected, actual in zip(before, base.stream.arrays()):
            np.testing.assert_array_equal(expected, actual)
        assert state.serialize() == serialized
        assert engine.auto_pass is False
    assert search.completed == 2 and choices[0] == choices[1]
    # An expired budget also preserves the live stream and root decision.
    fallback = SearchPolicy(base, SearchConfig(time_ms=0.000001))
    assert fallback.select(engine, state, actions, random.Random(7)) == base.select(engine, state, actions, random.Random(7))
    assert fallback.fallbacks == 1
    for expected, actual in zip(before, base.stream.arrays()):
        np.testing.assert_array_equal(expected, actual)


def test_history_search_checkpoint_duplicate_lifecycle(tmp_path):
    import torch

    from eval.duplicate import generate_deals, play_duplicate
    from eval.policies import load_policy
    from train.history_model import (
        HistoryPolicyConfig,
        checkpoint_payload,
        fresh_player,
        save_history_checkpoint,
    )

    torch.set_num_threads(1)
    actor, critic = fresh_player(HistoryPolicyConfig(width=16, layers=1, heads=2,
        action_width=16, fusion_width=16, critic_width=16, critic_layers=1), seed=3)
    path = tmp_path / 'history.pt'
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage='test', seed=3))
    search = load_policy(f'search@time_ms=0.000001:{path}')
    opponent = load_policy(str(path))
    score = play_duplicate(generate_deals(1, 13)[0], search, opponent, 5)
    assert score.pair_difference == 0
    assert search.blueprint.matches_started == opponent.matches_started == 2
    assert search.blueprint.stream is not opponent.stream


def history_late_root(layers, seed, **options):
    """A tiny history policy that played match 33 to a late root with more than four actions,
    and its stream arrays at that root."""
    import torch

    from eval.history_policy import HistoryPolicy, apply_and_observe, resolve_forced_passes
    from tests.helpers import tiny_actor

    torch.set_num_threads(1)
    base = HistoryPolicy(tiny_actor(seed, layers=layers, heads=2, critic_layers=1, **options))
    base.start_match()
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.new_match(state, 33)
    for _ in range(300):
        resolve_forced_passes(engine, state, [base])
        actions = engine.legal_actions(state)
        unseen = 108-len(state.hand(state.to_move))-sum(len(state.played(s)) for s in range(4))
        if unseen <= 12 and len(actions) > 4:
            break
        apply_and_observe(engine, state, actions[engine.greedy(state)], [base])
    else:
        raise AssertionError('no wide late root')
    return base, engine, state, actions, [a.copy() for a in base.stream.arrays()]


@pytest.mark.parametrize('batch_size', [5])
def test_all_actions_batched_search_matches_scalar(batch_size):
    import numpy as np
    base, engine, state, actions, original = history_late_root(layers=1, seed=3)
    results = []
    for size in (0, batch_size):
        policy = SearchPolicy(base, SearchConfig(max_actions=0, max_worlds=4, min_worlds=4,
            max_rollout_steps=0, time_ms=60000, selection='mean', rollout_batch_size=size))
        chosen = policy.select(engine, state, actions, random.Random(71))
        record = policy.decisions[0]
        assert record['candidates'] == record['legal_actions'] == len(actions)
        assert record['worlds'] == 4
        results.append((chosen, record['means']))
        for old, current in zip(original, base.stream.arrays()):
            np.testing.assert_array_equal(old, current)
        assert not engine.auto_pass
    assert results[0] == results[1]


@pytest.mark.parametrize('batch_size', [5])
def test_kv_cached_rollouts_match_full_reencode(batch_size):
    import numpy as np
    base, engine, state, actions, original = history_late_root(layers=2, seed=5)
    results = []
    for kv in (False, True):
        policy = SearchPolicy(base, SearchConfig(max_actions=0, max_worlds=4, min_worlds=4,
            max_rollout_steps=0, time_ms=60000, selection='mean', rollout_batch_size=batch_size,
            rollout_kv_cache=kv))
        chosen = policy.select(engine, state, actions, random.Random(71))
        record = policy.decisions[0]
        assert record['worlds'] == 4
        results.append((chosen, record['means']))
        for old, current in zip(original, base.stream.arrays()):
            np.testing.assert_array_equal(old, current)
        if kv:
            # Only the root entry outlives the call.
            assert list(policy._rollout_cache.entries) == [(0, 0)]
            assert policy._rollout_cache.appends > 0
    assert results[0][0] == results[1][0]
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-9)


def test_kv_rollouts_need_batched_rollouts_and_forks_must_extend_the_root():
    import numpy as np

    from train.history_inference import BatchedHistoryCache, ForkedHistoryCache
    from train.history_model import HistoryPolicyConfig, PublicStream, fresh_player
    from train.public_history import TOKEN_DIM

    with pytest.raises(ValueError, match="invalid search configuration"):
        SearchConfig(rollout_kv_cache=True)
    actor, _ = fresh_player(HistoryPolicyConfig(width=16, layers=1, heads=2, action_width=16,
                                                fusion_width=16, critic_width=16,
                                                critic_layers=1), seed=3)
    token = np.zeros(TOKEN_DIM, dtype=np.uint8)
    token[0] = token[158] = 1
    root = PublicStream()
    root.append_token(token, 0, 2)
    cache = BatchedHistoryCache(actor)
    cache.prefill([(0, 0)], [root])
    other = PublicStream()
    token[0], token[1] = 0, 1
    other.append_token(token, 0, 2)
    with pytest.raises(ValueError, match="extend"):
        ForkedHistoryCache(cache, (0, 0), [root, other])


def test_search_typed_spec(tmp_path):
    from tests.support.models import make_checkpoint  # only this test needs a checkpoint
    ckpt, _ = make_checkpoint(tmp_path, aux_heads="belief")
    assert load_policy(f"search@sampler=belief,time_ms=1e2:{ckpt}").config == SearchConfig(
        sampler="belief", time_ms=100.0)
    assert load_policy(f"search@sampler=conditional,belief_floor=0.2:{ckpt}").config == SearchConfig(
        sampler="conditional", belief_floor=0.2)
    assert load_policy(f"search@time_ms=0.000001:{ckpt}").config == SearchConfig(time_ms=0.000001)
    for n in (30, 40):
        assert load_policy(f"search@unseen_threshold={n}:{ckpt}").config == SearchConfig(
            unseen_threshold=n)


def test_search_spec_keeps_numeric_spelling_types():
    """Specs written for the earlier parser load with the same values and types."""
    def config(settings):
        return load_policy(f"search@{settings}:greedy").config

    decimal = config("unseen_threshold=30.0,time_ms=1,rollout_batch_size=2,rollout_kv_cache=1")
    assert (decimal.unseen_threshold, type(decimal.unseen_threshold)) == (30.0, float)
    assert (decimal.time_ms, type(decimal.time_ms)) == (1, int)
    assert (decimal.rollout_kv_cache, type(decimal.rollout_kv_cache)) == (1, int)
    assert config("unseen_threshold=30.5").unseen_threshold == 30.5
    assert config("rollout_batch_size=2,rollout_kv_cache=true").rollout_kv_cache is True
    assert config("rollout_kv_cache=False").rollout_kv_cache is False
    assert config("time_ms=1e2").time_ms == 100.0
    for bad in ("rollout_kv_cache=nan", "rollout_kv_cache=yes", "max_worlds=1e2",
                "time_ms=nan", "time_ms=inf", "max_worlds=x"):
        with pytest.raises(ValueError):
            config(bad)


@pytest.mark.parametrize("sampler", ["belief", "conditional"])
def test_weighted_search_needs_a_current_root_and_uses_the_requested_law(sampler):
    import numpy as np

    cfg = SearchConfig(sampler=sampler, belief_floor=0.18)
    with pytest.raises(TypeError, match="belief head"):
        SearchPolicy(GreedyPolicy(), cfg)
    base, engine, state, actions, _ = history_late_root(layers=1, seed=3, aux_heads="belief")
    policy = SearchPolicy(base, cfg)
    seat = state.to_move
    with pytest.raises(RuntimeError, match="root"):
        policy.sample_world(state, seat, random.Random(3))
    policy._root_decision(engine, state, actions, random.Random(7))
    weights = np.array(policy._world_weights).reshape(3, 54)
    np.testing.assert_allclose(weights.sum(axis=0), 1., atol=2e-7)
    assert (weights >= 0.06 - 1e-7).all()
    for seed in range(8):
        got = policy.sample_world(state, seat, random.Random(seed))
        expected = state.determinize_weighted(seat, random.Random(seed).getrandbits(64),
                                              policy._world_weights, conditional=sampler == "conditional")
        assert [got.hand(s) for s in range(4)] == [expected.hand(s) for s in range(4)]
    policy.start_match(7)
    with pytest.raises(RuntimeError, match="root"):
        policy.sample_world(state, seat, random.Random(3))


def test_conditional_search_keeps_hidden_truth_out_of_scalar_and_batched_branches(monkeypatch):
    import numpy as np

    base, engine, state, actions, original = history_late_root(layers=2, seed=5, aux_heads="belief")
    seat = state.to_move
    alternate = state.determinize_uniform(seat, 991)
    assert any(alternate.hand(s) != state.hand(s) for s in range(4))

    def forbid_hand(self, seat):
        raise AssertionError("search should use seat observations and public counts")

    monkeypatch.setattr(gd.MatchState, "hand", forbid_hand)
    results = []
    for batch in (0, 5):
        policy = SearchPolicy(base, SearchConfig(sampler="conditional", time_ms=60000, max_actions=0,
                              min_worlds=4, max_worlds=4, max_rollout_steps=0,
                              rollout_batch_size=batch, rollout_kv_cache=bool(batch)))
        for root in (state, alternate):
            choice = policy.select(engine, root, engine.legal_actions(root), random.Random(765))
            record = policy.decisions[-1]
            assert record["worlds"] == 4 and record["sampler"] == "conditional"
            counts = [root.hand_size(s) for s in range(4)]
            assert record["unseen"] == sum(counts) - counts[seat]
            assert record["own_cards"] == counts[seat] and record["min_cards"] == min(counts)
            results.append((choice, record["means"], policy._world_weights))
            for before, after in zip(original, base.stream.arrays(), strict=True):
                np.testing.assert_array_equal(before, after)
    assert all(item == results[0] for item in results[1:])


def test_conditional_requires_mass_on_a_complete_deal():
    engine, state = late_state()
    seat = state.to_move
    # Each residual copy has a positive weight, but not enough seats can accept any.
    weights = [1.] * 54 + [0.] * 108
    assert sum(bool(state.hand(s)) for s in range(4) if s != seat) > 1
    with pytest.raises(ValueError, match="positive weight"):
        state.determinize_weighted(seat, 11, weights, conditional=True)
    for bad in ([-1.], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            state.determinize_weighted(seat, 11, bad + [1.] * 161, conditional=True)
    with pytest.raises(ValueError, match="3 x 54"):
        state.determinize_weighted(seat, 11, [], conditional=True)


@pytest.mark.parametrize("scales", [(1e30, 1e25, 1e35), (1e-34, 1e-29, 1e-24)])
def test_conditional_handles_overflow_and_underflow_of_full_hand_products(scales):
    engine, state = gd.Engine(), gd.MatchState()
    engine.new_match(state, 9505)
    seat = state.to_move
    # Each seat holds exactly 27 cards. Multiplying every weight of one seat
    # by a common factor rescales all deals by the same factor to power 27.
    unit = [1.] * 162
    weights = [s for s in scales for _ in range(54)]
    for seed in range(8):
        expected = state.determinize_weighted(seat, seed, unit, conditional=True)
        actual = state.determinize_weighted(seat, seed, weights, conditional=True)
        assert [actual.hand(i) for i in range(4)] == [expected.hand(i) for i in range(4)]


def test_summary_search_matches_scalar_across_rounds_and_hidden_hands(single_thread):
    import numpy as np

    from eval.history_policy import HistoryPolicy, apply_and_observe
    from tests.support.grid import config
    from train.history_model import fresh_player

    # In this deal round 2 starts without tribute. No token yet names the new round.
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.new_match(state, 7)
    base = HistoryPolicy(fresh_player(config().policy_config(), 8)[0])
    base.start_match()
    while state.round_index < 2:
        if state.phase == gd.Phase.RoundEnd:
            engine.end_round(state)
            engine.begin_round(state)
        else:
            actions = engine.legal_actions(state)
            apply_and_observe(engine, state, actions[engine.greedy(state)], [base])
    assert state.phase == gd.Phase.Play and base.stream.rounds[-1] == 1
    opener = SearchPolicy(base, SearchConfig(unseen_threshold=108, min_worlds=1, max_worlds=1,
                          max_actions=2, max_rollout_steps=1, time_ms=60000,
                          rollout_batch_size=2, rollout_kv_cache=True))
    opener.select(engine, state, engine.legal_actions(state), random.Random(7))
    entry = opener._rollout_cache.entries[(0, 0)]
    assert (entry.round, entry.start, entry.length) == (2, base.stream.prefix, 1)
    while state.phase == gd.Phase.Play:
        actions = engine.legal_actions(state)
        unseen = sum(len(state.hand(i)) for i in range(4) if i != state.to_move)
        if unseen <= 12 and len(actions) >= 3:
            break
        apply_and_observe(engine, state, actions[engine.greedy(state)], [base])
    assert state.phase == gd.Phase.Play
    alternate = state.determinize_uniform(state.to_move, 991)
    assert any(alternate.hand(i) != state.hand(i) for i in range(4))
    original = [a.copy() for a in base.stream.arrays()]
    results = []
    for batch, kv in ((0, False), (2, False), (2, True)):
        search = SearchPolicy(base, SearchConfig(sampler="conditional", time_ms=60000,
                              min_worlds=1, max_worlds=1, max_actions=2, max_rollout_steps=0,
                              rollout_batch_size=batch, rollout_kv_cache=kv))
        for source in ((state, alternate) if kv else (state,)):
            choice = search.select(engine, source, engine.legal_actions(source), random.Random(765))
            record = search.decisions[-1]
            assert record["worlds"] == 1 and len(record["means"]) == 2
            results.append((choice, record["means"], search._world_weights))
            for before, after in zip(original, base.stream.arrays(), strict=True):
                np.testing.assert_array_equal(before, after)
    assert all(result == results[0] for result in results[1:])


@pytest.mark.parametrize("logits,sample", [(True, False), (False, False), (True, True), (False, True)])
def test_scored_root_runs_once_and_preserves_blueprint_choice_and_rng(monkeypatch, logits, sample):
    import torch

    wide = dict(private_hidden=16, trunk_hidden=16, private_decoder_layers=1) if logits else {}
    base, engine, state, actions, _ = history_late_root(layers=1, seed=3, aux_heads="belief", **wide)
    assert base.actor.config.greedy_from_logits == logits
    base.sample = sample
    calls = []
    full = base.actor.decision_states

    def count(*args, **kwargs):
        calls.append(1)
        return full(*args, **kwargs)

    def close(*args, **kwargs):
        # A unique best logit becomes tied with the first after subtracting log(n).
        values = torch.zeros(len(actions))
        values[1] = 1e-8
        return values

    monkeypatch.setattr(base.actor, "candidate_logits", close)
    reference = random.Random(51)
    expected = base.select(engine, state, actions, reference)
    if not sample:
        assert expected == int(logits)
    monkeypatch.setattr(base.actor, "decision_states", count)
    for trigger in ("unseen", "hand", "unsure", "hand_or_unsure"):
        cfg = SearchConfig(sampler="conditional", trigger=trigger, top_actions=3,
                           hand_threshold=27, confidence_threshold=1, time_ms=1e-9)
        search = SearchPolicy(base, cfg)
        rng = random.Random(51)
        before = base.decisions
        calls.clear()
        assert search.select(engine, state, actions, rng) == expected
        assert calls == [1] and base.decisions == before + 1
        assert rng.getstate() == reference.getstate()
        assert search.fallbacks == 1 and search.decisions[0]["candidates"] == 3
        assert search.decisions[0]["baseline"] == expected and len(search._world_weights) == 162


def test_scored_root_enforces_lifecycle_and_finite_distribution(monkeypatch):
    import torch

    base, engine, state, actions, _ = history_late_root(layers=1, seed=3, aux_heads="belief")
    policy = SearchPolicy(base, SearchConfig(sampler="conditional", trigger="unsure"))
    base.started = False
    with pytest.raises(RuntimeError, match="start_match"):
        policy.select(engine, state, actions, random.Random(8))
    base.started = True
    monkeypatch.setattr(base.actor, "candidate_logits",
                        lambda *a, **kw: torch.full((len(actions),), float("nan")))
    with pytest.raises(ValueError, match="finite"):
        policy.select(engine, state, actions, random.Random(8))
    assert policy._world_weights is None and not policy.decisions


def test_search_cli_records_sampler_and_top_actions(tmp_path, monkeypatch, single_thread):
    import json
    from eval.search import main
    from tests.support.models import make_checkpoint

    ckpt, _ = make_checkpoint(tmp_path, aux_heads="belief")
    out = tmp_path / "result.json"
    monkeypatch.setattr("sys.argv", ["eval.search", "--checkpoint", str(ckpt), "--deals", "1",
                        "--unseen-threshold", "108", "--sampler", "conditional", "--threads", "1",
                        "--top-actions", "3", "--max-actions", "2", "--time-ms", "0.000001",
                        "--output", str(out)])
    main()
    report = json.loads(out.read_text())
    assert report["status"] == "bounded_conditional_search_probe_not_G9"
    assert report["config"]["top_actions"] == 3
    decisions = report["search"]["decisions"]
    assert any(row["legal_actions"] > 3 for row in decisions)
    assert all(row["candidates"] == min(row["legal_actions"], 3) for row in decisions)
