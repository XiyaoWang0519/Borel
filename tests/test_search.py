"""C3 v0 information boundary and bounded rollout checks."""
from eval.policies import load_policy
import random

import gd
import pytest

from eval.policies import GreedyPolicy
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
    tuned = load_policy("search@unseen_threshold=30,time_ms=250.0:greedy").config
    assert (tuned.unseen_threshold, tuned.time_ms) == (30, 250.0)
    assert tuned.max_worlds == SearchConfig().max_worlds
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
    from eval.policies import load_policy
    from eval.duplicate import generate_deals, play_duplicate
    from train.history_model import HistoryPolicyConfig, fresh_player, checkpoint_payload, save_history_checkpoint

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


@pytest.mark.parametrize('batch_size', [5])
def test_all_actions_batched_search_matches_scalar(batch_size):
    import numpy as np
    import torch
    from eval.history_policy import HistoryPolicy, apply_and_observe, resolve_forced_passes
    from train.history_model import HistoryPolicyConfig, fresh_player
    torch.set_num_threads(1)
    actor, _ = fresh_player(HistoryPolicyConfig(width=16, layers=1, heads=2,
        action_width=16, fusion_width=16, critic_width=16, critic_layers=1), seed=3)
    base = HistoryPolicy(actor)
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
    original = [a.copy() for a in base.stream.arrays()]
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
    import torch
    from eval.history_policy import HistoryPolicy, apply_and_observe, resolve_forced_passes
    from train.history_model import HistoryPolicyConfig, fresh_player
    torch.set_num_threads(1)
    actor, _ = fresh_player(HistoryPolicyConfig(width=16, layers=2, heads=2,
        action_width=16, fusion_width=16, critic_width=16, critic_layers=1), seed=5)
    base = HistoryPolicy(actor)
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
    original = [a.copy() for a in base.stream.arrays()]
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
    from test_history_eval import make_checkpoint  # only this test needs a checkpoint
    ckpt, _ = make_checkpoint(tmp_path, aux_heads="belief")
    assert load_policy(f"search@sampler=belief,time_ms=1e2:{ckpt}").config == SearchConfig(
        sampler="belief", time_ms=100.0)
    assert load_policy("search@unseen_threshold=30,time_ms=250.0:greedy").config == SearchConfig(
        unseen_threshold=30, time_ms=250.0)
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
