"""Compare the independent scalar and VecEnv evaluation paths end to end."""
import gd
import numpy as np
import pytest
import torch

from eval.arena import play_matches
from eval.batched import BatchActor, EvalConfig, play_duplicate_batch, play_matches_batch
from eval.duplicate import generate_deals, play_duplicate_teams
from eval.history_events import HistoryStreamStore
from eval.history_policy import HistoryPolicy
from eval.policies import GreedyPolicy, RandomPolicy, load_policy
from eval.tribute import generate_tribute_deals
from tests.helpers import tiny_actor


def model_policy(*, learned=False, sample=False):
    return HistoryPolicy(tiny_actor(seed=51, heads=2), heuristic_tribute=not learned, sample=sample)


@pytest.mark.parametrize("learned, wave, threads", [(False, 1, 1), (True, 5, 2)])
def test_mixed_duplicate_all_fields_match_reference(single_thread, learned, wave, threads):
    team = (model_policy(learned=learned), GreedyPolicy())
    opponents = (GreedyPolicy(), GreedyPolicy())
    deals = generate_deals(2, 33) + generate_tribute_deals(2, 33)
    expected = [play_duplicate_teams(d, team, opponents, 101 + i) for i, d in enumerate(deals)]
    config = EvalConfig(batch_size=wave, engine_threads=threads)
    assert play_duplicate_batch(deals, team, opponents, 101, config) == expected


def test_stochastic_policies_replay_with_fixed_batch_config(single_thread):
    policy = model_policy(sample=True)
    args = (generate_deals(3, 77), (policy, policy), (GreedyPolicy(), GreedyPolicy()))
    first = play_duplicate_batch(*args, seed=42, config=EvalConfig(batch_size=2))
    assert play_duplicate_batch(*args, seed=42, config=EvalConfig(batch_size=2)) == first
    assert len(first) == 3


def test_match_seed_order_and_counters_across_batches(single_thread):
    agent, opponent = model_policy(learned=True), GreedyPolicy()
    indices = [3, 0, 7]
    actual = play_matches_batch(agent, opponent, indices, seed=81, config=EvalConfig(batch_size=2))
    assert actual == play_matches(agent, opponent, indices, seed=81)


def test_batched_samples_follow_scalar_play_probabilities(single_thread):
    policy = model_policy(sample=True)
    deal = generate_deals(1, 123)[0]
    engine, state = gd.Engine(), gd.MatchState()
    engine.set_deal(state, deal)
    policy.start_match()
    inputs = policy.decision_inputs(engine, state, engine.legal_actions(state))
    with torch.inference_mode():
        expected = policy.actor.candidate_log_probs(inputs).exp().numpy()

    # Draw repeatedly from a real batch of identical openings.
    env = gd.VecEnv(64)
    env.reset([deal] * 64)
    batch = env.pending()
    player = BatchActor(policy, 42, HistoryStreamStore(64))
    samples = np.concatenate([player.act(batch, np.arange(64)) for _ in range(64)])
    actual = np.bincount(samples, minlength=len(expected)) / len(samples)
    se = np.sqrt(expected * (1 - expected) / len(samples))
    assert np.all(np.abs(actual - expected) < 6 * se + 0.005)


def test_scripted_arena_does_not_import_torch():
    from tests.support.isolated import run_isolated

    run_isolated("""
        import io, json
        from contextlib import redirect_stdout
        from eval.arena import main
        from eval.ladder import evaluate
        for backend in ("batched", "scalar"):
            with redirect_stdout(io.StringIO()) as output:
                main(["--eval-backend", backend, "--deals", "2", "--matches", "1"])
            report = json.loads(output.getvalue())
            assert report["match"]["matches"] == 1 and report["duplicate"]["deals"] == 2
        ladder = evaluate("greedy", None, ("random", "greedy"), deals=2, seed=13)
        assert ladder["deals"] == 2 and len(ladder["duplicates"]["pair_scores"]) == 2
        batch = evaluate("greedy", None, ("greedy", "greedy"), deals=2, seed=13, batch_size=2)
        assert not batch["evaluator"]["kv_cache"]
    """, blocked_packages={"torch"}, blocked_modules=set())


def test_scripted_policies_skip_encoding_with_identical_results(monkeypatch, single_thread):
    real_vec_env = gd.VecEnv
    calls = []
    force_encoding = True

    def make_env(*args, **kwargs):
        if force_encoding:
            kwargs["encode"] = True
        calls.append(kwargs.get("encode"))
        return real_vec_env(*args, **kwargs)

    monkeypatch.setattr(gd, "VecEnv", make_env)
    team = (load_policy('greedy'), RandomPolicy())
    opponents = (GreedyPolicy(), GreedyPolicy())
    deals = generate_deals(7, 63) + generate_tribute_deals(3, 63)
    config = EvalConfig(batch_size=4)
    expected = play_duplicate_batch(deals, team, opponents, 17, config)
    expected_matches = play_matches_batch(team[0], opponents[0], range(3), 17, config=config)

    calls.clear()
    force_encoding = False
    assert play_duplicate_batch(deals, team, opponents, 17, config) == expected
    assert play_matches_batch(team[0], opponents[0], range(3), 17, config=config) == expected_matches
    assert calls and all(call is False for call in calls)

    calls.clear()
    play_duplicate_batch(generate_deals(1, 17), (model_policy(), team[0]), opponents, 17, config)
    assert calls == [True]


def test_bounds_and_unsupported_policy_fail_explicitly():
    from eval.batched import play_round_pairs_batch

    with pytest.raises(ValueError):
        EvalConfig(batch_size=0)
    with pytest.raises(ValueError):
        EvalConfig(engine_threads=0)

    class Custom(GreedyPolicy):
        pass

    with pytest.raises(TypeError, match='scalar'):
        BatchActor(Custom(), 0)
    greedy = GreedyPolicy()
    with pytest.raises(RuntimeError, match='exceeded 1 rounds'):
        play_matches_batch(greedy, greedy, range(2), max_rounds=1)
    with pytest.raises(RuntimeError, match='exceeded 1 decisions'):
        play_duplicate_batch(generate_deals(2), (greedy, greedy), (greedy, greedy), max_decisions=1)
    leg = (generate_deals(1)[0], (greedy,) * 3)
    with pytest.raises(ValueError, match="one policy per seat"):
        play_round_pairs_batch([(leg, leg)], gd.RuleConfig.botzone())
    env = gd.VecEnv(2)
    with pytest.raises(ValueError):
        env.reset(match_seeds=[1])
    with pytest.raises(ValueError):
        env.reset(generate_deals(2), match_seeds=[1, 2])


def test_nonfinite_model_scores_rejected(single_thread):
    policy = model_policy()
    with torch.no_grad():
        for p in policy.actor.parameters():
            p.fill_(float('nan'))
    with pytest.raises(ValueError, match='finite'):
        play_duplicate_batch(generate_deals(1), (policy, policy), (GreedyPolicy(), GreedyPolicy()))


def test_tied_logits_preserve_first_candidate(single_thread):
    policy = model_policy(learned=True)
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    team, opponents = (policy, policy), (GreedyPolicy(), GreedyPolicy())
    deals = generate_deals(1, 12) + generate_tribute_deals(1, 12)
    expected = [play_duplicate_teams(d, team, opponents) for d in deals]
    assert play_duplicate_batch(deals, team, opponents) == expected


def test_tied_batch_checks_scalar_replay_probabilities(single_thread, monkeypatch):
    policy = HistoryPolicy(tiny_actor(private_hidden=16, trunk_hidden=32, private_decoder_layers=1))
    env = gd.VecEnv(2, num_threads=1)
    env.reset(generate_deals(2, 13))
    batch = env.pending()
    player = BatchActor(policy, 42, HistoryStreamStore(2), kv_cache=True)

    def scores(inputs, encoded=None):
        # A finite tie goes through the uncached scalar forward. Only that
        # forward has a bad logit, so its log-probability check must still run.
        logits = inputs.obs.new_zeros(len(inputs.cand))
        if inputs.decisions == 1:
            logits[0] = torch.inf
        return logits, inputs.rows

    monkeypatch.setattr(policy.actor, "score_candidates", scores)
    with pytest.raises(ValueError, match="finite log-probabilities"):
        player.act(batch, np.arange(2))


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("sample", [False, True])
def test_wide_cpu_blocks_keep_whole_decisions_and_sample_order(single_thread, monkeypatch, cache, sample):
    policy = HistoryPolicy(tiny_actor(private_hidden=16, trunk_hidden=32, private_decoder_layers=1,
                                      round_summary_tokens=4), sample=sample)
    env = gd.VecEnv(4, num_threads=1)
    env.reset(generate_deals(4, 13))
    batch = env.pending()
    # Revisit a stream across blocks, with a single oversized decision between
    # two exact fits. Use prefixes of the legal lists to control each width.
    ids = np.array([3, 1, 0, 3, 2])
    widths = np.array([2, 3, 7, 1, 4])
    offsets = np.asarray(batch.offsets)
    assert (np.diff(offsets)[ids] >= widths).all()
    moves = np.asarray(batch.cand)
    cand = np.concatenate([moves[offsets[i]:offsets[i] + n] for i, n in zip(ids, widths)])
    args = (ids, np.asarray(batch.seat)[ids], np.asarray(batch.obs)[ids],
            cand, np.cumsum(np.r_[0, widths]), np.asarray(batch.round_index)[ids])
    expected = BatchActor(policy, 19, HistoryStreamStore(4), cache).act_history(*args)
    actor = BatchActor(policy, 19, HistoryStreamStore(4), cache)
    batches = []
    original = policy.batch_inputs

    def record(*args, **kwargs):
        inputs = original(*args, **kwargs)
        batches.append(inputs.offsets.diff().tolist())
        return inputs

    monkeypatch.setattr("eval.batched._CPU_CANDIDATES", 5)
    monkeypatch.setattr(policy, "batch_inputs", record)
    np.testing.assert_array_equal(actor.act_history(*args), expected)
    assert batches == ([widths.tolist()] if sample else [[2, 3], [7], [1, 4]])


@pytest.mark.parametrize("sample", [False, True])
def test_vecenv_compacts_only_the_current_cpu_block(single_thread, monkeypatch, sample):
    from eval import batched

    policy = HistoryPolicy(tiny_actor(private_hidden=16, trunk_hidden=32, private_decoder_layers=1),
                           sample=sample)
    env = gd.VecEnv(7, num_threads=1)
    env.reset(generate_deals(7, 13))
    batch = env.pending()
    # Leave holes as in a mixed-policy wave. The first two lists fit exactly.
    selected = np.array([0, 2, 4, 6])
    widths = np.diff(batch.offsets)[selected]
    budget = int(widths[:2].sum())
    expected_groups = [[0, 2]]
    expected_groups.extend([[4, 6]] if widths[2:].sum() <= budget else [[4], [6]])
    monkeypatch.setattr(batched, "_CPU_CANDIDATES", budget)
    compact = batched.gather(batch.obs, batch.cand, batch.offsets, selected)
    env_ids = np.asarray(batch.env_id)[selected]
    expected = BatchActor(policy, 19, HistoryStreamStore(7), True).act_history(
        env_ids, np.asarray(batch.seat)[selected], *compact, np.asarray(batch.round_index)[selected])

    calls = []
    gather = batched.gather

    def record(obs, cand, offsets, index):
        calls.append(index.tolist())
        return gather(obs, cand, offsets, index)

    monkeypatch.setattr(batched, "gather", record)
    actual = BatchActor(policy, 19, HistoryStreamStore(7), True).act(batch, selected)
    np.testing.assert_array_equal(actual, expected)
    assert calls == ([selected.tolist()] if sample else expected_groups)


def test_split_cpu_cache_tracks_later_turns_and_exchanges(single_thread, monkeypatch):
    policy = HistoryPolicy(tiny_actor(private_hidden=16, trunk_hidden=32, private_decoder_layers=1,
                                      round_summary_tokens=4), heuristic_tribute=False)
    args = (generate_tribute_deals(2, 33), (policy, policy), (GreedyPolicy(), GreedyPolicy()))
    config = EvalConfig(batch_size=2, kv_cache=True)
    monkeypatch.setattr("eval.batched._CPU_CANDIDATES", 10**8)
    reference = play_duplicate_batch(*args, seed=91, config=config)
    monkeypatch.setattr("eval.batched._CPU_CANDIDATES", 16)
    assert play_duplicate_batch(*args, seed=91, config=config) == reference
