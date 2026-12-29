"""Decision grouping preserves first-use order through buffer lifecycle changes."""
import gd
import numpy as np
import pytest
import torch

from train.history_model import HIDDEN_DIM, PublicStream, StreamBatch
from train.history_rollout import MatchEventStore, SequenceRolloutBuffer
from train.public_history import TOKEN_DIM


def fixture(matches=64, decisions=128, tokens=600, candidates=12):
    """Interleaved decisions, distinct canonical candidate rows and full history."""
    rng = np.random.default_rng(7)
    store, buffer = MatchEventStore(), SequenceRolloutBuffer()
    env = np.arange(matches, dtype=np.int64)
    match = env % 3
    counts = rng.integers(max(1, candidates // 2), candidates + 1, size=matches)
    offsets = np.r_[0, np.cumsum(counts)]
    for decision in range(decisions):
        buffer.add_step(
            keep=np.ones(matches, bool), env_id=env, match_id=match,
            round_index=np.zeros(matches, np.int64), seat=(env + decision) % 4,
            phase=np.full(matches, 2),
            obs=rng.integers(0, 2, (matches, int(gd.OBS_DIM)), dtype=np.uint8),
            hidden=rng.integers(0, 5, (matches, HIDDEN_DIM), dtype=np.uint8),
            cand=rng.integers(0, 2, (int(offsets[-1]), int(gd.ACT_DIM)), dtype=np.uint8),
            offsets=offsets, chosen=decision % counts, logp=np.full(matches, -1., np.float32),
            prefix=np.full(matches, decision * tokens // decisions), version=1)
    for e, m in zip(env.tolist(), match.tolist()):
        stream = store.stream(e, m)
        for i in range(tokens):
            token = np.zeros(TOKEN_DIM, np.uint8)
            token[i % 4] = token[4 + i % 146] = token[158 + i % 28] = 1
            stream.append_token(token, i // 80, 2)
        buffer.finish_round(e, m, 0, (1., -1., 1., -1.))
    buffer.finalize(np.zeros(len(buffer), np.float32))
    return store, buffer


def expected_groups(buffer, rows):
    data = buffer.compact()
    keys = [tuple(int(data[name][row]) for name in ("env", "match")) for row in rows]
    unique = list(dict.fromkeys(keys))
    return unique, np.asarray([unique.index(key) for key in keys], np.int64)


def step():
    return dict(
        keep=np.ones(2, bool), env_id=np.arange(2), match_id=np.zeros(2, np.int64),
        round_index=np.zeros(2, np.int64), seat=np.array([0, 2]), phase=np.full(2, int(gd.Phase.Play)),
        obs=np.arange(6, dtype=np.uint8).reshape(2, 3), hidden=np.ones((2, HIDDEN_DIM), np.uint8),
        cand=np.arange(12, dtype=np.uint8).reshape(3, 4), offsets=np.array([0, 1, 3]),
        chosen=np.array([0, 1]), logp=np.array([0, -1], np.float32), prefix=np.zeros(2, np.int64),
        version=1, rule_choice=np.array([0, 1]), cand_probs=np.array([1, .6, .4], np.float32))


@pytest.mark.parametrize("phase", [gd.Phase.Play, gd.Phase.Tribute, gd.Phase.BackTribute])
def test_targets_follow_interleaved_rows_and_ignore_unfinished_positions(phase):
    buffer = SequenceRolloutBuffer(obs_dim=3, act_dim=4)
    for i, env in enumerate([0, 2, 0]):
        data = step()
        data["env_id"][0] = env
        data["seat"][1] = [2, 0, 2][i]
        if i < 2:
            data["phase"][1] = int(phase)
        buffer.add_step(**data)
    buffer.finish_round(1, 0, 0, [2., -2.])
    buffer.finish_round(2, 0, 0, [-1., 1.])
    # The unfinished table owns rows 0 and 4. Table 1 has three decisions
    # but its first two count as a single step only during exchanges.
    values = np.array([np.nan, .25, .125, -.5, np.nan, 1.], np.float32)
    assert buffer.finalize(values, gamma=.5, lam=1.) == 4
    np.testing.assert_array_equal(buffer.samples, [1, 3, 5, 2])
    np.testing.assert_array_equal(np.flatnonzero(buffer.done), [2, 5])
    first = .5 if phase == gd.Phase.Play else 1.
    np.testing.assert_array_equal(buffer.returns, [0., first, -1., 1., 0., 2.])
    np.testing.assert_array_equal(buffer.advantage, [0., first - .25, -1.125, 1.5, 0., 1.])


@pytest.mark.parametrize("change,error", [
    ({"rule_choice": [0, 2]}, ValueError),
    ({"cand_probs": [1, .5, float("nan")]}, FloatingPointError),
    ({"match_id": [0, 1]}, ValueError),
    ({"env_id": [2, 1], "round_index": [0, 1]}, ValueError),
    ({"env_id": [2, 2], "match_id": [1, 2]}, ValueError),
    ({"cand": np.zeros((2, 4), np.uint8)}, IndexError),
])
def test_rejected_step_can_be_retried_without_duplicate_trajectory_rows(change, error):
    buffer = SequenceRolloutBuffer(obs_dim=3, act_dim=4)
    buffer.add_step(**step())
    before = buffer.compact()
    with pytest.raises(error):
        buffer.add_step(**(step() | change))
    assert len(buffer) == len(buffer.trajectories) == 2
    assert buffer.open == {(0, 0): 0, (1, 0): 1} and buffer.compact() is before
    assert [t.rows for t in buffer.trajectories] == [[0], [1]]
    buffer.add_step(**step())
    for env in range(2):
        buffer.finish_round(env, 0, 0, [1, -1, 1, -1])
    assert buffer.finalize(np.zeros(4, np.float32)) == 4
    np.testing.assert_array_equal(buffer.samples, [0, 2, 1, 3])


def test_finish_validates_both_teams_before_closing_either():
    buffer = SequenceRolloutBuffer(obs_dim=3, act_dim=4)
    buffer.add_step(**(step() | {"env_id": [0, 0], "seat": [0, 1]}))
    with pytest.raises(IndexError):
        buffer.finish_round(0, 0, 0, [1])
    assert buffer.open == {(0, 0): 0, (0, 1): 1}
    assert not any(t.complete for t in buffer.trajectories)
    buffer.finish_round(0, 0, 0, [2, -2, 2, -2])
    assert [t.reward for t in buffer.trajectories] == [2, -2]


def test_compaction_keeps_one_owned_copy_and_rebuilds_derived_columns():
    buffer = SequenceRolloutBuffer(obs_dim=3, act_dim=4)
    original = step()
    buffer.add_step(**original)
    buffer.add_step(**(step() | {"env_id": [2, 2]}))
    assert buffer.trajectories[-1].rows == [2, 3]
    for key in ("cand", "obs", "hidden", "cand_probs", "rule_choice"):
        original[key].fill(0)
    before = buffer.compact()
    assert len(buffer.chunks) == 1
    for key, array in buffer.chunks[0].items():
        assert array is before[key]
    for key in ("cand", "obs", "hidden", "cand_probs", "rule_choice"):
        expected = step()[key]
        np.testing.assert_array_equal(before[key], np.concatenate([expected, expected]))
    before["old_value"] = np.zeros(4, np.float32)
    assert "old_value" not in buffer.chunks[0]
    buffer.add_step(**step())
    after = buffer.compact()
    assert "old_value" not in after and len(before["old_value"]) == 4
    np.testing.assert_array_equal(after["cand_start"], [0, 1, 3, 4, 6, 7])
    np.testing.assert_array_equal(before["cand_start"], [0, 1, 3, 4])
    buffer.finish_round(2, 0, 0, [2, -2, 2, -2])
    assert buffer.next_iteration() == {(0, 0), (1, 0)}
    carried = buffer.compact()
    assert buffer.chunks[0]["cand"] is carried["cand"]
    np.testing.assert_array_equal(carried["cand_probs"], [1, np.float32(.6), np.float32(.4)] * 2)
    np.testing.assert_array_equal(carried["cand_start"], [0, 1, 3, 4])


def test_grouping_preserves_duplicate_and_arbitrary_row_order():
    _, buffer = fixture(matches=4, decisions=4, tokens=8, candidates=3)
    for rows in (np.array([15, 0, 7, 15, 8, 10, 1]), np.zeros(0, np.int64),
                 buffer.samples, buffer.samples[::-1]):
        keys, index = buffer._group_rows(rows)
        expected_keys, expected_index = expected_groups(buffer, rows)
        assert keys == expected_keys
        np.testing.assert_array_equal(index, expected_index)


def test_training_batch_preserves_candidate_and_stream_order():
    store, buffer = fixture(matches=4, decisions=4, tokens=8, candidates=3)
    rows = np.array([15, 0, 7, 15, 8, 10, 1])
    keys, index = expected_groups(buffer, rows)
    # Even labels named after an actor input stay out of its observations.
    labels = {"label": rows + 7, "obs": rows + 91}
    batch = buffer.training_batch(rows, store, "cpu", extra=labels)
    data, inputs = buffer.compact(), batch.inputs
    np.testing.assert_array_equal(inputs.match_index, index)
    np.testing.assert_array_equal(inputs.obs, data["obs"][rows])
    np.testing.assert_array_equal(inputs.prefix, data["prefix"][rows])
    expected_streams = StreamBatch.from_streams([store.stream(*key) for key in keys], "cpu")
    for name in ("tokens", "rounds", "phases", "lengths"):
        assert torch.equal(getattr(inputs.streams, name), getattr(expected_streams, name))
    for position, row in enumerate(rows):
        start, count = data["cand_start"][row], data["cand_count"][row]
        np.testing.assert_array_equal(inputs.cand[inputs.offsets[position]:inputs.offsets[position + 1]],
                                      data["cand"][start:start + count])
        assert batch.chosen[position] == inputs.offsets[position] + data["chosen"][row]
    for name, label in labels.items():
        np.testing.assert_array_equal(batch.fields[name], label)
    np.testing.assert_array_equal(inputs.round_index, data["round"][rows])


def test_grouping_rebuilt_after_append_and_carryover():
    _, buffer = fixture(matches=3, decisions=4, tokens=8, candidates=3)
    # Keep one trajectory open, including non-contiguous rows, across the update.
    retained = buffer.trajectories[-1]
    retained.complete = False
    buffer.open[(retained.env, retained.team)] = len(buffer.trajectories) - 1
    buffer._group_rows(buffer.samples)
    buffer.next_iteration()
    before = buffer.compact()
    # Append an independent new match through the public storage API.
    buffer.add_step(
        keep=np.ones(1, bool), env_id=np.array([20]), match_id=np.array([4]),
        round_index=np.array([2]), seat=np.array([1]), phase=np.array([2]),
        obs=before["obs"][:1], hidden=before["hidden"][:1], cand=before["cand"][:1],
        offsets=np.array([0, 1]), chosen=np.array([0]), logp=np.array([-1.], np.float32),
        prefix=np.array([0]), version=2)
    rows = np.arange(len(buffer) - 1, -1, -1)
    keys, index = buffer._group_rows(rows)
    expected_keys, expected_index = expected_groups(buffer, rows)
    assert keys == expected_keys
    np.testing.assert_array_equal(index, expected_index)


def test_prefix_validation_honors_shortened_stream_override():
    store, buffer = fixture(matches=3, decisions=4, tokens=8, candidates=3)
    rows = np.array([11, 0, 7, 11])
    buffer.training_batch(rows, store, "cpu")
    key = expected_groups(buffer, rows)[0][0]
    with pytest.raises(ValueError, match="more history"):
        buffer.training_batch(rows, store, "cpu", streams={key: PublicStream(key[1])})


def test_empty_training_batch_and_match_groups():
    store, buffer = fixture(matches=2, decisions=2, tokens=2, candidates=1)
    buffer.samples = np.zeros(0, np.int64)
    assert buffer.match_groups() == {}
    batch = buffer.training_batch(buffer.samples, store, "cpu")
    assert batch.inputs.match_index.numel() == batch.chosen.numel() == 0
    assert batch.inputs.streams.lengths.numel() == 0
