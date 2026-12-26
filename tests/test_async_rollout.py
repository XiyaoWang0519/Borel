"""Bank ordering, replay ownership and policy version boundaries."""
from dataclasses import replace
import threading

import gd
import numpy as np
import pytest
import torch

from tests.helpers import small_trainer
from train.async_pipeline import run_pipeline
from train.common.async_env import AsyncVecEnv
from train.history_config import config_dict
from train.history_ppo import HistoryTrainer
from train.rollout.planning import plan_step, read_rows


def test_banks_match_monolithic_vecenv():
    env = gd.VecEnv(num_envs=4, num_threads=1, seed=93, actions=gd.ActionConfig.full(),
                    log_public_actions=True, log_env_limit=4)
    env.reset()
    rounds = 0
    with AsyncVecEnv(4, seed=93) as banks:
        banks.reset()
        for _ in range(135):
            row = env.pending()
            public = env.drain_public_batch()
            results = env.drain_finished_rounds()
            rounds += len(results)
            for start in (0, 2):
                actual = banks.pending()
                ix = slice(start, start + 2)
                for key in ("obs", "env_id", "match_id", "seat", "phase", "round_index",
                            "greedy_choice", "hidden_counts"):
                    np.testing.assert_array_equal(getattr(actual, key), getattr(row, key)[ix])
                a, b = row.offsets[start], row.offsets[start + 2]
                np.testing.assert_array_equal(actual.cand, row.cand[a:b])
                np.testing.assert_array_equal(actual.offsets, row.offsets[start:start + 3] - a)
                assert banks.row_state(0).hash() == env.row_state(start).hash()
                events = banks.drain_public_batch()
                assert not len(banks.drain_public_batch()["env_id"])
                mask = public["env_id"] // 2 == start // 2
                for name in public:
                    np.testing.assert_array_equal(events[name], public[name][mask])
                expected = [r for r in results if r.env_id // 2 == start // 2]
                for x, y in zip(banks.drain_finished_rounds(), expected, strict=True):
                    for name in ("env_id", "match_id", "round_index", "order", "num_finished_seats",
                                 "winning_team", "gain", "levels", "fails", "next_owner",
                                 "match_winner", "round_level", "seat_return"):
                        np.testing.assert_equal(getattr(x, name), getattr(y, name))
                assert not banks.drain_finished_rounds()
                choices = row.greedy_choice[ix].copy()
                banks.dispatch()
                banks.step(choices, defer=True)
                choices.fill(-1)
            env.step(row.greedy_choice.copy())
        banks.flush()
    assert rounds >= 4


def test_worker_error_joins():
    before = set(threading.enumerate())
    with pytest.raises((ValueError, RuntimeError, IndexError)):
        with AsyncVecEnv(2) as banks:
            banks.reset()
            banks.pending()
            banks.step(np.array([-1], np.int32))
            banks.flush()
    assert not any(t.name.startswith("gd-bank") for t in set(threading.enumerate()) - before)


def test_lanes_ppo_resume_and_cache(tmp_path):
    assert "rollout_lanes" not in config_dict(small_trainer())
    with pytest.raises(ValueError, match="128"):
        small_trainer(num_envs=258, rollout_lanes=2)
    cfg = small_trainer(rollout_lanes=2, rollout_kv_cache=True, steps_per_update=100)
    trainer = HistoryTrainer(cfg, tmp_path / "first")
    try:
        line = trainer.update()
        assert line["minibatches"] > 0
        assert trainer.progress["decisions"] == 400
        streams = [trainer.store.streams[i, 0] for i in range(4)]
        assert len({id(s) for s in streams}) == 4
        assert not np.array_equal(streams[0].tokens, streams[2].tokens)
        path = trainer.save()
    finally:
        trainer.collector.close()
    resumed = HistoryTrainer(replace(cfg, updates=2), tmp_path / "second", resume=path)
    try:
        assert resumed.env.num_banks == 2
        assert resumed.update()["minibatches"] > 0
        assert resumed.progress["decisions"] == 800
    finally:
        resumed.collector.close()


def test_group_order_matches_scalar(tmp_path):
    trainer = HistoryTrainer(small_trainer(num_envs=16), tmp_path)
    trainer.env.reset()
    rows = read_rows(trainer.collector, trainer.env.pending())
    rows.identities[:] = np.arange(16) * 7 % 5
    rows.policy[::4] = False
    plan = plan_step(trainer.collector, rows)
    for identity, group in enumerate(plan.groups):
        assert identity == group.identity
        expected = [i for i in range(16) if rows.policy[i] and rows.identities[i] == identity]
        np.testing.assert_array_equal(group.rows, expected)
        fields = plan.host_fields[identity * 8:identity * 8 + 8]
        counts = rows.counts[expected]
        ref = [np.arange(len(expected)), rows.prefix[expected], rows.obs[expected],
               rows.seat[expected], np.concatenate([rows.cand[rows.offsets[i]:rows.offsets[i + 1]]
                                                    for i in expected]),
               np.r_[0, counts.cumsum()], np.repeat(np.arange(len(expected)), counts),
               rows.round_index[expected]]
        for x, y in zip(fields, ref, strict=True):
            np.testing.assert_array_equal(x, y)


def test_lagged_history(tmp_path):
    cfg = small_trainer(num_envs=2, steps_per_update=95, rollout_async_env=True,
                        rollout_kv_cache=True, snapshot_updates=1)
    source, learner = [HistoryTrainer(cfg, tmp_path / name) for name in ("source", "learner")]
    before = source.actor.bos.detach().clone()
    lines = run_pipeline(source, learner, 3)
    assert [x["behavior_version"] for x in lines] == [0, 0, 1]
    assert all(x["decisions"] == 190 for x in lines)
    assert all(np.isfinite(x["stats"]["actor_grad_norm"]) for x in lines)
    assert not torch.equal(before, source.actor.bos)
    for x, y in zip(source.actor.parameters(), learner.actor.parameters(), strict=True):
        assert torch.equal(x, y)


def test_borel3_banks_and_pipeline():
    from train.borel3.model import Borel3Config
    from train.borel3.ppo import TrainConfig, Trainer

    cfg = TrainConfig(tables=2, rollout_lanes=2, epochs=1, fast=True, branch_points=1)
    model = Borel3Config(width=32, head_dim=16, move_width=16)
    source, learner = Trainer(model, cfg), Trainer(model, cfg)
    lines = run_pipeline(source, learner, 2)
    assert all(x["stats"]["pairs"] == 1 for x in lines)
    assert learner.samples == sum(x["decisions"] for x in lines)
    assert torch.isfinite(learner.actor.move[0].weight.grad).all()
    assert torch.equal(source.actor.move[0].weight, learner.actor.move[0].weight)


def test_borel2_shared_weights_and_lane_cache(tmp_path):
    from bench.history_steady_breakdown import fresh_borel2_config

    cfg = replace(fresh_borel2_config(32, 1, 4, 3, 23), rollout_lanes=2,
                  batch_snapshot_policies=True, batch_snapshot_encoder=True,
                  rollout_snapshot_decoder_kv_cache=True, rollout_joint_learner=True)
    trainer = HistoryTrainer(cfg, tmp_path)
    try:
        collector = trainer.collector
        stats = trainer.collect()
        assert (stats.steps, stats.decisions) == (3, 12)
        heads = collector.snapshot_heads
        assert set(heads.slots) == {0}
        cache = collector.caches[0]
        for i in range(4):
            assert cache.entries[i, 0].stream.stream is trainer.store.streams[i, 0]
        trainer.collect()
        assert heads is collector.snapshot_heads
        assert sorted(trainer.buffer.compact()["env"].tolist()) == np.repeat(np.arange(4), 6).tolist()
    finally:
        trainer.collector.close()
