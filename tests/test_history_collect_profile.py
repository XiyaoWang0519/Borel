"""Collection profiling only adds timings and counters; it never changes what is collected."""
from dataclasses import asdict

import numpy as np
import pytest
import torch

from train import history_rollout as rollout
from train.history_model import HistoryPolicyConfig, fresh_player
from train.history_ppo import HistoryPPOConfig, HistoryTrainer, parse_resume_overrides
from test_history_rollout import make_env

PHASES = {"env_pending", "events_and_rounds", "metadata_and_assignment", "input_indexing",
          "decision_upload", "public_cache_or_collation", "actor_and_sampling",
          "decision_download", "buffer_and_counters", "env_step"}


@pytest.fixture(autouse=True)
def single_thread():
    previous = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(previous[0])
        torch.use_deterministic_algorithms(previous[1], warn_only=previous[2])


def player(seed):
    actor, _ = fresh_player(HistoryPolicyConfig(width=16, layers=1, action_width=16,
                                               fusion_width=16, critic_width=16), seed)
    return actor


def test_profile_leaves_rows_choices_and_streams_unchanged():
    policies = {i: player(17 + i) for i in (0, 1, 2)}
    runs = []
    for profile in (False, True):
        collector = rollout.HistoryCollector(
            make_env(4, 23), policies[0], rollout.MatchEventStore(),
            rollout.SequenceRolloutBuffer(), torch.Generator().manual_seed(31),
            seat_policy=lambda env, match: [0, 1, 0, 2], resolve_policy=policies.__getitem__,
            record_choices=True, kv_cache=True, profile=profile,
            temperature=0.8, epsilon=0.2)
        runs.append((collector, collector.collect(24)))
    (plain, plain_stats), (profiled, profiled_stats) = runs
    assert len(plain.choice_log) == len(profiled.choice_log) == 24
    for before, after in zip(plain.choice_log, profiled.choice_log):
        assert before.tobytes() == after.tobytes()
    for name, before in plain.buffer.compact().items():
        after = profiled.buffer.compact()[name]
        assert before.dtype == after.dtype and before.shape == after.shape
        assert before.tobytes() == after.tobytes()
    assert torch.equal(plain.generator.get_state(), profiled.generator.get_state())
    assert plain.policy_decisions == profiled.policy_decisions
    assert plain.store.streams.keys() == profiled.store.streams.keys()
    for key, stream in plain.store.streams.items():
        for before, after in zip(stream.arrays(), profiled.store.streams[key].arrays()):
            assert np.array_equal(before, after)
    same = {k: v for k, v in asdict(plain_stats).items() if k not in rollout.PROFILE_STATS}
    assert same == {k: v for k, v in asdict(profiled_stats).items()
                    if k not in rollout.PROFILE_STATS}
    # Off: no timings or call shapes at all.
    assert all(not getattr(plain_stats, k) for k in rollout.PROFILE_STATS)
    # On: every phase, the per-group split of the per-call phases, exact call counts.
    assert set(profiled_stats.phase_seconds) == PHASES
    assert set(profiled_stats.group_phase_seconds) == {"learner", "snapshot"}
    for split in profiled_stats.group_phase_seconds.values():
        assert set(split) == {"public_cache_or_collation", "actor_and_sampling"}
    for name in ("public_cache_or_collation", "actor_and_sampling"):
        total = sum(split[name] for split in profiled_stats.group_phase_seconds.values())
        assert total == pytest.approx(profiled_stats.phase_seconds[name], rel=1e-9, abs=1e-12)
    calls = profiled_stats.policy_call_rows
    assert sum(sum(sizes.values()) for sizes in calls.values()) == profiled_stats.policy_batches
    rows = sum(size * count for sizes in calls.values() for size, count in sizes.items())
    assert rows == sum(profiled.policy_decisions.values())
    assert profiled_stats.policy_batches > profiled_stats.steps
    cs = profiled_stats.candidate_stats
    assert cs["learner_decisions"] == profiled.policy_decisions[0]
    assert cs["snapshot_decisions"] == sum(v for k, v in profiled.policy_decisions.items() if k != 0)
    for prefix in ("learner", "snapshot"):
        assert cs[f"{prefix}_candidates"] >= cs[f"{prefix}_decisions"] > 0
        assert cs[f"{prefix}_max_candidates"] >= 1
        assert 0 <= cs[f"{prefix}_decisions_gt_100"] <= cs[f"{prefix}_decisions"]
        assert 0 <= cs[f"{prefix}_candidates_gt_100"] <= cs[f"{prefix}_candidates"]
    assert "snapshot_merged_steps" not in cs


def test_resume_can_switch_profiling_on_and_records_it(tmp_path):
    cfg = HistoryPPOConfig(width=16, layers=1, heads=4, num_envs=2, steps_per_update=20,
                           epochs=1, minibatch_matches=1, snapshot_updates=1, seed=9)
    trainer = HistoryTrainer(cfg, tmp_path / "start")
    trainer.update()
    checkpoint = trainer.save()
    overrides = parse_resume_overrides(["profile_collection=true",
                                        "profile_collection_warmup=1"])
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "diag", resume=checkpoint,
                             resume_overrides=overrides)
    assert resumed.config.profile_collection and resumed.config.profile_collection_warmup == 1
    assert resumed.config_changes[-1] == dict(
        at_update=1, changes={"profile_collection": [False, True],
                              "profile_collection_warmup": [0, 1]})
    first, second = resumed.update(), resumed.update()
    assert not first["collection_profile_synchronized"]
    assert second["collection_profile_synchronized"] and second["collection_phase_seconds"]
    with pytest.raises(ValueError, match="warmup"):
        HistoryPPOConfig(profile_collection_warmup=-1)
