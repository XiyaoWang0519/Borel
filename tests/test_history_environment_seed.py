"""History PPO must not repeat a neighbouring rank's deals on resume."""
import json

import gd
import pytest
import torch
import torch.distributed as dist

from tests.support.models import small_config
from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryTrainer, environment_seed


def test_seed_fields_keep_legacy_starts_separate():
    base = 2026122101
    ranks = range(8)
    updates = (1, 3720, 10_000, 10_001, 13_720, 20_000, 100_000_000)
    for rank in ranks:
        assert environment_seed(base, 0, rank) == base + 10_000_000 * rank
    resumed = {environment_seed(base, u, r) for u in updates for r in ranks}
    assert len(resumed) == len(updates) * len(ranks)
    assert all((s - base) % 2 for s in resumed)  # all old offsets were even
    assert environment_seed(base, 10_000, 1) == 3336842104
    assert environment_seed(1, 2**47 - 1, 2**16 - 1) == 0
    for update, rank in ((2**47, 0), (1, 2**16), (1, -1), (-1, 0)):
        with pytest.raises(ValueError, match="environment seed"):
            environment_seed(base, update, rank)


def _deals(env):
    env.reset()
    return [env.row_state(i).hash() for i in range(env.pending().rows)]


def test_resume_uses_saved_seed_and_update_for_each_rank(tmp_path, monkeypatch):
    # Exercise both trainer constructors serially. Only the collectives are stubbed.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    cfg = small_config(seed=19, updates=10_001)
    first = HistoryTrainer(cfg, tmp_path / "first")
    torch.rand(4, generator=first.generator)
    first.progress["updates"] = 10_000
    checkpoint = first.save()
    for rank in (0, 1):
        old = HistoryDDPTrainer(cfg, tmp_path / f"fresh-{rank + 1}", rank=rank + 1, world_size=3)
        previous = _deals(old.collector.env)
        assert previous == _deals(gd.VecEnv(cfg.num_envs, 1, cfg.seed + 10_000_000 * (rank + 1)))
        trainer = HistoryDDPTrainer(small_config(updates=10_002), tmp_path / str(rank),
                                    rank=rank, world_size=2, resume=checkpoint)
        event = json.loads((trainer.output / "population.jsonl").read_text().splitlines()[0])
        assert event["at_update"] == 10_000
        assert event["env_seed"] == environment_seed(cfg.seed, 10_000, rank)
        current = _deals(trainer.collector.env)
        assert current == _deals(gd.VecEnv(cfg.num_envs, 1, event["env_seed"]))
        assert set(previous).isdisjoint(current)
        assert trainer.collector.generator is trainer.generator
        if rank == 0:
            assert torch.equal(trainer.generator.get_state(), first.generator.get_state())
        else:
            assert trainer.generator.initial_seed() == cfg.seed + 7919 + 1000 * 10_000
