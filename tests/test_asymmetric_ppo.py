"""A critic-only pass must leave the policy and its Adam moments alone."""
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers import small_trainer
from train.history_config import (HistoryPPOConfig, build_parser, config_dict,
                                  parse_training_args, resume_overrides_from_args)
from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryTrainer


def test_epoch_override_resume(tmp_path, single_thread):
    cfg = small_trainer(updates=3)
    assert not {"actor_epochs", "critic_epochs"}.intersection(config_dict(cfg))
    for key in ("actor_epochs", "critic_epochs"):
        with pytest.raises(ValueError, match="nonnegative"):
            HistoryPPOConfig(**{key: -1})
    path = tmp_path / "model.pt"
    first = HistoryTrainer(cfg, tmp_path / "first")
    first.update()
    first.save(path)

    def overrides(*flags):
        args = parse_training_args(build_parser(), ["--output", "x", "--resume", str(path), *flags])
        return resume_overrides_from_args(args)

    with pytest.raises(ValueError, match="only once"):
        overrides("--actor-epochs", "1", "--resume-set", "actor_epochs=1")
    second = HistoryTrainer(cfg, tmp_path / "second", resume=path,
                            resume_overrides=overrides("--actor-epochs", "1", "--critic-epochs", "2"))
    assert second.config_changes[-1] == dict(at_update=1, changes=dict(actor_epochs=[0, 1],
                                                                       critic_epochs=[0, 2]))
    second.update()
    second.save(path)
    third = HistoryTrainer(cfg, tmp_path / "third", resume=path, resume_overrides=overrides())
    assert third.config == second.config and third.config_changes == second.config_changes
    assert overrides("--actor-epochs", "0") == {"actor_epochs": 0}


def _worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2)
    try:
        trials = []
        for epochs in (1, 2):
            cfg = small_trainer(actor_epochs=1, critic_epochs=epochs,
                                ddp_global_minibatch=True, minibatch_matches=8)
            trainer = HistoryDDPTrainer(cfg, root / f"{epochs}-{rank}", rank=rank, world_size=2)
            trainer.update()
            trainer.check_synchronized()
            trials.append(trainer)
        control, extra = trials
        for attr in ("actor", "actor_optimizer"):
            torch.testing.assert_close(getattr(control, attr).state_dict(),
                                       getattr(extra, attr).state_dict(), rtol=0, atol=0)
        steps = [int(t.critic_optimizer.state[t.critic.head.bias]["step"]) for t in trials]
        assert steps[1] == 2 * steps[0] > 0
    finally:
        dist.destroy_process_group()


def test_two_rank_critic_only(tmp_path):
    mp.spawn(_worker, (tmp_path,), nprocs=2)
