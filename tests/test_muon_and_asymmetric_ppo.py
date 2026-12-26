"""Optimizer, epoch isolation, and cold replay checks for both self-play learners."""
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from bench.state_fingerprint import fingerprint
from tests.helpers import small_trainer
from train.borel3.ppo import Trainer, TrainConfig, Borel3Config
from train.common.muon import HybridMuonAdam, orthogonalize, partition
from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryTrainer

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16)


def test_newton_schulz_and_hybrid_step():
    torch.manual_seed(9)
    x = torch.randn(8, 32)
    polar = orthogonalize(x)
    assert torch.equal(polar, orthogonalize(x.T).T)
    assert torch.equal(orthogonalize(x * 0), x * 0)
    assert torch.all((torch.linalg.svdvals(polar) - 1).abs() < 0.35)
    model = nn.ModuleDict(dict(embedding=nn.Embedding(8, 8), norm=nn.LayerNorm(8),
                               gate=nn.Linear(8, 8), hidden=nn.Linear(8, 8), head=nn.Linear(8, 2)))
    hidden, rest = partition(model)
    assert hidden == [model.hidden.weight]
    assert set(rest) == set(model.parameters()) - set(hidden)
    opt = HybridMuonAdam(model, 0.02, TrainConfig(optimizer="muon"))
    for i in range(100):
        opt.zero_grad(set_to_none=True)
        loss = (model.head(model.hidden(x.T)) - x[:2].T).square().mean()
        if not i:
            initial = loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < initial * 0.02


def _make(gen, root, **opts):
    if gen == 2:
        return HistoryTrainer(small_trainer(minibatch_matches=8, **opts), root)
    return Trainer(SMALL, TrainConfig(epochs=1, branch_points=0, **opts))


def _policy(trainer):
    if isinstance(trainer, Trainer):
        params, opt = trainer.policy, trainer.optimizer
    else:
        params, opt = list(trainer.actor.parameters()), trainer.actor_optimizer
    return fingerprint([(p, opt.state.get(p)) for p in params])


def _critic_steps(trainer):
    opt = trainer.optimizer if isinstance(trainer, Trainer) else trainer.critic_optimizer
    return int(opt.state[trainer.critic.head.bias]["step"])


@pytest.mark.parametrize("gen", [2, 3])
@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_critic_only_preserves_policy_and_moments(tmp_path, gen, optimizer):
    control = _make(gen, tmp_path / "single", optimizer=optimizer)
    trial = _make(gen, tmp_path / "extra", optimizer=optimizer, actor_epochs=1, critic_epochs=3)
    control.update()
    trial.update()
    assert _policy(control) == _policy(trial)
    assert _critic_steps(trial) == 3 * _critic_steps(control) > 0


@pytest.mark.parametrize("gen", [2, 3])
def test_muon_resume(tmp_path, gen):
    trainer = _make(gen, tmp_path / "train", optimizer="muon", muon_weight_decay=0.01)
    trainer.update()
    path = tmp_path / "checkpoint.pt"
    trainer.save(path)
    other = (HistoryTrainer(small_trainer(), tmp_path / "resume", resume=path)
             if gen == 2 else Trainer.resume(path))
    assert other.config.optimizer == "muon"
    assert _policy(trainer) == _policy(other)
    # Borel 2 resets its live tables. Apply identical next gradients to test optimizer replay.
    for name in (["actor_optimizer", "critic_optimizer"] if gen == 2 else ["optimizer"]):
        opts = [getattr(t, name) for t in (trainer, other)]
        for opt in opts:
            for group in opt.param_groups:
                for p in group["params"]:
                    p.grad = torch.full_like(p, 0.001)
            opt.step()
        assert fingerprint(opts[0].state_dict()) == fingerprint(opts[1].state_dict())
    assert _policy(trainer) == _policy(other)
    assert fingerprint(trainer.critic.state_dict()) == fingerprint(other.critic.state_dict())


@pytest.mark.parametrize("gen", [2, 3])
def test_replay_is_bounded_and_cold_on_resume(tmp_path, gen):
    trial = _make(gen, tmp_path / "replay", critic_replay_updates=2)
    control = _make(gen, tmp_path / "control")
    for i in range(2):
        trial.update()
        control.update()
        assert _policy(trial) == _policy(control)
    assert _critic_steps(trial) == _critic_steps(control) + 1
    oldest = trial.critic_history[0]
    trial.update()
    assert len(trial.critic_history) == 2 and trial.critic_history[0] is not oldest
    assert [str(x.dtype) for x in oldest if x is not None] == ["uint8", "uint8", "float32"]
    path = tmp_path / "checkpoint.pt"
    trial.save(path)
    other = (HistoryTrainer(small_trainer(), tmp_path / "resume", resume=path)
             if gen == 2 else Trainer.resume(path))
    assert not other.critic_history


def _worker(rank: int, root: Path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2)
    try:
        for optimizer in ("adam", "muon"):
            results = []
            for epochs in (1, 3):
                cfg = small_trainer(optimizer=optimizer, actor_epochs=1, critic_epochs=epochs,
                                    ddp_global_minibatch=True, minibatch_matches=8)
                t = HistoryDDPTrainer(cfg, root / f"{optimizer}-{epochs}-{rank}", rank=rank, world_size=2)
                t.update()
                t.check_synchronized()
                bits = fingerprint(t.parameters_all())
                gathered = [None, None]
                dist.all_gather_object(gathered, bits)
                assert gathered[0] == gathered[1]
                results.append((_policy(t), _critic_steps(t)))
            assert results[0][0] == results[1][0]
            assert results[1][1] == 3 * results[0][1] > 0
    finally:
        dist.destroy_process_group()


def test_two_rank_muon_and_adam(tmp_path):
    mp.spawn(_worker, (tmp_path,), nprocs=2)


def test_both_configs_keep_legacy_records_and_validate():
    from train.history_config import HistoryPPOConfig, config_dict

    for config in (HistoryPPOConfig, TrainConfig):
        record = config_dict(config())
        assert not {"optimizer", "actor_epochs", "critic_epochs", "paired_branch_points",
                    "critic_replay_updates", "muon_lr"} & record.keys()
        for kwargs in (dict(optimizer="other"), dict(muon_lr=-1), dict(muon_ns_steps=0),
                       dict(muon_momentum=1), dict(critic_epochs=-1), dict(actor_epochs=-2),
                       dict(critic_replay_updates=-1), dict(paired_branch_points=-1)):
            with pytest.raises(ValueError):
                config(**kwargs)


def test_speed_receipt(tmp_path):
    import json
    from bench.speed_ab_suite import main

    output = tmp_path / "arms"
    main(["--model", "borel2", "--output", str(output), "--warmup", "0",
          "--updates", "1", "--arms", "a1c2"])
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["action_set"] == "full_face_multisets_v2"
    base, trial = receipt["arms"]
    assert trial["config"]["seed"] == base["config"]["seed"]
    assert base["architecture"] == trial["architecture"]
    for row in (base, trial):
        assert row["samples_per_hour"] > 0 and row["vram_peak_bytes"] == 0
        assert all(row[k] is not None for k in ("actor_grad_norm", "critic_grad_norm",
                                                "approx_kl", "explained_variance"))
