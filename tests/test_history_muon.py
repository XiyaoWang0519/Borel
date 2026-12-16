"""Muon partition, checkpoint continuation, rank synchronization and calibration."""
from dataclasses import asdict
import os
import socket
from types import SimpleNamespace

import gd
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers import assert_bits, small_trainer, tiny_actor, torch_mode
from tests.test_history_gradients import assert_exact
from train.history_config import HistoryPPOConfig, parse_resume_overrides
from train.history_ddp import HistoryDDPTrainer
from train.history_ppo import HistoryTrainer
from train.muon import orthogonalize, split_actor_parameters


def test_parameter_partition():
    actor = tiny_actor(private_hidden=32, trunk_hidden=64, private_decoder_layers=1, private_query_slots=4,
                       round_summary_tokens=4, private_rank_layers=1, private_rank_width=16,
                       private_rank_heads=4, candidate_router_rounds=1,
                       candidate_router_width=16, candidate_rank_readout=True,
                       response_mode="auxiliary", aux_heads="next,belief,outcome,lead")
    muon, adam = split_actor_parameters(actor)
    assert set(muon).isdisjoint(adam)
    assert set(muon + adam) == set(actor.parameters())
    assert all(p.ndim == 2 for p in muon)
    named = dict(actor.named_parameters())
    for name in ("stream.layers.0.self_attn.in_proj_weight",
                 "stream.layers.0.linear1.weight", "private_decoder.layers.0.q_proj.weight",
                 "rank_encoder.out_proj.weight", "cand_rank_proj.weight",
                 "candidate_router.score_head.0.weight"):
        assert named[name] in set(muon), name
    for name in ("round_embedding.weight", "private_decoder.slot_embeddings",
                 "rank_encoder.seq_emb", "rank_encoder.power_emb.weight",
                 "candidate_router.g_b", "candidate_router.score_head.2.weight",
                 "next_head.1.weight", "belief_head.1.weight", "outcome_head.1.weight",
                 "lead_head.1.weight", "response_head.1.weight", "response_bridge.weight"):
        assert named[name] in set(adam), name


@pytest.mark.parametrize("shape", [(4, 9), (9, 4)])
def test_orthogonalization(shape):
    u = torch.randn(shape, generator=torch.Generator().manual_seed(17))
    x = orthogonalize(u)
    assert torch.equal(x, orthogonalize(u))
    assert torch.equal(orthogonalize(torch.zeros_like(u)), torch.zeros_like(u))
    assert x.shape == u.shape and x.dtype == torch.float32
    # The quintic iteration approximately equalizes singular values, not exactly.
    s = torch.linalg.svdvals(x)
    assert (s.max() / s.min()) < 2
    assert (s.max() / s.min()) < (torch.linalg.cond(u))


def test_config_and_disabled_checkpoint(tmp_path):
    cfg = small_trainer()
    assert cfg.record() == {k: v for k, v in asdict(cfg).items()
                            if k not in ("muon_lr", "critic_calibration")}
    assert HistoryPPOConfig.from_payload(cfg.record()) == cfg
    with pytest.raises(ValueError, match="muon_lr"):
        HistoryPPOConfig(muon_lr=-0.1)
    with pytest.raises(ValueError, match="ordinary Adam"):
        HistoryPPOConfig(muon_lr=0.002, fused_adam=True)
    with pytest.raises(ValueError):
        parse_resume_overrides(["muon-lr=0.01"])
    trainer = HistoryTrainer(cfg, tmp_path)
    payload = trainer.payload()
    assert set(payload["optimizer"]) == {"actor", "critic"}
    assert "muon_lr" not in payload["config"]
    assert "critic_calibration" not in payload["config"]
    assert "muon_lr" not in payload["model_config"]


def test_checkpoint_continuation_bitwise(tmp_path):
    with torch_mode(threads=1, deterministic=True):
        cfg = small_trainer(muon_lr=0.002, snapshot_updates=0, steps_per_update=192)
        first = HistoryTrainer(cfg, tmp_path / "first")
        assert first.update()["minibatches"] > 0
        assert first.muon_optimizer.state
        path = first.save()
        with pytest.raises(ValueError, match="resume cannot change"):
            HistoryTrainer(cfg, tmp_path / "bad", resume=path,
                           resume_overrides={"muon_lr": 0.0})
        second = HistoryTrainer(small_trainer(), tmp_path / "resumed", resume=path)
        assert second.config.muon_lr == cfg.muon_lr
        # Resume discards partial games by design. Use identical subsequent
        # minibatch gradients to isolate exact optimizer-state continuation.
        for step in range(4):
            for a, b in zip([*first.actor.parameters(), *first.critic.parameters()],
                            [*second.actor.parameters(), *second.critic.parameters()]):
                assert_bits(a.detach(), b.detach())
            for name in first.optimizers:
                a = first.optimizers[name].state_dict()
                b = second.optimizers[name].state_dict()
                assert_exact(a, b)
                for index, entry in a["state"].items():
                    for key, value in entry.items():
                        assert_bits(value.reshape(-1), b["state"][index][key].reshape(-1))
            if step == 3:
                break
            generator = torch.Generator().manual_seed(step)
            for a, b in zip([*first.actor.parameters(), *first.critic.parameters()],
                            [*second.actor.parameters(), *second.critic.parameters()]):
                grad = torch.randn(a.shape, generator=generator)
                a.grad, b.grad = grad, grad.clone()
            for trainer in (first, second):
                for optimizer in trainer.optimizers.values():
                    optimizer.step()


def test_resume_extends_aux_heads(tmp_path):
    with torch_mode(threads=1):
        trainer = HistoryTrainer(
            small_trainer(muon_lr=0.002, steps_per_update=192, snapshot_updates=0),
            tmp_path / "base")
        trainer.update()
        resumed = HistoryTrainer(small_trainer(), tmp_path / "extended", resume=trainer.save(),
                                 resume_overrides={"aux_heads": "lead"})
        for name in trainer.optimizers:
            old = trainer.optimizers[name].state_dict()
            new = resumed.optimizers[name].state_dict()
            assert_exact(old["state"], new["state"])
            assert new["param_groups"][0]["params"][:len(old["param_groups"][0]["params"])] == (
                old["param_groups"][0]["params"])
        assert resumed.update()["minibatches"] > 0


def _rank_worker(rank, port, root):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        cfg = small_trainer(muon_lr=0.002, critic_calibration=True, steps_per_update=128,
                            torch_threads=1, snapshot_updates=0)
        trainer = HistoryDDPTrainer(cfg, os.path.join(root, str(rank)), rank=rank, world_size=2)
        for _ in range(3):
            line = trainer.update()
            trainer.check_synchronized()
            count = sum(b["count"] for b in line["critic_calibration"].values())
            assert count == line["global_update_samples"]
            assert line["minibatches"] > 0
        assert trainer.muon_optimizer.state
        for p in trainer.parameters_all():
            other = p.detach().clone()
            dist.broadcast(other, src=0)
            assert torch.equal(other, p)
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_rank_worker, args=(port, str(tmp_path)), nprocs=2, join=True)


def test_calibration_buckets():
    sizes = [27, 20, 19, 10, 9, 4, 3, 1, 20]
    obs = np.zeros((len(sizes), int(gd.OBS_DIM)), dtype=np.uint8)
    for row, size in zip(obs, sizes):
        row[int(gd.OBS_OWN_HAND):int(gd.OBS_OWN_HAND) + size] = 1
    data = dict(obs=obs, phase=np.full(len(sizes), int(gd.Phase.Play)))
    data["phase"][-1] = int(gd.Phase.Tribute)
    errors = np.array([1, -3, 2, 2, 0, -2, -1, 1, 100], np.float32)
    buffer = SimpleNamespace(compact=lambda: data, samples=np.arange(len(sizes)),
                             returns=np.zeros(len(sizes), np.float32))
    fake = SimpleNamespace(buffer=buffer)
    stats = HistoryTrainer.critic_calibration(fake, errors)
    assert stats == {
        "20-27": {"count": 2, "mse": 5.0, "signed_error": -1.0},
        "10-19": {"count": 2, "mse": 4.0, "signed_error": 2.0},
        "4-9": {"count": 2, "mse": 2.0, "signed_error": -1.0},
        "1-3": {"count": 2, "mse": 1.0, "signed_error": 0.0},
    }
    buffer.samples = np.array([], dtype=np.int64)
    assert all(b == {"count": 0, "mse": None, "signed_error": None}
               for b in HistoryTrainer.critic_calibration(fake, errors).values())
