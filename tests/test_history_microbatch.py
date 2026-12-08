"""Tests for learner match microbatching (gradient accumulation via --microbatch-matches)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from train.history_config import HistoryPPOConfig, RESUME_OVERRIDES, build_parser, parse_resume_overrides
from train.history_ppo import HistoryTrainer


def _base_config(**extra) -> HistoryPPOConfig:
    cfg = dict(
        width=32, layers=1, heads=4, max_rounds=4,
        private_decoder_layers=1, private_query_slots=2,
        private_hidden=32, private_layers=1, trunk_hidden=32,
        action_width=32, fusion_width=32, critic_width=32, critic_layers=2,
        negative_slope=0.01, hidden_norm=True, candidate_afterstate=True,
        critic_seat_identity=True,
        num_envs=8, steps_per_update=64, minibatch_matches=4, epochs=1,
        num_threads=1, torch_threads=1, seed=41, updates=1,
        snapshot_updates=0,
        response_mode="auxiliary", response_coef=0.1,
        aux_heads="outcome,lead", aux_coef=0.1,
    )
    cfg.update(extra)
    return HistoryPPOConfig(**cfg)


def test_microbatch_config_and_resume_override():
    assert "microbatch_matches" in RESUME_OVERRIDES
    assert parse_resume_overrides(["microbatch_matches=8"]) == {"microbatch_matches": 8}
    assert parse_resume_overrides(["microbatch_matches=0"]) == {"microbatch_matches": 0}
    args = build_parser().parse_args(["--output", "/tmp/x", "--microbatch-matches", "8"])
    assert args.microbatch_matches == 8
    with pytest.raises(ValueError, match="microbatch_matches"):
        _base_config(microbatch_matches=-1)


def test_match_chunks_partition_whole_matches(tmp_path):
    trainer = HistoryTrainer(_base_config(num_envs=6, steps_per_update=80, minibatch_matches=6), tmp_path)
    trainer.collect()
    samples = trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    assert samples > 0
    groups = trainer.buffer.match_groups()
    assert len(groups) >= 4
    rows = np.concatenate(list(groups.values())[:5])
    chunks = trainer.buffer.match_chunks(rows, 2)
    assert len(chunks) == 3
    assert np.array_equal(np.sort(np.concatenate(chunks)), np.sort(rows))
    # Whole matches: no chunk shares a (env, match) key with another chunk.
    seen: set[tuple[int, ...]] = set()
    for chunk in chunks:
        keys, _ = trainer.buffer._group_rows(chunk)
        assert len(keys) <= 2
        assert seen.isdisjoint(keys)
        seen.update(keys)
    # Disabled or chunk >= matches returns the original array untouched.
    assert len(trainer.buffer.match_chunks(rows, 0)) == 1
    assert len(trainer.buffer.match_chunks(rows, 10)) == 1


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_microbatch_matches_single_process_gradients(tmp_path, device):
    """Row-mean losses (PPO + response + outcome + lead) give the same gradients and step."""
    ref_cfg = _base_config(num_envs=8, steps_per_update=80, minibatch_matches=4, microbatch_matches=0)
    ref = HistoryTrainer(ref_cfg, tmp_path / "ref", device=device)
    ref.collect()
    ref.learn_summary()
    groups = ref.buffer.match_groups()
    assert len(groups) >= 4
    rows = np.concatenate([groups[k] for k in list(groups)[:4]])

    acc_cfg = _base_config(num_envs=8, steps_per_update=80, minibatch_matches=4, microbatch_matches=2)
    acc = HistoryTrainer(acc_cfg, tmp_path / "acc", device=device)
    acc.actor.load_state_dict(copy.deepcopy(ref.actor.state_dict()))
    acc.critic.load_state_dict(copy.deepcopy(ref.critic.state_dict()))
    acc.buffer = ref.buffer
    acc.store = ref.store

    ref.actor_optimizer.zero_grad(set_to_none=True)
    ref.critic_optimizer.zero_grad(set_to_none=True)
    ref_terms = ref.backward_minibatch(rows)

    acc.actor_optimizer.zero_grad(set_to_none=True)
    acc.critic_optimizer.zero_grad(set_to_none=True)
    acc_terms = acc.backward_minibatch(rows)

    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "response_loss",
                "outcome_loss", "lead_loss"):
        assert torch.allclose(ref_terms[key].detach(), acc_terms[key].detach(), atol=1e-5, rtol=1e-4), key

    for (name, p_ref), (_, p_acc) in zip(ref.actor.named_parameters(), acc.actor.named_parameters()):
        if p_ref.grad is None:
            assert p_acc.grad is None, name
        else:
            assert torch.allclose(p_ref.grad, p_acc.grad, atol=1e-4, rtol=1e-4), name
    for (name, p_ref), (_, p_acc) in zip(ref.critic.named_parameters(), acc.critic.named_parameters()):
        assert torch.allclose(p_ref.grad, p_acc.grad, atol=1e-4, rtol=1e-4), name


def test_resume_set_toggles_microbatch_matches(tmp_path):
    cfg = _base_config(num_envs=4, steps_per_update=64, minibatch_matches=4,
                       microbatch_matches=0, updates=1, aux_heads="next,belief,outcome,lead")
    t1 = HistoryTrainer(cfg, tmp_path / "run")
    t1.run()
    ckpt = tmp_path / "run" / "latest.pt"

    # Resume enabling microbatch_matches=2 (as on a 1-GPU slice), then back to 0 (2-GPU slice).
    t2 = HistoryTrainer(
        _base_config(updates=2), tmp_path / "run", resume=ckpt,
        resume_overrides=parse_resume_overrides(["num_envs=6", "minibatch_matches=4", "microbatch_matches=2"]),
    )
    assert t2.config.microbatch_matches == 2
    t2.run()
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["config"]["microbatch_matches"] == 2
    assert any("microbatch_matches" in rec["changes"] for rec in saved["config_changes"])

    t3 = HistoryTrainer(
        _base_config(updates=3), tmp_path / "run", resume=ckpt,
        resume_overrides=parse_resume_overrides(["num_envs=4", "minibatch_matches=2", "microbatch_matches=0"]),
    )
    assert t3.config.microbatch_matches == 0
    t3.run()
