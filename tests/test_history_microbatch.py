"""Tests for learner match microbatching (gradient accumulation via --microbatch-matches)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from train.history_config import HistoryPPOConfig, RESUME_OVERRIDES, build_parser, parse_resume_overrides
from train.history_ppo import HistoryTrainer
from tests.helpers import DEVICES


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
    with pytest.raises(ValueError, match="microbatch_adaptive"):
        _base_config(microbatch_adaptive=True)
    assert parse_resume_overrides(["microbatch_adaptive=true"]) == {"microbatch_adaptive": True}
    assert parse_resume_overrides(["microbatch_candidates=16000"]) == {"microbatch_candidates": 16000}
    with pytest.raises(ValueError, match="microbatch_candidates"):
        _base_config(microbatch_candidates=-1)
    with pytest.raises(ValueError, match="balance_candidates"):
        _base_config(balance_candidates=True)
    with pytest.raises(ValueError, match="balance_candidates"):
        _base_config(balance_candidates=True, microbatch_candidates=500, microbatch_matches=1)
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
    # Unequal candidate counts. Even a single over-budget match stays intact.
    parts = list(groups.values())[:5]
    counts = trainer.buffer.compact()["cand_count"]
    budget = int(counts[parts[0]].sum() + counts[parts[1]].sum())
    packed = trainer.buffer.match_chunks(rows, 0, budget)
    assert np.array_equal(packed[0], np.concatenate(parts[:2]))
    assert np.array_equal(np.concatenate(packed), rows)
    for chunk in packed:
        assert counts[chunk].sum() <= budget or len(trainer.buffer._group_rows(chunk)[0]) == 1
    small = trainer.buffer.match_chunks(rows, 2, 1)
    assert len(small) == len(parts)
    assert all(np.array_equal(a, b) for a, b in zip(small, parts))
    assert trainer.buffer.match_chunks(rows, 5, int(counts[rows].sum()))[0] is rows
    assert len(trainer.buffer.match_chunks(rows[:0], 0, budget)) == 1
    assert len(trainer.buffer.match_chunks(rows, 2, int(counts[rows].sum()))) == 3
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("limit", [dict(microbatch_matches=2), dict(microbatch_candidates=1)])
def test_microbatch_matches_single_process_gradients(tmp_path, device, limit):
    """Row-mean losses (PPO + response + outcome + lead) give the same gradients and step."""
    ref_cfg = _base_config(num_envs=8, steps_per_update=80, minibatch_matches=4, microbatch_matches=0)
    ref = HistoryTrainer(ref_cfg, tmp_path / "ref", device=device)
    ref.collect()
    ref.learn_summary()
    groups = ref.buffer.match_groups()
    assert len(groups) >= 4
    rows = np.concatenate([groups[k] for k in list(groups)[:4]])

    acc_cfg = _base_config(num_envs=8, steps_per_update=80, minibatch_matches=4, **limit)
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
    assert ref.microbatches == 1
    assert acc.microbatches > 1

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
        resume_overrides=parse_resume_overrides([
            "num_envs=4", "minibatch_matches=2", "microbatch_matches=0",
            "microbatch_candidates=600", "balance_candidates=true"]),
    )
    assert t3.config.microbatch_matches == 0 and t3.config.balance_candidates
    t3.run()
    restored = HistoryTrainer(_base_config(updates=4), tmp_path / "run", resume=ckpt)
    assert restored.config.balance_candidates and restored.config.microbatch_candidates == 600


def test_balance_candidates_swaps_only_when_needed():
    from train.history_rollout import balance_full_batches
    cfg = _base_config(microbatch_matches=0, balance_candidates=True, microbatch_candidates=18)
    assert not _base_config().balance_candidates
    assert parse_resume_overrides(["balance_candidates=true"]) == {"balance_candidates": True}
    with pytest.raises(ValueError, match="balance_candidates"):
        _base_config(balance_candidates=True)
    costs = np.array([9, 9, 7, 1, 1, 1, 6, 6, 6, 50])
    order = np.arange(len(costs))
    balance_full_batches(order, costs, 3, 25)
    np.testing.assert_array_equal(order, np.arange(len(costs)))
    balance_full_batches(order, costs, 3, cfg.microbatch_candidates)
    assert max(costs[order[:9]].reshape(-1, 3).sum(1)) <= cfg.microbatch_candidates
    assert order[-1] == 9 and sorted(order) == list(range(10))
    assert np.count_nonzero(order != np.arange(len(costs))) == 2
    # An irreducibly large match still belongs to this epoch.
    balance_full_batches(order, costs, 3, 1)
    assert order[-1] == 9 and sorted(order) == list(range(10))


def test_candidate_balance_preserves_random_tail_and_complete_matches(monkeypatch):
    from train.history_rollout import SequenceRolloutBuffer, balance_full_batches
    rng = np.random.default_rng(713)
    for n in (1, 7, 8, 17, 42, 115):
        for size in (2, 4, 8):
            target = 24 * size
            costs = rng.integers(1, 50, n)
            buf = SequenceRolloutBuffer()
            groups = {(i, 0): np.array([2 * i, 2 * i + 1]) for i in range(n)}
            monkeypatch.setattr(buf, "match_groups", lambda: groups)
            monkeypatch.setattr(buf, "compact", lambda: {"cand_count": np.repeat(costs, 2)})
            a, b = np.random.default_rng(17), np.random.default_rng(17)
            old = list(buf.minibatches(size, a))
            new = list(buf.minibatches(size, b, balance_to=2 * target))
            assert a.bit_generator.state == b.bit_generator.state
            assert list(map(len, old)) == list(map(len, new))
            if n % size:
                np.testing.assert_array_equal(old[-1], new[-1])
            np.testing.assert_array_equal(np.sort(np.concatenate(new)), np.arange(2 * n))
            for batch in new:
                np.testing.assert_array_equal(batch[1::2], batch[::2] + 1)
                assert not (batch[::2] % 2).any()
            def loads(batches):
                return [costs[v[::2] // 2].sum() for v in batches]

            assert sum(x > target for x in loads(new)) <= sum(x > target for x in loads(old))
            assert max(loads(new)) <= max(loads(old))
            assert buf.candidate_swaps <= n // size
            if not any(x > target for x in loads(old)):
                assert buf.candidate_swaps == 0
                np.testing.assert_array_equal(np.concatenate(old), np.concatenate(new))

    costs = np.array([10, 15, 1, 4])
    order = np.arange(4)
    assert balance_full_batches(order, costs, 2, 20) == 1
    assert max(costs[order].reshape(2, 2).sum(1)) <= 20

    # No feasible exchange if the receiving batch would itself exceed the target.
    order = np.arange(4)
    assert not balance_full_batches(order, np.array([40, 41, 9, 10]), 2, 20)
    np.testing.assert_array_equal(order, np.arange(4))


@pytest.mark.parametrize("summary", [False, True])
def test_adaptive_preserves_full_minibatch_auxiliary_gradients(tmp_path, summary):
    from dataclasses import replace

    cfg = _base_config(steps_per_update=80, aux_heads="next,belief,outcome,lead,rank_count,can_beat",
                       round_summary_tokens=4 if summary else 0)
    t = HistoryTrainer(cfg, tmp_path)
    t.collect()
    t.learn_summary()
    rows = np.concatenate(list(t.buffer.match_groups().values())[:4])
    counts = t.buffer.compact()["cand_count"]
    params = [*t.actor.parameters(), *t.critic.parameters()]
    ref = t.backward_minibatch(rows)
    grads = [p.grad.clone() if p.grad is not None else None for p in params]
    for p in params:
        p.grad = None
    budget = int(counts[rows].sum() // 8)
    t.config = replace(cfg, microbatch_adaptive=True, microbatch_candidates=budget,
                       microbatch_matches=8)
    chunks = t._chunks(rows)
    assert len(chunks) > 4
    assert np.array_equal(np.concatenate(chunks), rows)
    assert all(counts[c].sum() <= budget or len(c) == 1 for c in chunks)
    actual = t.backward_minibatch(rows)
    for key in ("policy_loss", "value_loss", "aux_loss", "response_loss", "next_loss",
                "belief_loss", "rank_count_loss", "can_beat_loss", "lead_loss"):
        torch.testing.assert_close(actual[key], ref[key], atol=1e-5, rtol=1e-5, msg=key)
    for p, grad in zip(params, grads, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=1e-4, rtol=1e-4)
    t.config = replace(t.config, microbatch_candidates=int(counts[rows].sum()))
    assert t._chunks(rows)[0] is rows
