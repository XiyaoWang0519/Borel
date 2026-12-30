"""Focused CPU contracts for Borel 3 deployable search and belief weighting."""
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys
from textwrap import dedent

import gd
import numpy as np
import pytest
import torch

from eval.borel3 import Borel3Policy
from eval.borel3_search import (Borel3SearchBundle, Borel3SearchConfig, Borel3SearchPolicy,
                                allocation_to_card_weights, export_deploy_bundle,
                                load_borel3_search_bundle,
                                verify_borel3_hidden_hand_invariance)
from eval.duplicate import generate_deals, play_duplicate, summarize_duplicates
from train import ckpt
from train.borel3.auxiliary import AllocationHead
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, decision_inputs, make_engine
from train.borel3.ppo import Trainer, TrainConfig

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16, feedback=True)


def bundle_from_trainer(trainer: Trainer) -> Borel3SearchBundle:
    return Borel3SearchBundle(
        actor=trainer.actor,
        critic=trainer.critic,
        allocation=trainer.aux["allocation"] if "allocation" in trainer.aux else None,
        rank_count=trainer.aux["rank_count"] if "rank_count" in trainer.aux else None,
        model_config=trainer.actor.config,
    )


@pytest.fixture(scope="module")
def tiny_trainer():
    state = torch.get_rng_state()
    try:
        trainer = Trainer(SMALL, TrainConfig(seed=17))
    finally:
        torch.set_rng_state(state)
    return trainer


@pytest.fixture(scope="module")
def tiny_bundle(tiny_trainer):
    return bundle_from_trainer(tiny_trainer)


def midgame(seed: int = 123, moves: int = 6, match: int = 0):
    engine = make_engine()
    table = Table.new(engine, seed, match=match)
    rng = random.Random(seed)
    for _ in range(moves):
        legal = table.pending(engine)
        if not legal:
            break
        table.play(engine, legal[rng.randrange(len(legal))])
    legal = table.pending(engine)
    assert legal and len(legal) >= 2
    return engine, table, legal


def assert_state_dict_equal(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(left[key], right[key]), key


def test_export_and_load_deploy_bundle_round_trip(tmp_path, tiny_trainer):
    full = tmp_path / "full.pt"
    tiny_trainer.save(full)
    deploy = export_deploy_bundle(full, tmp_path / "deploy.pt")
    assert isinstance(deploy, Path) and deploy.exists()

    raw = ckpt.load_cpu(deploy)
    assert raw["deploy_bundle"] is True
    for key in ("stage", "token_schema", "init", "teacher", "run_identity", "lineage",
                "model_config", "progress", "model", "critic", "auxiliary"):
        assert key in raw
    for key in ("optimizer", "tables", "rng", "config"):
        assert key not in raw
    assert not any(name.startswith("future.") for name in raw["auxiliary"])
    assert any(name.startswith("allocation.") for name in raw["auxiliary"])
    assert any(name.startswith("rank_count.") for name in raw["auxiliary"])

    from_full = load_borel3_search_bundle(full)
    from_deploy = load_borel3_search_bundle(deploy)
    for loaded in (from_full, from_deploy):
        assert loaded.model_config == SMALL
        assert not loaded.actor.training
        assert not loaded.critic.training
        assert loaded.allocation is not None and not loaded.allocation.training
        assert loaded.rank_count is not None and not loaded.rank_count.training
        assert_state_dict_equal(loaded.actor.state_dict(), tiny_trainer.actor.state_dict())
        assert_state_dict_equal(loaded.critic.state_dict(), tiny_trainer.critic.state_dict())
        assert_state_dict_equal(loaded.allocation.state_dict(),
                                tiny_trainer.aux["allocation"].state_dict())
        assert_state_dict_equal(loaded.rank_count.state_dict(),
                                tiny_trainer.aux["rank_count"].state_dict())
    assert_state_dict_equal(from_full.actor.state_dict(), from_deploy.actor.state_dict())
    assert_state_dict_equal(from_full.critic.state_dict(), from_deploy.critic.state_dict())

    # Deploy bundles must reject mismatched engine digests just like full checkpoints.
    stale = tmp_path / "stale_deploy.pt"
    bad_raw = ckpt.load_cpu(deploy)
    bad_raw["run_identity"] = {**bad_raw["run_identity"], "engine_digest": "0" * 12}
    ckpt.save_checkpoint(stale, bad_raw)
    with pytest.raises(ValueError, match="engine digest mismatch"):
        load_borel3_search_bundle(stale)


def test_combined_train_screening_critic_distill_and_deploy_search(tmp_path):
    cfg = TrainConfig(
        seed=29, tables=2, epochs=1, depth=0, branch_points=2,
        plan_branches=True, prioritize_endgame=True,
        critic_distill_coef=0.1, critic_distill_points=4, critic_distill_deep_only=True,
        fast=True, fast_learner=True, early_exit=True, batch_branches=True,
    )
    trainer = Trainer(SMALL, cfg)
    metrics = trainer.update()
    assert np.isfinite(metrics["policy"]) and np.isfinite(metrics["critic_distill"])
    full = tmp_path / "combined.pt"
    trainer.save(full)
    deploy = export_deploy_bundle(full, tmp_path / "combined_deploy.pt")
    bundle = load_borel3_search_bundle(deploy)
    audit = verify_borel3_hidden_hand_invariance(
        bundle,
        Borel3SearchConfig(depth=4, max_worlds=2, top_actions=2,
                           sampler="allocation_rank", trigger="all"),
        deals=1, checks=2, seed=20261230,
    )
    assert audit["mismatches"] == 0 and audit["max_score_diff"] == 0.0


def test_export_load_without_rank_count_head(tmp_path):
    state = torch.get_rng_state()
    try:
        trainer = Trainer(SMALL, TrainConfig(seed=5, rank_count_coef=0.0))
    finally:
        torch.set_rng_state(state)
    assert "rank_count" not in trainer.aux
    full = tmp_path / "full.pt"
    trainer.save(full)
    deploy = export_deploy_bundle(full, tmp_path / "deploy.pt")
    raw = ckpt.load_cpu(deploy)
    assert not any(name.startswith("rank_count.") for name in raw["auxiliary"])
    for path in (full, deploy):
        loaded = load_borel3_search_bundle(path)
        assert loaded.allocation is not None
        assert loaded.rank_count is None
        assert_state_dict_equal(loaded.allocation.state_dict(),
                                trainer.aux["allocation"].state_dict())


def test_allocation_to_card_weights_layout_and_determinize_weighted():
    floor = 0.05
    obs = torch.zeros(1849)
    active = torch.zeros(54, dtype=torch.bool)
    logits = torch.zeros(54, 9)
    # Face 5: one unseen copy, strongly assigned to the next seat.
    obs[108 + 5] = 1.0
    active[5] = True
    logits[5] = -torch.inf
    logits[5, 0] = 0.0  # (1, 0, 0)
    # Face 7: two unseen copies, strongly split next + partner.
    obs[108 + 7] = 1.0
    obs[108 + 54 + 7] = 1.0
    active[7] = True
    logits[7] = -torch.inf
    logits[7, 6] = 0.0  # (1, 1, 0)
    weights = allocation_to_card_weights(logits, active, obs, belief_floor=floor)
    assert len(weights) == 3 * 54
    assert all(np.isfinite(w) and w > 0.0 for w in weights)
    for face in range(54):
        total = sum(weights[seat * 54 + face] for seat in range(3))
        assert abs(total - 1.0) < 1e-6
    next_5, partner_5, prev_5 = (weights[seat * 54 + 5] for seat in range(3))
    assert next_5 == pytest.approx((1.0 - floor) + floor / 3.0, abs=1e-6)
    assert partner_5 == pytest.approx(floor / 3.0, abs=1e-6)
    assert prev_5 == pytest.approx(floor / 3.0, abs=1e-6)
    next_7, partner_7, prev_7 = (weights[seat * 54 + 7] for seat in range(3))
    assert next_7 == pytest.approx(0.5 * (1.0 - floor) + floor / 3.0, abs=1e-6)
    assert partner_7 == pytest.approx(next_7, abs=1e-6)
    assert prev_7 == pytest.approx(floor / 3.0, abs=1e-6)
    for face in range(54):
        if face in (5, 7):
            continue
        for seat in range(3):
            assert weights[seat * 54 + face] == pytest.approx(1.0 / 3.0, abs=1e-7)
    assert allocation_to_card_weights(logits[None], active[None], obs[None],
                                      belief_floor=floor) == weights

    # Face 8: two unseen copies, one already publicly known at partner (rel seat 2).
    # Allocation (1, 1, 0) puts the single remaining free copy at next (rel seat 1).
    obs_known = obs.clone()
    active_known = active.clone()
    logits_known = logits.clone()
    obs_known[108 + 8] = 1.0
    obs_known[108 + 54 + 8] = 1.0
    obs_known[1687 + 1 * 54 + 8] = 1.0  # partner holds 1 known copy
    active_known[8] = True
    logits_known[8] = -torch.inf
    logits_known[8, 6] = 0.0  # (1, 1, 0)
    w_known = allocation_to_card_weights(logits_known, active_known, obs_known, belief_floor=floor)
    assert w_known[0 * 54 + 8] == pytest.approx((1.0 - floor) + floor / 3.0, abs=1e-6)
    assert w_known[1 * 54 + 8] == pytest.approx(floor / 3.0, abs=1e-6)
    assert w_known[2 * 54 + 8] == pytest.approx(floor / 3.0, abs=1e-6)

    engine, table, legal = midgame(seed=25)
    actor = Borel3Actor(SMALL)
    inputs = decision_inputs(engine, [table], [legal], "cpu")
    with torch.no_grad():
        exit_ = actor(inputs, depth=1)
        head = AllocationHead(SMALL)
        alloc_logits, active_mask = head(exit_.board, inputs.obs)
    real = allocation_to_card_weights(alloc_logits[0], active_mask[0], inputs.obs[0],
                                      belief_floor=floor)
    assert len(real) == 3 * 54
    assert all(np.isfinite(w) and w >= floor / 3.0 - 1e-7 for w in real)
    seat = int(table.state.to_move)
    for seed in range(4):
        world = table.state.determinize_weighted(seat, seed, real, conditional=True)
        np.testing.assert_array_equal(world.observation(seat),
                                      table.state.observation(seat))
        assert list(world.hand(seat)) == list(table.state.hand(seat))
        assert [world.hand_size(s) for s in range(4)] == \
            [table.state.hand_size(s) for s in range(4)]


@pytest.mark.parametrize("sampler", ["uniform", "conditional", "allocation_rank"])
def test_hidden_hand_invariance_all_samplers(tiny_bundle, sampler):
    cfg = Borel3SearchConfig(depth=1, max_worlds=2, top_actions=2, sampler=sampler,
                             belief_floor=0.05, rank_weight=0.25, trigger="all")
    result = verify_borel3_hidden_hand_invariance(
        tiny_bundle, cfg, deals=2, checks=2, seed=20261230)
    assert result["mismatches"] == 0
    assert result["max_score_diff"] == 0.0
    assert result["checked_states"] == 2
    assert result["triggered_states"] == 2


@pytest.mark.parametrize("depth", [1, 4])
def test_search_policy_smoke_duplicate_eval(tiny_trainer, depth):
    bundle = bundle_from_trainer(tiny_trainer)
    cfg = Borel3SearchConfig(depth=depth, max_worlds=1, top_actions=2,
                             sampler="allocation_rank", trigger="all")
    search = Borel3SearchPolicy(bundle, cfg)
    greedy = Borel3Policy(bundle.actor, depth)
    hands = generate_deals(2, seed=20261230)
    scores = [play_duplicate(deal, search, greedy, seed=20261230 + index)
              for index, deal in enumerate(hands)]
    assert all(isinstance(score.levels_per_round, float) for score in scores)
    assert search.calls > 0 and search.triggered > 0
    summary = summarize_duplicates(scores, seed=20261230)
    assert summary["deals"] == 2 and len(summary["pair_scores"]) == 2


def test_search_policy_one_actor_forward_and_trigger_gate(tiny_bundle, monkeypatch):
    engine, table, legal = midgame(seed=77, moves=4)
    cfg = Borel3SearchConfig(depth=4, max_worlds=2, top_actions=2,
                             sampler="allocation_rank", trigger="all")
    policy = Borel3SearchPolicy(tiny_bundle, cfg)
    policy.start_match()
    policy.stream.extend_tokens(*table.stream.arrays())
    calls = []
    original = policy.actor.exits

    def counted(inputs, depths, **kwargs):
        calls.append(depths)
        return original(inputs, depths, **kwargs)

    monkeypatch.setattr(policy.actor, "exits", counted)
    choice, info = policy.select_with_info(engine, table.state, legal, random.Random(123))
    assert calls == [(4,)]
    assert info["triggered"] is True
    assert info["candidates"][0] == info["baseline"]
    assert len(info["candidates"]) == len(info["scores"]) == len(info["means"]) == 2
    assert len(info["world_weights"]) == 2
    assert abs(sum(info["world_weights"]) - 1.0) < 1e-12
    assert min(info["world_weights"]) >= 0.0
    assert choice == info["chosen"] == info["candidates"][int(np.argmax(info["scores"]))]
    assert policy.triggered == 1

    early_cfg = replace(cfg, trigger="unsure", confidence_threshold=1e-12)
    early = Borel3SearchPolicy(tiny_bundle, early_cfg)
    early.start_match()
    early.stream.extend_tokens(*table.stream.arrays())
    early_choice, early_info = early.select_with_info(
        engine, table.state, legal, random.Random(123))
    assert calls == [(4,), (4,)]
    assert early_info["triggered"] is False and early_info["worlds"] == 0
    assert early_choice == early_info["baseline"]
    assert early.triggered == 0


def test_search_does_not_import_legacy_trainers():
    script = dedent("""
        import random
        import sys

        sys.path[:0] = sys.argv[1:]

        import torch
        from eval.borel3_search import (Borel3SearchBundle, Borel3SearchConfig,
                                        Borel3SearchPolicy)
        from train.borel3.auxiliary import AllocationHead, RankCountHead
        from train.borel3.model import Borel3Actor, Borel3Config
        from train.borel3.play import Table, make_engine
        from train.common.critic import HistoryCritic
        from train.history_critic import RECOMMENDED_RANK_CRITIC
        from train.history_policy_config import HistoryPolicyConfig

        torch.set_num_threads(1)
        model = Borel3Config(width=32, head_dim=16, move_width=16, feedback=True)
        with torch.random.fork_rng(devices=[]):
            actor = Borel3Actor(model)
            critic = HistoryCritic(HistoryPolicyConfig(
                critic_seat_identity=True, **RECOMMENDED_RANK_CRITIC))
            allocation = AllocationHead(model)
            rank_count = RankCountHead(model)
        bundle = Borel3SearchBundle(actor, critic, allocation, rank_count, model)
        engine = make_engine()
        table = Table.new(engine, 123)
        actions = table.pending(engine)
        policy = Borel3SearchPolicy(bundle, Borel3SearchConfig(
            depth=1, max_worlds=1, top_actions=2, trigger="all"))
        policy.start_match()
        choice = policy.select(engine, table.state, actions, random.Random(123))
        assert 0 <= choice < len(actions)
        assert policy.triggered >= 1
        legacy = {"train.history_model", "train.history_ppo", "train.history_rollout",
                  "train.history_snapshot_batch", "train.history_inference"}
        assert not legacy.intersection(sys.modules), sorted(legacy.intersection(sys.modules))
    """)
    root = Path(__file__).resolve().parents[1]
    engine_path = Path(gd.__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(engine_path), str(root)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
