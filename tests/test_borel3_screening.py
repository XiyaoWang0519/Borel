"""Public-information decision screening for Borel 3 branch probes."""
from dataclasses import replace
import math

import gd
import numpy as np
import pytest
import torch

from bench.state_fingerprint import fingerprint
from train import ckpt
from train.borel3 import rollout
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, make_engine
from train.borel3.ppo import Trainer, TrainConfig
from train.borel3.screening import (ENDGAME_MIN_CARDS, DecisionProfile,
                                    classify_decision, screening_key)

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16)


def play_positions(engine: gd.Engine, seed: int):
    """Yield (table, legal) at every play decision of one round."""
    table = Table.new(engine, seed)
    rng = np.random.default_rng(seed + 1000)
    while legal := table.pending(engine):
        yield table, legal
        table.play(engine, legal[int(rng.integers(len(legal)))])


def test_engine_public_fields_used_by_screening():
    engine = make_engine()
    table = Table.new(engine, 17)
    rng = np.random.default_rng(2)
    followed_opp = 0
    followed_mate = 0
    round0_opp = 0
    round0_mate = 0
    for rnd in range(2):
        holder = -1
        while legal := table.pending(engine):
            state = table.state
            assert state.phase == gd.Phase.Play
            # The pass action is always first and appears only when following.
            passes = [i for i, action in enumerate(legal) if action.is_pass]
            if state.top_is_open:
                assert passes == []
                holder = -1
            else:
                assert passes == [0]
            if len(legal) >= 2:
                logits = np.linspace(1.0, 0.0, len(legal), dtype=np.float32)
                profile = classify_decision(state, legal, logits)
                obs_profile = classify_decision(
                    state, legal, logits, obs=state.observation(int(state.to_move)))
                assert profile == obs_profile
                expected = ((not state.top_is_open) and holder >= 0
                            and holder % 2 != int(state.to_move) % 2)
                assert profile.is_follow_opp is expected
                if not state.top_is_open:
                    if expected:
                        followed_opp += 1
                        round0_opp += int(rnd == 0)
                    else:
                        followed_mate += 1
                        round0_mate += int(rnd == 0)
            pick = legal[int(rng.integers(len(legal)))]
            if not pick.is_pass:
                holder = int(state.to_move)
            table.play(engine, pick)
        result = engine.end_round(table.state)
        engine.begin_round(table.state)
        assert table.state.owner == result.next_owner
    # Trick holder works in round 0 (where state.owner == -1) as well as later
    # rounds, accurately distinguishing opponent-held vs partner-held tops.
    assert round0_opp > 0 and round0_mate > 0
    assert followed_opp > 0 and followed_mate > 0


def test_classify_decision_logits_drive_play_vs_pass_and_gap():
    engine = make_engine()
    first = True
    found = None
    for table, legal in play_positions(engine, 17):
        state = table.state
        if first:
            assert state.top_is_open
            assert not any(action.is_pass for action in legal)
            profile = classify_decision(state, legal, np.zeros(len(legal), np.float32))
            assert not profile.is_play_vs_pass and profile.gap == 0.0
            first = False
        if not state.top_is_open and len(legal) >= 3:
            found = state, legal
            break
    assert found is not None
    state, legal = found
    assert [i for i, action in enumerate(legal) if action.is_pass] == [0]
    # Pass and one play are the top two.
    logits = np.full(len(legal), -10.0, np.float32)
    logits[0] = 2.5
    logits[2] = 1.0
    profile = classify_decision(state, legal, logits)
    assert profile.is_play_vs_pass and profile.gap == 1.5
    # Two plays are the top two, even though pass is third.
    logits.fill(-10.0)
    logits[1] = 2.75
    logits[2] = 3.0
    logits[0] = 0.0
    profile = classify_decision(state, legal, logits)
    assert not profile.is_play_vs_pass and profile.gap == 0.25
    # The gap matches Root.gap's partition semantics exactly.
    second, best = np.partition(logits, -2)[-2:]
    assert profile.gap == float(best) - float(second)


def test_classify_decision_rejects_bad_inputs():
    engine = make_engine()
    table = Table.new(engine, 17)
    legal = table.pending(engine)
    assert len(legal) > 1
    with pytest.raises(ValueError, match="at least two"):
        classify_decision(table.state, legal[:1], np.zeros(1, np.float32))
    with pytest.raises(ValueError, match="one logit"):
        classify_decision(table.state, legal, np.zeros(len(legal) - 1, np.float32))


def test_classify_decision_is_public_only():
    engine = make_engine()
    rng = np.random.default_rng(123)
    checked = changed = mid = endgame = 0
    for seed in (17, 101):
        for table, legal in play_positions(engine, seed):
            state = table.state
            if len(legal) < 2:
                continue
            min_cards = min(state.hand_size(seat) for seat in range(4))
            if min_cards > 18:
                continue
            logits = rng.normal(size=len(legal)).astype(np.float32)
            profile = classify_decision(state, legal, logits)
            assert profile.min_cards == min_cards
            assert profile.is_endgame == (min_cards <= ENDGAME_MIN_CARDS)
            second, best = np.partition(logits, -2)[-2:]
            assert profile.gap == float(best) - float(second)
            order = np.argsort(-logits, kind="stable")[:2]
            assert profile.is_play_vs_pass == (
                bool(legal[int(order[0])].is_pass) != bool(legal[int(order[1])].is_pass))
            mover = int(state.to_move)
            public = (int(state.owner), mover, bool(state.top_is_open),
                      tuple(int(state.hand_size(seat)) for seat in range(4)))
            for redeal_seed in (1, 7, 99):
                redeal = state.determinize_uniform(mover, redeal_seed)
                redeal_legal = engine.legal_actions(redeal)
                assert [action.is_pass for action in redeal_legal] == [
                    action.is_pass for action in legal]
                assert (int(redeal.owner), int(redeal.to_move),
                        bool(redeal.top_is_open),
                        tuple(int(redeal.hand_size(seat)) for seat in range(4))) == public
                assert classify_decision(redeal, redeal_legal, logits) == profile
                if any(redeal.hand(seat) != state.hand(seat)
                       for seat in range(4) if seat != mover):
                    changed += 1
            checked += 1
            if profile.is_endgame:
                endgame += 1
            else:
                mid += 1
            if mid >= 4 and endgame >= 4:
                break
        if mid >= 4 and endgame >= 4:
            break
    assert checked >= 8 and mid >= 4 and endgame >= 4
    # The reshuffles really did move unseen cards.
    assert changed > 0


def test_screening_key_buckets_and_gap_tiebreak():
    buckets = [
        ((True, True, True), 0),
        ((True, True, False), 1),
        ((True, False, True), 2),
        ((True, False, False), 2),
        ((False, True, True), 2),
        ((False, True, False), 3),
        ((False, False, True), 4),
        ((False, False, False), 4),
    ]
    for (endgame, follow, play_vs_pass), bucket in buckets:
        profile = DecisionProfile(5 if endgame else 15, endgame, follow,
                                  play_vs_pass, 0.3)
        assert screening_key(profile) == (bucket, 0.3)
    profiles = [
        DecisionProfile(15, False, False, False, 0.01),
        DecisionProfile(5, True, True, True, 0.5),
        DecisionProfile(5, True, True, True, 0.1),
        DecisionProfile(5, True, True, False, 0.01),
        DecisionProfile(15, False, True, True, 0.05),
        DecisionProfile(5, True, False, False, 0.2),
        DecisionProfile(15, False, True, False, 0.001),
        DecisionProfile(15, False, False, False, 0.0),
    ]
    ordered = sorted(profiles, key=screening_key)
    assert [screening_key(profile) for profile in ordered] == [
        (0, 0.1), (0, 0.5), (1, 0.01), (2, 0.05),
        (2, 0.2), (3, 0.001), (4, 0.0), (4, 0.01)]


def synthetic_roots(engine: gd.Engine, profiles: dict[int, DecisionProfile]):
    roots = []
    for identifier, profile in profiles.items():
        record = Table.new(engine, identifier + 1, match=identifier).record()
        logits = np.array([2.0, 1.0, 0.5], np.float32)
        roots.append(rollout.Root(identifier, 0, record, logits, None,
                                  profile=profile))
    return roots


def test_prefer_disagreements_ranks_endgame_screening(monkeypatch):
    probes, hits = [], set()

    def compare(engine, actor, table, shallow, deep, **kwargs):
        assert (shallow, deep) == (1, 4)
        identifier = table.stream.match_id
        probes.append(identifier)
        return [], 0, int(identifier in hits)

    monkeypatch.setattr(rollout, "depth_choices", compare)
    engine = make_engine()
    seed, n = 32, 8
    order = list(range(n))
    np.random.default_rng(seed).shuffle(order)
    uniform_id = order[0]
    # The uniform slot itself is the highest-priority kind: it must stay in
    # place and never be probed or replaced.
    kinds = [
        DecisionProfile(5, True, True, True, 0.5),
        DecisionProfile(5, True, True, True, 0.1),
        DecisionProfile(5, True, True, False, 0.01),
        DecisionProfile(15, False, True, True, 0.05),
        DecisionProfile(5, True, False, False, 0.2),
        DecisionProfile(15, False, True, False, 0.001),
        DecisionProfile(15, False, False, False, 0.0),
    ]
    remaining = iter(kinds)
    profiles = {
        identifier: (DecisionProfile(5, True, True, True, 0.0)
                     if identifier == uniform_id else next(remaining))
        for identifier in range(n)
    }
    expected_order = sorted(
        (identifier for identifier in range(n) if identifier != uniform_id),
        key=lambda identifier: screening_key(profiles[identifier]))
    assert [screening_key(profiles[i])[0] for i in expected_order] == [
        0, 0, 1, 2, 2, 3, 4]

    # One hit among the ranked probes, plus an ordinary fallback.
    roots = synthetic_roots(engine, profiles)
    original = {root.row: root for root in roots}
    hits.add(expected_order[0])
    out = rollout._prefer_disagreements(
        engine, None, roots, 3, 2, np.random.default_rng(seed),
        prioritize_endgame=True)
    assert probes == expected_order
    assert uniform_id not in probes
    assert out[0] is original[uniform_id] and out[0].disagreement is None
    assert out[1] is original[expected_order[0]]
    assert out[1].disagreement == (0, 1)
    # A missed quota falls back to the original shuffled order, not priority.
    pool = [original[index] for index in order[1:]]
    fallback = next(root for root in pool
                    if root.row not in (uniform_id, expected_order[0]))
    assert out[2] is fallback and out[2].disagreement is None

    # No hits: uniform plus the first two roots of the shuffled order.
    probes.clear()
    hits.clear()
    roots = synthetic_roots(engine, profiles)
    out = rollout._prefer_disagreements(
        engine, None, roots, 3, 2, np.random.default_rng(seed),
        prioritize_endgame=True)
    assert probes == expected_order
    assert [root.row for root in out] == order[:3]

    # Missing profiles are rejected instead of silently changing the order.
    engine = make_engine()
    records = [Table.new(engine, i + 1, match=i).record() for i in range(3)]
    missing = [rollout.Root(i, 0, records[i], np.ones(2, np.float32), None)
               for i in range(3)]
    with pytest.raises(ValueError, match="decision profiles"):
        rollout._prefer_disagreements(
            engine, None, missing, 2, 1, np.random.default_rng(1),
            prioritize_endgame=True)


def test_prioritize_endgame_config_and_collect_validation():
    assert not TrainConfig().prioritize_endgame
    assert not TrainConfig(plan_branches=True).prioritize_endgame
    with pytest.raises(ValueError, match="--plan-branches"):
        TrainConfig(prioritize_endgame=True)
    engine = make_engine()
    table = Table.new(engine, 17)
    actor = Borel3Actor(SMALL)
    with pytest.raises(ValueError, match="requires planning branches"):
        rollout.collect(
            engine, actor, [table], version=0, depth=1,
            sampler=torch.Generator().manual_seed(1),
            rng=np.random.default_rng(1), branch_rng=np.random.default_rng(2),
            branch_points=1, branch_depth=1, finish_share=0.0,
            plan_branches=False, prioritize_endgame=True)


def test_collect_attaches_profiles_for_endgame_screening(monkeypatch):
    engine = make_engine()
    table = Table.new(engine, 101)
    rng = np.random.default_rng(70)
    while legal := table.pending(engine):
        if sum(len(table.state.hand(i)) for i in range(4)) <= 40:
            break
        table.play(engine, legal[int(rng.integers(len(legal)))])
    assert legal
    torch.manual_seed(1)
    actor = Borel3Actor(replace(SMALL, feedback=True))
    recorded = {}
    original = rollout._prefer_disagreements

    def spy(engine_, actor_, roots, *args, **kwargs):
        recorded["roots"] = list(roots)
        recorded["kwargs"] = kwargs
        return original(engine_, actor_, roots, *args, **kwargs)

    monkeypatch.setattr(rollout, "_prefer_disagreements", spy)
    copy = Table.restore(table.record())
    result = rollout.collect(
        engine, actor, [copy], version=0, depth=0,
        sampler=torch.Generator().manual_seed(11),
        rng=np.random.default_rng(2), branch_rng=np.random.default_rng(3),
        branch_points=2, branch_depth=1, finish_share=0.0, fast=True,
        plan_branches=True, prioritize_endgame=True)
    assert recorded["kwargs"]["prioritize_endgame"] is True
    assert recorded["kwargs"]["prioritize_close"] is False
    roots = recorded["roots"]
    assert len(result.pairs) == 2 and roots
    for root in roots:
        assert isinstance(root.profile, DecisionProfile)
        restored = Table.restore(root.record)
        legal = engine.legal_actions(restored.state)
        assert root.profile == classify_decision(restored.state, legal, root.logits)


def test_prioritize_endgame_update_save_and_resume(tmp_path):
    model = Borel3Config(width=32, head_dim=16, move_width=16, feedback=True)
    config = TrainConfig(
        tables=2, depth=0, branch_points=2, plan_branches=True,
        prioritize_endgame=True, fast=True, fast_learner=True, early_exit=True,
        batch_branches=True)
    trainer = Trainer(model, config)
    metrics = trainer.update()
    assert metrics["replay_error"] < 1e-4
    assert all(math.isfinite(value) for key, value in metrics.items()
               if key != "depths")
    assert set(metrics["depths"]) <= {1, 2, 4}
    assert metrics["pairs"] >= 1
    grad = trainer.actor.feedback.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
    bias = trainer.actor.feedback.bias.grad
    assert bias is not None and torch.isfinite(bias).all()

    path = tmp_path / "endgame.pt"
    trainer.save(path)
    resumed = Trainer.resume(path)
    assert resumed.config == config and resumed.config.prioritize_endgame is True
    assert resumed.actor.config == model
    assert resumed.version == trainer.version == 1
    assert trainer.update() == resumed.update()
    for name in ("actor", "critic", "aux", "optimizer"):
        assert fingerprint(getattr(trainer, name).state_dict()) == fingerprint(
            getattr(resumed, name).state_dict())
    assert torch.equal(trainer.sampler.get_state(), resumed.sampler.get_state())
    assert fingerprint([t.record() for t in trainer.tables]) == fingerprint(
        [t.record() for t in resumed.tables])


def test_resume_defaults_missing_prioritize_endgame(tmp_path):
    config = TrainConfig(seed=17, depth=0, branch_points=1, plan_branches=True,
                         prioritize_endgame=True)
    trainer = Trainer(SMALL, config)
    path = tmp_path / "priority.pt"
    trainer.save(path)
    payload = ckpt.load_checkpoint(path)
    assert payload["config"]["prioritize_endgame"] is True
    del payload["config"]["prioritize_endgame"]
    legacy = tmp_path / "legacy.pt"
    ckpt.save_checkpoint(legacy, payload)
    restored = Trainer.resume(legacy)
    assert restored.config.prioritize_endgame is False
    assert restored.config == replace(config, prioritize_endgame=False)
