"""House wild-card declarations retain their reading through the DanLM adapters."""
from __future__ import annotations

import copy
import random

import gd
import numpy as np
import pytest

from eval.danlm import plays, pure_arena
from eval.danlm.bridge import decode_play, normalize_action
from eval.danlm.pure import DanLMPlayer
from eval.v1t.player import V1TPlayer


def _position(level=5, reply=(24, 24)):
    # Both hearts of the level rank lead. Reserve a reply for the next player.
    wild = 4 * level + 1
    deck = list(range(54)) * 2
    for card in (wild, wild, *reply):
        deck.remove(card)
    random.Random(7).shuffle(deck)
    deal = gd.DealSpec()
    deal.level, deal.team_levels = level, [level] * 2
    deal.leader, deal.owner = 0, -1
    deal.hands = [sorted(h) for h in ([wild, wild] + deck[:25], list(reply) + deck[25:50],
                                      deck[50:77], deck[77:])]
    state = gd.MatchState()
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    engine.auto_pass = False
    engine.set_deal(state, deal)
    return engine, state, deal


@pytest.mark.parametrize("level", [0, 5, 12])
def test_house_declarations_count_once_without_new_candidates(level):
    engine, state, _ = _position(level)
    actions = engine.legal_actions(state)
    hand = state.hand(0)
    legal = plays.danlm_legal_plays(actions + actions, hand, level, None)
    expected = {}
    for action in actions:
        if action.type == "FullHouse" and all(c // 4 == level for c in action.cards):
            continue
        expected.setdefault(plays.action_vector(action, level).tobytes(), action)
    assert [row.tobytes() for row in legal.rows] == list(expected)
    assert legal.actions == list(expected.values())
    assert sum(legal.declared) == 24
    for action, row, flag in zip(legal.actions, legal.rows, legal.declared, strict=True):
        assert decode_play(row, level) == normalize_action(action)
        pure = list(action.cards) in ([4 * level + 1], [4 * level + 1] * 2)
        assert flag is (pure and action.key < 12)
    # Never back an unavailable reading with an action of another rank.
    limited = [a for a in actions if a.type == "Single" and a.key == 12]
    subset = plays.danlm_legal_plays(limited, hand, level, None)
    assert subset.actions == limited and not any(subset.declared)


def test_historical_v1t_pair_and_reply_are_both_legal():
    # stage-c-danlm-v1t-calibration.json, deal-331/b. Recreate just the
    # recorded pair readings, without claiming to reconstruct the whole leg.
    engine, state, deal = _position(level=0, reply=(2, 3))
    legal = plays.danlm_legal_plays(engine.legal_actions(state), state.hand(0), deal.level, None)
    idx = next(i for i, a in enumerate(legal.actions)
               if a.type == "Pair" and list(a.cards) == [1, 1] and a.key == 10)
    assert legal.declared[idx]
    engine.apply(state, legal.actions[idx])
    assert any(a.type == "Pair" and sorted(a.cards) == [2, 3] and a.key == 12
               for a in engine.legal_actions(state))


@pytest.mark.parametrize("player", ["danlm", "v1t"])
@pytest.mark.parametrize("kind,count", [("Single", 1), ("Pair", 2)])
@pytest.mark.parametrize("rank,can_beat", [(3, True), (5, False)])
def test_selected_reading_controls_replies(player, kind, count, rank, can_beat):
    engine, state, deal = _position()
    target = plays.play_vector(kind, [21] * count, rank)

    def scores(rows):
        return np.all(rows[:, -plays.DIM_PLAY:] == target, axis=1).astype(np.float32)

    agent = (DanLMPlayer(lambda t, s, h, rows: scores(rows)) if player == "danlm"
             else V1TPlayer(scores))
    agent.begin_round(deal, state)
    agent.start_match()
    decision = agent.decide(state)
    assert decision.declared is can_beat and agent.declared_choices == int(can_beat)
    assert normalize_action(decision.action) == decode_play(target, deal.level)
    wrong = [a for a in engine.legal_actions(state)
             if a.type == kind and a.key != decision.action.key]
    with pytest.raises(RuntimeError, match="not among"):
        agent.select(engine, state, wrong)
    engine.apply(state, decision.action)
    replies = engine.legal_actions(state)
    assert any(a.type == kind and list(a.cards) == [24] * count for a in replies) is can_beat


def test_pure_arena_counts_shards_and_cancelling_leg_differences(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from eval.policies import RandomPolicy

    class PreferDeclarations:
        def __call__(self, tokens, seat, hand, legal):
            from eval.danlm.pure import RANK

            return np.array([plays.is_wild_declaration(row, tokens[0] - RANK) for row in legal],
                            dtype=np.float32)

    def init(checkpoint, weights, torch_threads):
        pure_arena._WORKER.update(policy=RandomPolicy(), danlm=DanLMPlayer(PreferDeclarations()))

    monkeypatch.setattr(pure_arena, "_WORKER", {})
    monkeypatch.setattr(pure_arena, "_init_worker", init)
    weights = tmp_path / "model"
    weights.write_bytes(b"stub")
    parts = [pure_arena.run_duplicate("random", 1, 11, weights=str(weights), deal_offset=i)
             for i in (0, 1)]
    report = pure_arena.merge(parts)
    legs = [leg for row in report["per_deal"] for leg in row["legs"]]
    assert sum(leg["danlm_declared_wild"] for leg in legs) == report["danlm_declared_wild_choices"] > 0
    assert all(leg["divergences"] == {} for leg in legs)
    assert all(sorted(leg["finish_order"]) == [0, 1, 2, 3] for leg in legs)
    assert not any("action_indices" in leg for leg in legs)
    recorded = pure_arena.run_duplicate("random", 2, 11, weights=str(weights), record_actions=True)
    assert recorded["danlm_declared_wild_choices"] == report["danlm_declared_wild_choices"]
    assert pure_arena.replay(recorded)["decisions"] == report["decisions"]
    assert pure_arena.compare(recorded, report)["action_indices"]["legs_compared"] == 0
    with pytest.raises(ValueError, match="--record-actions"):
        pure_arena.replay(report)
    legacy = copy.deepcopy(parts)
    for part in legacy:
        for leg in part["per_deal"][0]["legs"]:
            del leg["finish_order"]
    assert pure_arena.merge(legacy)["levels_per_round"] == report["levels_per_round"]
    with pytest.raises(ValueError, match="mixed.*finishing order"):
        pure_arena.merge([legacy[0], parts[1]])
    with pytest.raises(ValueError, match="declaration count"):
        pure_arena.merge([dict(parts[0], danlm_declared_wild_choices=99)])
    old = copy.deepcopy(parts)
    for part in old:
        part["danlm_declared_wild_choices"] = 0
        for leg in part["per_deal"][0]["legs"]:
            del leg["danlm_declared_wild"]
    assert pure_arena.merge(old)["levels_per_round"] == report["levels_per_round"]
    with pytest.raises(ValueError, match="mixed"):
        pure_arena.merge([old[0], parts[1]])
    # Construct two different results where both swapped legs cancel.
    a, b = copy.deepcopy(report), copy.deepcopy(report)
    for result, scores in ((a, [1, -1]), (b, [-2, 2])):
        row = result["per_deal"][0]
        row.update(score=0, round_wins=1)
        for leg, score in zip(row["legs"], scores):
            order = [0, 1, 3, 2] if abs(score) == 1 else [1, 0, 3, 2]
            leg.update(reward=score, round_win=score > 0, finish_order=order)
    diff = pure_arena.compare(a, b)
    assert diff["legs_with_a_different_reward"] == 2
    assert diff["deals_with_a_different_leg_reward"] == 1
    assert diff["deals_with_a_different_score"] == 0
