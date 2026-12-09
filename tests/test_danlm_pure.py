"""eval.danlm.pure: DanLM v1 run by our own code, against recorded compiled-agent references.

``tests/fixtures/danlm_pure_reference.json.gz`` holds four rounds (no tribute,
single, double and anti-tribute) recorded on a Mac by ``python -m
eval.danlm.pure_verify --fixture``: the applied actions and, at every decision,
the compiled agent's token sequence, legal rows, Q values and choice. Replaying
the actions through ``gd`` must rebuild the tokens and legal rows exactly on any
platform (no DanLM needed). Re-recorded on December 8, 2026 with simultaneous
exchanges: the second returner of the double round no longer sees the first
return (the only decision that changed). The Q and choice checks need DanLM v1's weight file
(``DANLM_V1_WEIGHTS`` or a DanLM checkout); they are skipped without it.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

import gd
import numpy as np
import pytest

pytest.importorskip("torch")

from eval.danlm import pure  # noqa: E402
from eval.danlm.arena import deal_from_json, generate_deals  # noqa: E402
from eval.history_policy import apply_and_observe  # noqa: E402
from eval.v1t import encoder as enc  # noqa: E402
from eval.v1t.player import action_identity  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "danlm_pure_reference.json.gz"
ROUNDS = json.loads(gzip.open(FIXTURE, "rt").read())["rounds"]


def dense(sparse: list) -> np.ndarray:
    out = np.zeros(enc.DIM_PLAY, np.float32)
    out[sparse[0]] = sparse[1]
    return out


class ZeroModel:
    """Stands in for the network when only the inputs are checked."""

    def __call__(self, tokens, seat, hand, legal) -> np.ndarray:
        return np.zeros(len(legal), np.float32)


def real_model() -> pure.PureDanLM:
    if not pure.default_weights_path().is_file():
        pytest.skip("DanLM v1 weights not found (set DANLM_V1_WEIGHTS or DANLM_ROOT)")
    return pure.PureDanLM()


def replay(round_: dict, player: pure.DanLMPlayer):
    """Yield (player decision, reference decision) along the recorded round."""
    deal = deal_from_json(round_["deal"])
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.set_deal(state, deal)
    player.begin_round(deal, state)
    player.start_match()
    for step in round_["steps"]:
        if "decision" in step:
            yield player.decide(state), step["decision"]
            continue
        kind, cards, key = step["action"]
        target = (kind, tuple(cards), key)
        action = next(a for a in engine.legal_actions(state) if action_identity(a) == target)
        apply_and_observe(engine, state, action, [player])
    assert state.phase == gd.Phase.RoundEnd


def test_fixture_covers_every_tribute_kind():
    assert sorted(r["tribute"] for r in ROUNDS) == ["anti", "double", "none", "single"]
    phases = {d["decision"]["phase"] for r in ROUNDS for d in r["steps"] if "decision" in d}
    assert phases == {"play", "give", "back"}


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
def test_inputs_match_compiled_agent(index):
    player = pure.DanLMPlayer(ZeroModel())
    decisions = 0
    for mine, ref in replay(ROUNDS[index], player):
        decisions += 1
        assert mine.phase == ref["phase"]
        assert mine.tokens == ref["tokens"], ref["phase"]
        assert {row.tobytes() for row in mine.legal} == \
            {dense(row).tobytes() for row in ref["legal"]}, ref["phase"]
    assert decisions > 20


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
def test_q_values_and_choices_match_compiled_agent(index):
    player = pure.DanLMPlayer(real_model())
    worst = 0.0
    for mine, ref in replay(ROUNDS[index], player):
        q_ref = {dense(row).tobytes(): q for row, q in zip(ref["legal"], ref["q"])}
        expected = np.array([q_ref[row.tobytes()] for row in mine.legal])
        worst = max(worst, float(np.max(np.abs(expected - mine.q))))
        # Our network composes the same weights differently from the compiled
        # one, and BLAS differs between platforms: close, not bitwise.
        np.testing.assert_allclose(mine.q, expected, rtol=1e-4, atol=1e-4)
        assert np.array_equal(mine.vector, dense(ref["chosen"])), ref["phase"]
    print(f"max |dQ| = {worst:.3g} on {sys.platform}")


def _cards(vector_cards: list[int], type_index: int, rank: int | None) -> np.ndarray:
    row = np.zeros(enc.DIM_PLAY, np.float32)
    for card in vector_cards:
        row[card] += 1
    row[enc.DIM_CARDS + type_index] = 1
    if rank is not None:
        row[enc.DIM_CARDS + 11 + rank] = 1
    return row


def test_play_tokens_order():
    P, T, R, C = pure.PLAYER, pure.PLAY_TYPE, pure.RANK, pure.CARD
    assert pure.play_tokens(_cards([], 0, None), 2, 0) == [P + 2, T]
    # joker bomb: no rank token, cards by card int
    assert pure.play_tokens(_cards([52, 52, 53, 53], 10, None), 0, 0) == \
        [P, T + 10, C + 52, C + 52, C + 53, C + 53]
    # straight 10-J-Q-K-A with the wild (heart of the level rank 5, card 3) standing in for the queen
    straight = _cards([8, 22, 3, 37, 51], 7, 12)
    assert pure.play_tokens(straight, 1, 3) == \
        [P + 1, T + 7, R + 12, C + 8, C + 22, C + 3, C + 37, C + 51]
    # A-2-3-4-5: the ace is written first
    low = _cards([12, 13, 27, 41, 3], 7, 3)
    assert pure.play_tokens(low, 0, 8) == [P, T + 7, R + 3, C + 12, C + 13, C + 27, C + 41, C + 3]
    # full house: triple, then pair; a wild completes the triple
    full = _cards([14, 40, 5, 20, 33], 4, 1)
    assert pure.play_tokens(full, 3, 5) == [P + 3, T + 4, R + 1, C + 14, C + 40, C + 5, C + 20, C + 33]


def test_full_house_with_a_joker_pair_reproduces_danlm_grouping():
    # DanLM groups by card % 13: the big joker (53) lands in the group of threes
    # and whatever exceeds three cards there is dropped. Recorded from the
    # compiled tokenizer (level index 3, wild = card 3).
    assert pure.ordered_cards([14, 14, 40, 53, 53], "fullhouse", 1, 9) == [14, 14, 40]
    assert pure.ordered_cards([27, 40, 3, 53, 53], "fullhouse", 1, 3) == [27, 40, 53, 3]


def test_network_shapes_and_seat_remap():
    import torch

    config = {"state_token_dim": 16, "n_query_heads": 2, "n_kv_heads": 2, "qk_dim": 8, "v_dim": 8,
              "ffn_hidden": 24, "n_attn_blocks": 2, "max_seq_len": 32, "hand_emb_dim": 12,
              "hand_hidden_dim": 20, "n_hand_hiddens": 2, "q_head_hidden_dim": 20,
              "n_q_head_hiddens": 2}
    torch.manual_seed(0)
    network = pure._build_network(config)
    half = config["qk_dim"] // 2
    angle = torch.arange(32)[:, None] / (10000 ** (torch.arange(half) / half))
    network.rope_cos.copy_(angle.cos())
    network.rope_sin.copy_(angle.sin())
    model = pure.PureDanLM.__new__(pure.PureDanLM)
    model.network, model.max_seq_len = network.eval(), 32
    hand = np.zeros(enc.DIM_CARDS, np.float32)
    legal = np.stack([enc.single_play(c) for c in (0, 7, 53)])
    tokens = [pure.RANK + 2, pure.PLAYER + 1, pure.PLAY_TYPE, pure.PLAYER + 2]
    q = model(tokens, 2, hand, legal)
    assert q.shape == (3,) and np.isfinite(q).all()
    # The same position seen from another absolute seat numbering gives the same values.
    shifted = [pure.RANK + 2, pure.PLAYER + 2, pure.PLAY_TYPE, pure.PLAYER + 3]
    np.testing.assert_allclose(model(shifted, 3, hand, legal), q, rtol=1e-6)
    # Causal: the state is read at the last token, so a longer history changes it.
    assert not np.allclose(model(tokens[:1] + tokens, 2, hand, legal), q)
    with pytest.raises(ValueError, match="exceed"):
        model([pure.PLAYER] * 33, 0, hand, legal)


def test_arena_report_shards_and_compare(tmp_path: Path):
    """The Linux arena end to end with a random actor (needs DanLM's weights)."""
    from eval.danlm import pure_arena
    from train.history_model import HistoryPolicyConfig, checkpoint_payload, fresh_player, \
        save_history_checkpoint

    if not pure.default_weights_path().is_file():
        pytest.skip("DanLM v1 weights not found (set DANLM_V1_WEIGHTS or DANLM_ROOT)")
    config = HistoryPolicyConfig(width=32, layers=2, heads=4, response_mode="auxiliary")
    actor, critic = fresh_player(config, seed=1)
    path = tmp_path / "random.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=1))
    whole = pure_arena.run_duplicate(str(path), 3, 11, bootstrap_samples=50)
    assert whole["scored_deals"] == 3 and whole["round_legs"] == 6
    assert all(len(d["legs"]) == 2 and d["legs"][0]["status"] == "ok" for d in whole["per_deal"])
    assert whole["levels_per_round"] == np.mean([d["score"] for d in whole["per_deal"]])
    parts = [pure_arena.run_duplicate(str(path), 2, 11, bootstrap_samples=50),
             pure_arena.run_duplicate(str(path), 1, 11, deal_offset=2, bootstrap_samples=50)]
    merged = pure_arena.merge(parts[::-1], bootstrap_samples=50)
    assert merged["per_deal"] == whole["per_deal"]
    assert merged["deal_set_sha256"] == whole["deal_set_sha256"]
    assert merged["levels_per_round"] == whole["levels_per_round"]
    same = pure_arena.compare(whole, merged, bootstrap_samples=50)
    assert same["legs_with_a_different_reward"] == 0 and same["legs_compared"] == 6
    with pytest.raises(ValueError, match="tile"):
        pure_arena.merge(parts[1:])


def test_anti_tribute_holders_follow_the_lockstep_arena():
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    seen = set()
    for deal in generate_deals(400, 5, 1.0):
        state = gd.MatchState()
        engine.set_deal(state, deal)
        holders = pure.anti_tribute_holders(deal, state)
        if state.phase != gd.Phase.Play:
            assert holders is None
            continue
        assert len(holders) == 2
        seen.add(len(set(holders)))
        for seat in set(holders):
            jokers = list(state.hand(seat)).count(pure.BIG_JOKER)
            assert jokers == (2 if len(set(holders)) == 1 else jokers) and jokers >= 1
    assert seen                                    # the deal set has anti-tribute rounds
