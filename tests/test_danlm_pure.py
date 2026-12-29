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

from copy import deepcopy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import gd
import numpy as np
import pytest

pytest.importorskip("torch")

from eval.danlm import plays as enc, pure  # noqa: E402
from eval.danlm.arena import generate_deals  # noqa: E402
from tests.helpers import (assert_covers_every_tribute_kind, dense as dense_row,  # noqa: E402
                           recorded_rounds, replay)

ROUNDS = recorded_rounds("danlm_pure_reference.json.gz")


def dense(sparse: list) -> np.ndarray:
    return dense_row(sparse, enc.DIM_PLAY)


class ZeroModel:
    """Stands in for the network when only the inputs are checked."""

    def __call__(self, tokens, seat, hand, legal) -> np.ndarray:
        return np.zeros(len(legal), np.float32)


def real_model() -> pure.PureDanLM:
    if not pure.default_weights_path().is_file():
        pytest.skip("DanLM v1 weights not found (set DANLM_V1_WEIGHTS or DANLM_ROOT)")
    return pure.PureDanLM()


def test_fixture_covers_every_tribute_kind():
    assert_covers_every_tribute_kind(ROUNDS)


def test_standard_seed_keeps_the_original_deal_sequence():
    from eval.duplicate import deal_set_sha256

    assert deal_set_sha256(generate_deals(12, 2026111001)) == (
        "30b9e1b686064c27d8f2aa8a9fa1fa69a75bbd6bcaa62884a8bed52f496b6bf2"
    )


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
def test_inputs_match_compiled_agent(index):
    from eval.danlm import pure_verify as verify

    player = pure.DanLMPlayer(ZeroModel())
    verifier = verify.Verifier(player)
    verifier.steps = []
    recorder = verify.Recorder(None)
    decisions = 0
    for mine, ref in replay(ROUNDS[index], player):
        decisions += 1
        assert mine.phase == ref["phase"]
        assert mine.tokens == ref["tokens"], ref["phase"]
        legal = np.stack([dense(row) for row in ref["legal"]])
        assert {row.tobytes() for row in mine.legal} == {row.tobytes() for row in legal}, ref["phase"]
        recorder.calls = [(ref["tokens"], ref["tokens"][-1] - 1, mine.hand, legal, np.asarray(ref["q"]))]
        verifier.compare(mine.phase, mine, recorder, dense(ref["chosen"]))
        assert verifier.steps[-1]["decision"] == ref
    assert decisions > 20


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
@pytest.mark.parametrize("cache_play", [False, True])
def test_q_values_and_choices_match_compiled_agent(index, cache_play):
    player = pure.DanLMPlayer(real_model(), cache_play=cache_play)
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


def _small_model():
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
    return model


def test_network_shapes_and_seat_remap():
    model = _small_model()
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


def test_play_cache_uses_only_matching_public_prefixes_by_seat(monkeypatch, single_thread):
    import torch
    from eval.danlm.rounds import deal_from_json

    model = _small_model()
    player = pure.DanLMPlayer(model, cache_play=True)
    cache = player._play_cache
    moves = np.stack([enc.single_play(c) for c in (0, 7, 53)])
    common = [pure.RANK, pure.PLAYER, pure.PLAY_TYPE, pure.PLAYER + 1]
    longer = common + [pure.PLAY_TYPE, pure.PLAYER + 1]
    seen = []
    encode = model.network.token_emb.forward

    def record(tokens):
        seen.append(len(tokens))
        return encode(tokens)

    monkeypatch.setattr(model.network.token_emb, "forward", record)

    def check(tokens, seat, suffix, hand_card):
        hand = np.zeros(enc.DIM_CARDS, np.float32)
        hand[hand_card] = 1
        legal = moves if hand_card == 0 else moves[::-1].copy()
        expected = model(tokens, seat, hand, legal)
        seen.clear()
        q = model(tokens, seat, hand, legal, cache=cache)
        assert seen[0] == suffix
        np.testing.assert_allclose(q, expected, rtol=1e-5, atol=1e-6)

    check(common, 1, 4, 0)
    check(common, 2, 4, 7)
    check(longer, 1, 2, 7)
    check(longer, 2, 2, 0)
    check(common, 1, 4, 0)
    check([pure.RANK + 1] + longer[1:], 1, 6, 7)
    with torch.no_grad():
        model.network.token_emb.weight.add_(1)
    check(longer + [pure.PLAY_TYPE], 2, 7, 0)
    with torch.no_grad():
        model.network.rope_cos.add_(0.1)
    check(longer + [pure.PLAY_TYPE, pure.PLAYER], 2, 8, 0)
    player.start_match()
    assert not cache
    check(longer, 1, 6, 0)
    deal = deal_from_json(ROUNDS[0]["deal"])
    state = gd.MatchState()
    player.engine_full.set_deal(state, deal)
    player.begin_round(deal, state)
    assert not cache
    with pytest.raises(ValueError, match="PureDanLM"):
        pure.DanLMPlayer(ZeroModel(), cache_play=True)


def test_play_cache_replays_close_scores_in_full(monkeypatch, single_thread):
    import torch

    model = _small_model()
    cache = {}
    hand = np.zeros(enc.DIM_CARDS, np.float32)
    moves = np.stack([enc.single_play(c) for c in (0, 7)])
    seq = [pure.RANK, pure.PLAYER]
    model(seq, 0, hand, moves, cache=cache)
    calls = []

    def distorted(tokens, hand, legal, **kwargs):
        calls.append(bool(kwargs.get("past")))
        if calls[-1]:
            return torch.tensor([1.0, 1.00001])
        return torch.tensor([1.0, 0.99])

    monkeypatch.setattr(model.network, "forward", distorted)
    scores = model(seq + [pure.PLAY_TYPE, pure.PLAYER], 0, hand, moves, cache=cache)
    assert calls == [True, False] and scores.argmax() == 0
    before = cache[0]
    monkeypatch.setattr(model.network, "forward", lambda *args, **kw: torch.tensor([0., torch.nan]))
    with pytest.raises(ValueError, match="nonfinite"):
        model(seq, 0, hand, moves, cache=cache)
    assert cache[0] is before


@pytest.mark.parametrize("opponent", ["danlm", "v1t"])
def test_round_reuses_referee_actions_and_matches_standalone_player(opponent):
    from eval.danlm.rounds import deal_from_json, play_round
    from eval.policies import RandomPolicy
    from eval.v1t.player import V1TPlayer

    deal = deal_from_json(next(r["deal"] for r in ROUNDS if r["tribute"] == "double"))
    seats = ("ours", opponent, "ours", opponent)
    player = (pure.DanLMPlayer(ZeroModel()) if opponent == "danlm" else
              V1TPlayer(lambda rows: np.zeros(len(rows), np.float32)))
    player.engine_full = Mock(wraps=player.engine_full)
    standalone = SimpleNamespace(begin_round=player.begin_round, start_match=player.start_match,
                                 observe=player.observe, decide=player.decide)
    expected = play_round(deal, seats, RandomPolicy(), standalone, random.Random(115), record_actions=True)
    assert player.engine_full.legal_actions.call_count == player.decisions > 0
    player.engine_full.reset_mock()
    assert play_round(deal, seats, RandomPolicy(), player, random.Random(115), record_actions=True) == expected
    player.engine_full.legal_actions.assert_not_called()

    class CustomPlayer(type(player)):
        def decide(self, state):
            self.used_override = True
            return super().decide(state)

    custom = CustomPlayer(player.model)
    custom.used_override = False
    assert play_round(deal, seats, RandomPolicy(), custom, random.Random(115), record_actions=True) == expected
    assert custom.used_override


@pytest.mark.parametrize("opponent", ["danlm", "v1t"])
def test_arena_uses_worker_identity_once_across_chunks(opponent, tmp_path, monkeypatch):
    from eval import policies
    from eval.danlm import pure_arena
    from eval.v1t import arena

    checkpoint, model = tmp_path / "checkpoint", tmp_path / "opponent"
    checkpoint.write_bytes(b"checkpoint")
    model.write_bytes(b"opponent")
    policy = policies.RandomPolicy()
    policy.checkpoint_id, policy.policy_id = "weights", "config"
    loader = Mock(return_value=policy)
    monkeypatch.setattr(policies, "load_policy", loader)
    if opponent == "danlm":
        import torch

        monkeypatch.setenv("MKL_CBWR", "COMPATIBLE")
        monkeypatch.setattr(pure_arena, "_WORKER", {})
        monkeypatch.setattr(pure_arena, "PureDanLM", lambda path: ZeroModel())
        report = pure_arena.run_duplicate(str(checkpoint), 2, 11, weights=str(model), chunk=1)
        runtime = report["evaluator"]["cpu_runtime"]
        assert runtime["torch"] == str(torch.__version__) and runtime["numpy"] == np.__version__
        assert runtime["torch_threads"] == report["evaluator"]["torch_threads"] == 1
        assert runtime["MKL_CBWR"] == "COMPATIBLE"
    else:
        monkeypatch.setattr(arena, "_WORKER", {})
        model_stub = Mock(side_effect=lambda rows: np.zeros(len(rows), np.float32))
        model_stub.runtime = {"onnxruntime": "test", "machine": "test"}
        load_v1t = Mock(return_value=model_stub)
        monkeypatch.setattr(arena, "V1TModel", load_v1t)
        report = arena.run(str(checkpoint), 2, 11, workers=1, model=str(model), chunk=1, portable=True)
        load_v1t.assert_called_once_with(str(model), portable=True)
        assert report["v1t_runtime"] == model_stub.runtime
    loader.assert_called_once_with(str(checkpoint))
    assert report["policy_id"] == "config"
    assert report["checkpoint_name"] == "random" and report["checkpoint_id"] == "weights"
    assert report["round_legs"] == 4


def test_arena_rejects_mixed_worker_identities():
    from eval.danlm.results import collect_chunks

    with pytest.raises(ValueError, match="different policies"):
        collect_chunks([({"policy_id": "a"}, [{}]), ({"policy_id": "b"}, [{}])])
    with pytest.raises(ValueError, match="runtimes"):
        collect_chunks([({"policy_id": "a", "cpu_runtime": {"torch_threads": n}}, [{}])
                        for n in (1, 2)])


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
    assert "danlm_cache" not in whole["evaluator"]
    for batch in (None, 2):
        cached = pure_arena.run_duplicate(str(path), 3, 11, bootstrap_samples=50,
                                          batch_size=batch, danlm_cache=True)
        assert cached["evaluator"]["danlm_cache"]
        assert cached["per_deal"] == whole["per_deal"]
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


@pytest.mark.parametrize("learned", [False, True])
def test_borel_batch_keeps_separate_histories_and_exact_play(learned, single_thread, monkeypatch):
    from eval.batched import BatchActor
    from eval.danlm import pure_arena, rounds
    from eval.history_policy import HistoryPolicy
    from tests.helpers import tiny_actor

    policy = HistoryPolicy(tiny_actor(private_hidden=16, trunk_hidden=32, private_decoder_layers=1,
                                      round_summary_tokens=4, round_summary_layers=1),
                           heuristic_tribute=not learned)
    cases = [(rounds.deal_from_json(game["deal"]), seats, 7 + i)
             for i, game in enumerate(ROUNDS) for _, seats in pure_arena.SEATINGS]
    model = ZeroModel()
    # Capture every public token, including forced passes and exchanges. Round
    # outcomes alone miss a wrong action followed by an identical finishing order.
    events = []
    original_start, original_apply = pure.DanLMPlayer.start_match, rounds.apply_and_observe

    def start(self, *args, **kwargs):
        self.trace = []
        events.append(self.trace)
        original_start(self, *args, **kwargs)

    def observe(engine, state, move, listeners):
        seat = int(state.to_move)
        stream = listeners[1].stream
        before = stream.prefix
        original_apply(engine, state, move, listeners)
        added = tuple(row[before:].tobytes() for row in stream.arrays())
        listeners[0].trace.append((seat, enc.action_identity(move), state.hash(), stream.prefix, added))

    monkeypatch.setattr(pure.DanLMPlayer, "start_match", start)
    monkeypatch.setattr(rounds, "apply_and_observe", observe)
    expected = [rounds.play_round(deal, seats, policy, pure.DanLMPlayer(model), random.Random(seed))
                for deal, seats, seed in cases]
    traces = events.copy()
    events.clear()
    previous = policy.stream.tokens.copy()
    sizes = []
    select = BatchActor.act_history

    def record(self, ids, *args):
        sizes.append(len(ids))
        return select(self, ids, *args)

    monkeypatch.setattr(BatchActor, "act_history", record)
    assert pure_arena._play_batch(cases, policy, model) == expected
    assert events == traces and len(events) == 8
    assert max(sizes) == len(cases) and min(sizes) < len(cases)
    np.testing.assert_array_equal(policy.stream.tokens, previous)


def test_pure_replay_checks_legal_choices_and_settlement(tmp_path, monkeypatch, capsys, single_thread):
    from eval.danlm import pure_arena

    weights = tmp_path / "weights"
    weights.write_bytes(b"stub")
    monkeypatch.setattr(pure_arena, "_WORKER", {})
    monkeypatch.setattr(pure_arena, "PureDanLM", lambda path: ZeroModel())
    path = tmp_path / "trace.json"
    assert pure_arena.main(["duplicate", "--checkpoint", "random", "--weights", str(weights),
                            "--deals", "2", "--deal-offset", "7", "--seed", "29",
                            "--record-actions", "--output", str(path)]) == 0
    capsys.readouterr()
    report = json.loads(path.read_text())
    weights.unlink()
    assert pure_arena.main(["replay", str(path), "--deal", "0"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["deal_offset"] == 7 and info["deal"] == 0
    assert {turn["leg"] for turn in info["actions"]} == {0, 1}
    for side, leg in enumerate(report["per_deal"][0]["legs"]):
        turns = [t for t in info["actions"] if t["leg"] == side]
        assert [t["index"] for t in turns] == leg["action_indices"]
        assert [t["step"] for t in turns] == list(range(leg["decisions"]))
    with pytest.raises(ValueError, match="engine"):
        pure_arena.replay(dict(report, engine_digest="other"))
    with pytest.raises(ValueError, match="deal set"):
        pure_arena.replay(dict(report, deal_offset=0))
    with pytest.raises(ValueError, match="local deal"):
        pure_arena.replay(report, 2)
    changed = deepcopy(report)
    leg = changed["per_deal"][0]["legs"][1]
    indices = leg["action_indices"]
    for invalid in (-1, True, 0.5):
        indices[2] = invalid
        with pytest.raises(ValueError, match="action indices"):
            pure_arena.replay(changed)
    indices[2] = 10**8
    with pytest.raises(ValueError, match="leg 1: invalid action at step 2"):
        pure_arena.replay(changed)
    diff = pure_arena.compare(report, changed)
    assert diff["legs_with_a_different_reward"] == 0
    assert diff["action_indices"] == dict(legs_compared=4, legs_different=1,
                                          examples=[dict(deal=0, leg=1, step=2)])
    leg["action_indices"] = report["per_deal"][0]["legs"][1]["action_indices"][:-1]
    with pytest.raises(ValueError, match="action indices"):
        pure_arena.replay(changed)
    leg["decisions"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        pure_arena.replay(changed)
    leg["action_indices"].extend([report["per_deal"][0]["legs"][1]["action_indices"][-1], 0])
    leg["decisions"] += 2
    with pytest.raises(ValueError, match="extra action"):
        pure_arena.replay(changed)
    report["per_deal"][0]["legs"][0]["danlm_declared_wild"] += 1
    with pytest.raises(ValueError, match="declarations"):
        pure_arena.replay(report)


def test_borel_batch_reports_chunks_and_refuses_incompatible_shards(tmp_path, monkeypatch, single_thread):
    from eval import policies
    from eval.danlm import pure_arena
    from eval.history_policy import HistoryPolicy
    from tests.helpers import tiny_actor

    policy = HistoryPolicy(tiny_actor())
    checkpoint, weights = tmp_path / "model.pt", tmp_path / "weights"
    checkpoint.write_bytes(b"test")
    weights.write_bytes(b"test")
    monkeypatch.setattr(pure_arena, "_WORKER", {})
    monkeypatch.setattr(policies, "load_policy", lambda spec: policy)
    monkeypatch.setattr(pure_arena, "PureDanLM", lambda _: ZeroModel())

    def run(n, offset=0, batch=None, *, record=True):
        return pure_arena.run_duplicate(str(checkpoint), n, 19, deal_offset=offset, weights=str(weights),
                                        batch_size=batch, bootstrap_samples=20, record_actions=record)

    scalar = run(3)
    whole = run(3, batch=2)
    first, last = run(2, batch=2), run(1, offset=2, batch=2)
    merged = pure_arena.merge([last, first], bootstrap_samples=20)
    assert merged["per_deal"] == whole["per_deal"] == scalar["per_deal"]
    assert whole["decisions"] == scalar["decisions"]
    assert merged["evaluator"]["batch_size"] == 2 and merged["evaluator"]["kv_cache"]
    assert pure_arena.replay(merged) == dict(deals=3, legs=6, decisions=scalar["decisions"])
    assert pure_arena.replay(last, 0)["actions"] == pure_arena.replay(whole, 2)["actions"]
    assert pure_arena.compare(merged, scalar)["action_indices"] == {
        "legs_compared": 6, "legs_different": 0, "examples": []}
    with pytest.raises(ValueError, match="record_actions"):
        pure_arena.merge([first, run(1, offset=2, batch=2, record=False)])
    assert merged["evaluator"]["cpu_runtime"] == first["evaluator"]["cpu_runtime"]
    for runtime in (None, {"torch": "another build"}):
        other = dict(last["evaluator"], workers=3)
        if runtime is None:
            del other["cpu_runtime"]
        else:
            other["cpu_runtime"] = runtime
        mixed = pure_arena.merge([dict(last, evaluator=other), first])
        assert "cpu_runtime" not in mixed["evaluator"] and "workers" not in mixed["evaluator"]
        assert mixed["evaluator"]["batch_size"] == 2
        assert [s["evaluator"] for s in mixed["shards"]] == [first["evaluator"], other]
        assert pure_arena.merge([mixed])["shards"][0]["shards"] == mixed["shards"]
    assert "batch_size" not in scalar["evaluator"]
    for incompatible in (scalar, dict(last, evaluator=dict(last["evaluator"], batch_size=1))):
        with pytest.raises(ValueError, match="batch_size"):
            pure_arena.merge([first, dict(last, evaluator=incompatible["evaluator"])])
    with pytest.raises(ValueError, match="positive"):
        run(1, batch=0)
    policy.sample = True
    with pytest.raises(ValueError, match="greedy CPU history"):
        run(1, batch=1)
    policy = policies.RandomPolicy()
    with pytest.raises(ValueError, match="greedy CPU history"):
        run(1, batch=1)
