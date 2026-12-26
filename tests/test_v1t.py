"""eval.v1t: the pure DanZero-V1T player against recorded compiled-agent references.

``tests/fixtures/v1t_reference.json.gz`` holds four rounds (no tribute, single,
double and anti-tribute) recorded by ``python -m eval.v1t.verify --fixture``:
the applied actions and, at every decision, the compiled agent's exact model
input rows and Q values. Replaying the actions through ``gd`` must rebuild
those rows bit for bit anywhere (no DanLM needed). The Q check needs
onnxruntime and the model file (``V1T_ONNX`` or the DanLM checkout); the
direct comparison with DanLM's compiled encoder needs DanLM (macOS only).
Re-recorded on December 8, 2026 with simultaneous exchanges: the second
returner of the double round no longer sees the first return (the only
decision that changed).
"""
from __future__ import annotations

import hashlib
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from eval.v1t import encoder as enc
from eval.v1t.player import V1TPlayer, break_ties, danlm_order_key, default_model_path
from tests.helpers import assert_covers_every_tribute_kind, dense, recorded_rounds, replay
from tests.support.isolated import run_isolated

ROUNDS = recorded_rounds("v1t_reference.json.gz")


class ZeroModel:
    """Stands in for the network when only the inputs are checked."""

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        return np.zeros(len(rows), np.float32)


def real_model(*, portable: bool = False):
    pytest.importorskip("onnxruntime")
    if not default_model_path().exists():
        pytest.skip("V1T ONNX model not found (set V1T_ONNX)")
    from eval.v1t.player import V1TModel

    return V1TModel(portable=portable)


def test_fixture_covers_every_tribute_kind():
    assert_covers_every_tribute_kind(ROUNDS)


def test_round_runner_and_player_imports_need_no_torch():
    run_isolated("""
        import gzip
        import json
        from pathlib import Path
        import random

        import numpy as np
        from eval.danlm import pure, pure_arena, pure_verify

        assert 'eval.v1t' not in sys.modules

        from eval.policies import RandomPolicy
        from eval.v1t.arena import deal_from_json, play_leg
        from eval.v1t.player import V1TPlayer

        fixture = Path(sys.argv[1]) / 'tests/fixtures/v1t_reference.json.gz'
        with gzip.open(fixture, 'rt') as stream:
            rounds = json.load(stream)['rounds']
        deal = deal_from_json(next(r['deal'] for r in rounds if r['tribute'] == 'double'))
        player = V1TPlayer(lambda rows: np.zeros(len(rows), np.float32))
        result = play_leg(deal, ('ours', 'v1t', 'ours', 'v1t'), policy=RandomPolicy(),
                          v1t=player, rng=random.Random(115))
        assert result == {'order': [2, 0, 1, 3], 'returns': [3, -3, 3, -3],
                          'decisions': 90, 'tribute': 'double', 'v1t_declared_wild': 0}
        assert player.events_seen == result['decisions']
    """, blocked_packages={"torch", "onnxruntime"}, blocked_modules={"eval.history_policy"})


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
def test_inputs_match_compiled_agent(index):
    from eval.v1t import verify

    player = V1TPlayer(ZeroModel())
    verifier = verify.Verifier(player)
    verifier.steps = []
    recorder = verify.Recorder(None)
    decisions = 0
    for mine, ref in replay(ROUNDS[index], player):
        decisions += 1
        state = dense(ref["state"], enc.DIM_STATE)
        assert np.array_equal(mine.rows[0, :enc.DIM_STATE], state), ref["phase"]
        legal = np.stack([dense(a, enc.DIM_PLAY) for a in ref["actions"]])
        theirs = {a.tobytes() for a in legal}
        ours = {row.tobytes() for row in mine.rows[:, enc.DIM_STATE:]}
        assert ours == theirs, ref["phase"]
        rows = np.column_stack((np.tile(state, (len(legal), 1)), legal))
        recorder.calls = [(rows, np.asarray(ref["q"]))]
        verifier.compare(mine.phase, mine, recorder, dense(ref["chosen"], enc.DIM_PLAY))
        assert verifier.steps[-1]["decision"] == ref
    assert decisions > 20


@pytest.mark.parametrize("index", range(len(ROUNDS)), ids=[r["tribute"] for r in ROUNDS])
def test_q_values_and_choices_match_compiled_agent(index):
    player = V1TPlayer(real_model())
    worst = 0.0
    for mine, ref in replay(ROUNDS[index], player):
        q_ref = {dense(a, enc.DIM_PLAY).tobytes(): q for a, q in zip(ref["actions"], ref["q"])}
        q_mine = np.array([q_ref[row.tobytes()] for row in mine.rows[:, enc.DIM_STATE:]])
        worst = max(worst, float(np.max(np.abs(q_mine - mine.q))))
        # bitwise on the platform the fixture was recorded on (macOS arm64);
        # elsewhere the int8 kernels may round differently, hence the tolerance
        np.testing.assert_allclose(mine.q, q_mine, rtol=1e-4, atol=1e-4)
        assert np.array_equal(mine.vector, dense(ref["chosen"], enc.DIM_PLAY)), ref["phase"]
    print(f"max |dQ| = {worst:.3g} on {sys.platform}")


@pytest.mark.parametrize("machine, precision", [("arm64", False), ("x86_64", True)])
def test_portable_session_options(monkeypatch, machine, precision):
    from eval.v1t import player

    ort = Mock()
    ort.__version__ = "test"
    ort.InferenceSession.return_value.get_providers.return_value = ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(player.platform, "machine", lambda: machine)
    model = player.V1TModel(portable=True)
    options = ort.InferenceSession.call_args.args[1]
    if precision:
        options.add_session_config_entry.assert_called_once_with("session.x64quantprecision", "1")
        assert options.graph_optimization_level is ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    else:
        options.add_session_config_entry.assert_not_called()
        assert options.graph_optimization_level is ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    assert model.runtime["machine"] == machine and model.runtime["x64quantprecision"] is precision


def test_portable_int8_scores_match_both_cpus():
    # Independent control, using the same inputs but different session options.
    # All 9,101 scores agreed on macOS arm64 and Linux x86-64 with ORT 1.30.0.
    expected = {
        "none": "8102b53ab11cd1a97a53cecb30da4b5296269c3ae4682d10573892ed24ba2c92",
        "single": "1c71071667d196bc26f82cd02b063589b02dab00b75611fd90ee9bddc816b9b9",
        "double": "25ca97b076423bd4279d3e526ef9712e92a04988eb3c27266342ded629b32780",
        "anti": "61ae7144c484d0a3446adf4f6748b29b560c563f33a80142e219dec252f21007",
    }
    model = real_model(portable=True)
    assert model.runtime["portable"]
    for rnd in ROUNDS:
        digest = hashlib.sha256()
        for mine, _ in replay(rnd, V1TPlayer(model)):
            digest.update(np.asarray(mine.q, dtype="<f4").tobytes())
        assert digest.hexdigest() == expected[rnd["tribute"]], model.runtime


def test_order_key_lists_fewer_wilds_then_lexicographic():
    level = 5                                     # DanLM wild = card 5 (heart of rank 5)
    natural = enc.single_play(1)                  # H3, rank 1
    spade = enc.single_play(14)                   # S3
    declared = _single(5, 1)                      # the wild declared as a 3
    assert danlm_order_key(spade, level) < danlm_order_key(natural, level)
    assert danlm_order_key(natural, level) < danlm_order_key(declared, level)
    plays = np.stack([declared, natural, spade])
    q = np.ones(len(plays), np.float32)
    assert break_ties(q, plays, level) == 2
    assert break_ties(q, plays[::-1], level) == 0


def _single(card: int, rank: int) -> np.ndarray:
    row = enc.single_play(card)
    row[enc.DIM_CARDS + 11:] = 0
    row[enc.DIM_CARDS + 11 + rank] = 1
    return row


def test_compiled_encoder_agrees_on_random_states():
    """Direct comparison with DanLM's binary encoder (skipped without DanLM)."""
    from eval.danlm.arena import danlm_root

    root = str(danlm_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    pytest.importorskip("danzero.encoding.encoder_v1")
    from danzero.encoding import encoder_v1 as compiled
    from danzero.engine import cards, game

    rng = np.random.default_rng(3)
    checked = 0
    for r in range(4):
        rnd = game.GuanDanRound(level=int(rng.integers(2, 15)), hands=cards.deal_hands(seed=r),
                                first_player=int(rng.integers(4)))
        obs = rnd.get_observation()
        while obs is not None and not rnd.done:
            tribute = None if r % 2 else rng.integers(0, 2, (4, 54)).astype(np.float32)
            reference = compiled.encode_batch_v1t(obs, tribute)
            state = enc.play_state(obs.player, obs.hand, [obs.played_cards[s] for s in range(4)],
                                   obs.trick_actions, obs.finish_order, obs.round_level, tribute)
            assert np.array_equal(reference, enc.batch(state, obs.legal_plays))
            checked += 1
            obs = rnd.step(int(rng.integers(len(obs.legal_plays))), obs)
    hand = cards.deal_hands(seed=9)[0]
    other = 2 - hand.astype(np.int64)
    other[52:] -= 1
    for phase, receiver in (("give", 3), ("give", 0), ("back", 2)):
        tribute = rng.integers(0, 2, (4, 54)).astype(np.float32)
        reference = compiled.encode_tribute_state(hand, other, 9, phase, receiver, tribute)
        assert np.array_equal(reference, enc.tribute_state(hand, 9, phase, receiver, tribute))
    assert checked > 100
