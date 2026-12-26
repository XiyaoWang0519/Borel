"""eval.steering and eval.danlm.style_arena.

The steering arithmetic, the direction files and the style counts need only
torch and ``gd``. The end-to-end test runs only where DanLM's compiled package
and checkpoint are present; it is skipped elsewhere.
"""
from __future__ import annotations

import gzip
import json
import os
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval.steering import directions_from_root, load_direction, steer_actor  # noqa: E402


def _fake_actor(width: int = 8):
    actor = SimpleNamespace(bos=torch.zeros(1), config=SimpleNamespace(state_width=width))
    actor.decision_states = lambda encoded, inputs, collect=None: inputs
    return actor


def test_steer_actor_adds_the_scaled_direction_and_keeps_the_original():
    actor = _fake_actor()
    v = np.zeros(8, np.float32)
    v[2] = 1.0
    steer_actor(actor, v, 0.5)
    state = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    out = actor.decision_states(None, state)
    expected = state.clone()
    expected[:, 2] += 0.5 * state.norm(dim=-1)
    torch.testing.assert_close(out, expected)
    assert actor.unsteered_state is state
    with pytest.raises(ValueError, match="already steered"):
        steer_actor(actor, v, 0.5)
    with pytest.raises(ValueError, match="width"):
        steer_actor(_fake_actor(), np.ones(4, np.float32) / 2, 0.5)


def test_direction_files(tmp_path: Path):
    root = np.diag(np.arange(1, 9, dtype=np.float32))
    directions = directions_from_root(root, [1, 2])
    assert list(directions) == ["s01", "s02"]
    again = directions_from_root(root, [2])
    np.testing.assert_array_equal(directions["s02"], again["s02"])
    path = tmp_path / "d.npz"
    np.savez(path, **directions, bad=np.ones(8, np.float32))
    np.testing.assert_allclose(np.linalg.norm(load_direction(path, "s01")), 1.0, atol=1e-5)
    with pytest.raises(KeyError):
        load_direction(path, "s09")
    with pytest.raises(ValueError, match="unit vector"):
        load_direction(path, "bad")


def test_style_counts_on_a_small_record():
    pytest.importorskip("gd")
    from eval.danlm.style_arena import count_round, parse_arm, style, summarize

    assert parse_arm("base") == ("base", None, 0.0)
    assert parse_arm("s03:0.5") == ("s03-a0.5", "s03", 0.5)
    with pytest.raises(ValueError):
        parse_arm("s03")
    # Seats 0/2 are ours. Level index 0: the wild card is card 1.
    record = {"arm": "x", "deal": 0, "seating": "a", "status": "ok",
              "seats": ["ours", "danlm", "ours", "danlm"], "rewards": [3, -3, 3, -3], "level": 0,
              "hands": [[8, 9, 53], [12, 13], [16, 20, 21, 22, 23], [24]],
              "steps": [
                  {"s": 0, "a": ["Pair", [8, 9]], "lead": True, "b": ["Single", [53]]},
                  {"s": 1, "a": ["Pair", [12, 13]], "lead": False},
                  {"s": 2, "a": ["Bomb", [20, 21, 22, 23]], "lead": False},      # bombs an opponent
                  {"s": 3, "a": ["Pass", []], "lead": False},
                  {"s": 0, "a": ["Pass", []], "lead": False},                    # lets partner hold
                  {"s": 2, "a": ["Single", [16]], "lead": True, "f": 1},
                  {"s": 3, "a": ["Single", [24]], "lead": False},
                  {"s": 0, "a": ["Single", [53]], "lead": False},                # over an opponent
              ]}
    c = Counter()
    count_round(record, c)
    assert (c["rounds"], c["net"], c["decisions"], c["differ"]) == (1, 3, 4, 1)
    assert (c["leads"], c["lead_Pair"], c["lead_Single"], c["bombs"]) == (2, 1, 1, 1)
    assert (c["facing_opp"], c["pass_opp"], c["bomb_opp"]) == (2, 0, 1)
    assert (c["facing_partner"], c["over_partner"]) == (1, 0)
    assert (c["big_joker"], c["big_joker_early"]) == (1, 0)
    s = style(c)
    assert s["differ"] == 25.0 and s["bomb_opp"] == 50.0 and s["lead_pair"] == 50.0
    base = dict(record, arm="base", rewards=[1, -1, 1, -1])
    summary = summarize({"base": [base], "x": [record]}, samples=20)
    assert summary["x"]["paired_vs_base"]["mean"] == 2.0 and summary["x"]["rounds"] == 1
    disjoint = summarize({"base": [base], "x": [dict(record, deal=1)]}, samples=20)
    assert "paired_vs_base" not in disjoint["x"] and disjoint["x"]["net"] == 3.0


def test_style_bootstrap_keeps_the_rng_stream_across_arms():
    from eval.danlm.style_arena import summarize

    def rows(rewards):
        return [dict(deal=i, seating="a", seats=["ours", "theirs"] * 2,
                     rewards=[r, -r] * 2, hands=[[]] * 4, level=0, steps=[])
                for i, r in enumerate(rewards)]

    arms = {"x": [3, -1, 2, 0, 1], "y": [-3, 1, 1, -1, 0]}
    summary = summarize({"base": rows([0] * 5), **{k: rows(v) for k, v in arms.items()}}, samples=521)
    rng = np.random.default_rng(0)
    for key, scores in arms.items():
        picks = rng.integers(0, 5, size=(521, 5))
        expected = np.asarray(scores, dtype=float)[picks].sum(1) / 5
        assert summary[key]["paired_vs_base"]["ci95"] == list(np.percentile(expected, [2.5, 97.5]))


_root = os.environ.get("DANLM_ROOT", ".work/external/DanLM")
if os.path.isdir(_root) and _root not in sys.path:
    sys.path.insert(0, _root)


def test_style_arena_base_arm_is_the_standard_evaluation(tmp_path: Path):
    pytest.importorskip("danzero.engine.game")
    from eval.danlm import arena, batched_arena, style_arena
    from train.history_model import HistoryPolicyConfig, checkpoint_payload, fresh_player, \
        save_history_checkpoint

    if not (arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT).is_file():
        pytest.skip("DanLM checkpoint not present")
    config = HistoryPolicyConfig(width=32, layers=2, heads=4, response_mode="auxiliary")
    actor, critic = fresh_player(config, seed=1)
    path = tmp_path / "random.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=1))
    directions = tmp_path / "d.npz"
    np.savez(directions, **directions_from_root(np.eye(actor.config.state_width, dtype=np.float32), [1]))
    out = tmp_path / "out"
    style_arena.main(["run", "--checkpoint", str(path), "--directions", str(directions),
                      "--arms", "base", "s01:1.0", "--deals", "2", "--device", "cpu",
                      "--workers", "1", "--slots", "4", "--output-dir", str(out)])
    plain = batched_arena.run_duplicate(str(path), 2, 2026111001, arena.DEFAULT_DANLM_CHECKPOINT,
                                        1, 0.5, device="cpu", slots=4, bootstrap_samples=50)
    base = json.loads((out / "base.json").read_text())
    assert base["per_deal"] == plain["per_deal"]          # the log changes nothing
    steered = json.loads((out / "s01-a1.json").read_text())
    assert steered["steer"]["name"] == "s01" and steered["steer"]["alpha"] == 1.0
    with gzip.open(out / "s01-a1.moves.jsonl.gz", "rt") as source:
        rounds = [json.loads(line) for line in source]
    assert len(rounds) == 4 and all(len(r["hands"]) == 4 and r["steps"] for r in rounds)
    summary = style_arena.summarize(style_arena.load_moves([str(out)]), samples=20)
    assert summary["base"]["style"]["differ"] == 0.0
    assert summary["s01-a1"]["style"]["differ"] > 0.0     # a random actor, strongly steered
    with pytest.raises(SystemExit, match="Refusing"):
        style_arena.main(["run", "--checkpoint", str(path), "--arms", "base", "--deals", "2",
                          "--device", "cpu", "--workers", "1", "--output-dir", str(out)])
