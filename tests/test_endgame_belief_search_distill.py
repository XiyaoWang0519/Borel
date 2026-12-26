"""CPU contracts for own-belief continuations and offline actor training."""
import json

import gd
import numpy as np
import pytest
import torch

from eval.endgame_belief_search import Config, Parent, calibration, decide, rollout
from eval.lineage_eval import evaluate
from tests.support.models import BASE, make_checkpoint
from train.borel3.model import Borel3Config
from train.borel3.play import Table, make_engine
from train.borel3.ppo import Trainer, TrainConfig, load_actor
from train.search_distill import collect, objective, train

pytestmark = pytest.mark.usefixtures("single_thread")


@pytest.fixture(params=[2, 3])
def checkpoint(request, tmp_path):
    if request.param == 2:
        return make_checkpoint(tmp_path, **BASE, aux_heads="belief")[0]
    path = tmp_path / "borel3.pt"
    Trainer(Borel3Config(width=32, head_dim=16, move_width=16), TrainConfig()).save(path)
    return path


def root():
    engine = make_engine()
    table = Table.new(engine, 101)
    rng = np.random.default_rng(70)
    history = []
    while table.state.phase == gd.Phase.Play:
        legal = engine.legal_actions(table.state)
        if len(legal) > 1 and sum(len(table.state.hand(i)) for i in range(4)) <= 20:
            break
        move = legal[int(rng.integers(len(legal))) if len(legal) > 1 else 0]
        history.append(move)
        table.play(engine, move)
    state = table.state
    seats = [s for s in range(4) if s != state.to_move and len(state.hand(s)) == 4]
    a, b = seats[:2]
    assert state.hand(a) != state.hand(b)

    def replay(swap):
        t = Table.new(engine, 101)
        deal = gd.DealSpec()
        deal.leader, deal.level = t.state.to_move, t.state.level
        deal.team_levels, deal.owner = t.state.levels, t.state.owner
        hands = [state.hand(i) for i in range(4)]
        if swap:
            hands[a], hands[b] = hands[b], hands[a]
        deal.hands = [hands[i] + state.played(i) for i in range(4)]
        engine.set_deal(t.state, deal)
        for move in history:
            t.play(engine, move)
        return t

    return engine, replay(False), replay(True)


def test_invariance_conservation_and_serial_parity(checkpoint):
    engine, table, swapped = root()
    state, other = table.state, swapped.state
    legal = engine.legal_actions(state)
    parent = Parent(checkpoint, "cpu", 1)
    cfg = Config(top_k=2, worlds=2, max_gap=1, depth=1)
    seat = state.to_move
    assert any(other.hand(i) != state.hand(i) for i in range(4))
    for x, y in zip(table.stream.arrays(), swapped.stream.arrays(), strict=True):
        np.testing.assert_array_equal(x, y)
    assert np.array_equal(other.observation(seat), state.observation(seat))
    worlds, replay = [], []
    row = decide(parent, cfg, engine, table, legal, 20, samples=worlds)
    assert row == decide(parent, cfg, engine, swapped,
                         engine.legal_actions(other), 20, samples=replay)
    assert [w.serialize() for w in worlds] == [w.serialize() for w in replay]
    assert row["active_players"] == 4 and len(worlds) == cfg.worlds
    for w in worlds:
        assert w.hand(seat) == state.hand(seat)
        assert all(len(w.hand(i)) == len(state.hand(i)) for i in range(4))
        assert sorted(c for i in range(4) for c in w.hand(i) + w.played(i)) == sorted(list(range(54)) * 2)
    moves = row["candidates"]
    serial = np.array([[rollout(parent, engine, table, legal, [w], [a]).item()
                        for a in moves] for w in worlds])
    np.testing.assert_array_equal(rollout(parent, engine, table, legal, worlds, moves), serial)
    np.testing.assert_array_equal(row["q_search"], serial.mean(0))
    target = np.array(row["pi_parent"])[moves] * np.exp(serial.mean(0) / cfg.tau)
    np.testing.assert_allclose(row["pi_search"], target / target.sum())
    assert "candidates" not in decide(parent, Config(max_cards=10), engine, table, legal, 20)


def test_calibration_reserves_known_copies():
    obs = np.zeros(1849)
    obs[108:112] = 1
    obs[648 + 2] = obs[676 + 2] = obs[704] = 1
    obs[1687] = 1
    prior = np.ones((54, 3))
    prior[1, 0] = 20
    w = calibration(obs, prior)
    assert not w[0].any() and w[1, 0] > w[2, 0]
    np.testing.assert_allclose(w.sum(0), [1, 2, 0], atol=1e-6)


def test_kl_and_ce_scopes():
    rows = [dict(pi_parent=[.5, .5], baseline=0, choice=1, candidates=[0, 1],
                 override=True, pi_search=[.2, .8]), dict(pi_parent=[.5, .5])]
    logp = torch.tensor([.8, .2, .6, .4]).log()
    for arm, target in [("control", [1., 0.]), ("hard", [0., 1.]), ("soft", [.2, .8])]:
        loss, _ = objective(rows, logp, arm, 2.)
        expected = -torch.dot(logp[:2], torch.tensor(target)) + (.5 * (np.log(.5) - logp)).sum()
        torch.testing.assert_close(loss, expected)


def test_collect_distill_reload(checkpoint, tmp_path):
    data = tmp_path / "labels"
    manifest = collect(checkpoint, data, Config(worlds=2, top_k=2, depth=1, max_cards=14, max_gap=1),
                       matches=2, val_matches=1, seed=42, device="cpu", round_limit=1)
    first, second = manifest["shards"]
    assert first["match"] != second["match"] and first["split"] != second["split"]
    assert first["decisions"] > first["searched"] > 0
    for arm in ("control", "soft"):
        output = tmp_path / arm
        path = train(checkpoint, data, output, arm=arm, device="cpu", freeze_early_rounds=arm == "soft")
        metrics = json.loads((output / "metrics.json").read_text())["epochs"][0]
        assert np.isfinite(metrics["val"]["kl"])
        if path.name == "policy.actor.pt":
            assert evaluate(path, checkpoint, 1, 42)["excluded_deals"] == 0
        else:
            assert load_actor(path).config.width == 32
            if arm == "soft":
                assert evaluate(path, checkpoint, 1, 42, borel3_depth=1)["excluded_deals"] == 0
        assert Parent(path, "cpu", 1).identity != manifest["model"]
    with (data / first["file"]).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="corrupt"):
        train(checkpoint, data, tmp_path / "bad", arm="hard", device="cpu")
