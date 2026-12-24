"""Small endgames and blind tables for local and hosted play."""
from __future__ import annotations

import json

import gd
import pytest

from play.server import PlayServer
from tests.helpers import tiny_config
from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint


def deal(hands, prev=None):
    spec = gd.DealSpec()
    spec.hands = hands
    spec.level = 5
    spec.leader = 0
    if prev:
        spec.prev_order = prev
    return spec


@pytest.fixture(name="trial")
def blind_trial(tmp_path, single_thread):
    paths = [tmp_path / f"secret-{i}.pt" for i in range(3)]
    for i, path in enumerate(paths):
        actor, critic = fresh_player(tiny_config(heads=2), seed=i)
        save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=i))
    return PlayServer(str(paths[0]), trial=tuple(map(str, paths[1:])),
                      records=tmp_path / "records", tables=2)


def new(trial, **args):
    view, code = trial.request("/api/new", args)
    assert code == 200 and view["trial"] and view["id"]
    assert not {"model", "seed", "arm", "player", "opponent"}.intersection(view)
    assert "secret-" not in json.dumps(view)
    return view


def play(trial, view):
    game = trial.games[view["id"]]
    body = dict(id=game.id, since=view["event_count"])
    if view["pending"]:
        actions = game.engine.legal_actions(game.state)
        action = actions[game.engine.greedy(game.state)]
        body["cards"] = list(action.cards)
        body["reading"] = 0
        path = "/api/play"
    else:
        path = "/api/next"
    result, code = trial.request(path, body)
    assert code == 200 and result["ok"] and "arm" not in result
    return result
