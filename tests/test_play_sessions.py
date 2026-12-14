"""Information and turn boundaries of the same table API used by the web client."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import threading

import gd
import numpy as np
import pytest

from eval.history_policy import HistoryPolicy
from play.server import Game, PlayServer, RANKS
from play.ttigd_predictions import projected_hands
from tests.helpers import tiny_actor
from tests.test_play_support import deal


@pytest.mark.skipif(not shutil.which("node"), reason="web logic needs Node.js")
def test_table_client():
    subprocess.run(["node", "tests/play_client.cjs"], cwd=Path(__file__).resolve().parents[1], check=True)


@pytest.fixture
def table(single_thread):
    server = PlayServer.__new__(PlayServer)
    server.policy = HistoryPolicy(tiny_actor(heads=2, aux_heads="belief,outcome,lead"))
    server.games_lock, server.lock = threading.Lock(), threading.Lock()
    server.win_mapping = None
    server.model_name = server.model_brand = "test"
    game = Game(server, seed=7)
    server.games = {game.id: game}
    return game


@pytest.mark.parametrize("faces,label", [("H7", "单张"), ("H7 H7", "对子")])
def test_wild_declaration_is_unambiguous_from_hint_to_public_record(table, faces, label):
    table.engine.set_deal(table.state, deal([gd.cards(h) for h in ("H7 H7 S3", "S4", "S8 D2", "S6")]))
    table.model.start_match()
    table.events.clear()
    body = dict(id=table.id, since=0, cards=gd.cards(faces))
    prompt, status = table.server.request("/api/play", body)
    assert status == 200 and not prompt["ok"] and prompt["event_count"] == 0
    options = {o["label"]: o["index"] for o in prompt["choose"]}
    assert set(options) == {f"{label} {rank}" for rank in RANKS}
    # The short hands here are for engine move tests; the full-deck projection
    # contract is tested separately.
    table.model.actor = tiny_actor(heads=2).eval()
    assert {h["type"] for h in table.hints() if h["cards"] == body["cards"]} == set(options)
    view, status = table.server.request("/api/play", dict(body, reading=options[f"{label} 5"]))
    assert status == 200 and view["events"][0]["type"] == f"{label} 5"
    assert view["events"][1]["pass"] and "forced" not in view["events"][1]
    assert "seed" not in view


def test_two_clients_can_commit_a_turn_only_once(table):
    body = dict(id=table.id, since=len(table.events), cards=table.hints()[0]["cards"], reading=0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: table.server.request("/api/play", body), range(2)))
    assert sorted(status for _, status in responses) == [200, 409]
    first, stale = (next(r for r, code in responses if code == status) for status in (200, 409))
    assert first["ok"] and stale["stale"]
    assert first["events"] == stale["events"] and first["event_count"] == len(table.events)
    assert "seed" not in first and "seed" not in stale
    for path in ("/api/hint", "/api/insight", "/api/next"):
        assert table.server.request(path, body)[1] == 409
    assert table.server.request("/api/play", {"id": table.id, "cards": []})[1] == 409
    assert first["event_count"] == len(table.events)
    resumed, status = table.server.request("/api/state", {"id": table.id})
    assert status == 200 and resumed["events"] == table.events
    assert all("forced" not in e for e in resumed["events"] if e.get("seat") != 0)


def test_other_table_can_resume_while_inference_is_blocked(table, monkeypatch):
    server = table.server
    other = server.new_game()
    started, release = threading.Event(), threading.Event()

    def blocked():
        started.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(table, "hints", blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(server.request, "/api/hint", {"id": table.id})
        try:
            assert started.wait(3)
            view = pool.submit(server.request, "/api/state", {"id": other.id}).result(timeout=3)
            assert view[0]["id"] == other.id and view[1] == 200
        finally:
            release.set()
        assert pending.result()[0]["event_count"] == len(table.events)
    assert table.active == other.active == 0


def test_hands_reserve_public_cards_even_when_logits_disagree():
    deck = [c for c in range(53) for _ in range(2)]
    hands = [deck[:27], deck[27:52] + [53, 53], deck[52:79], deck[79:]]
    engine, state = gd.Engine(), gd.MatchState()
    engine.set_deal(state, deal(hands, prev=[0, 2, 1, 3]))
    obs = state.observation(0)
    logits = np.zeros((54, 3))
    logits[53, 2] = 20
    projected = projected_hands(logits, obs)
    assert projected[0]["projected_cards"].count("HR") == 2
    assert projected[0]["expected"]["HR"] == 2
    assert [len(s["projected_cards"]) for s in projected] == [27, 27, 27]


def test_public_transfer_reserves_one_copy_without_claiming_both():
    from play.ttigd_predictions import hidden_card_estimates

    counts = np.zeros(54)
    counts[[4, 7]] = 2
    known = np.zeros((54, 3), dtype=int)
    known[4, 0] = 1
    logits = np.zeros((54, 3))
    logits[4, 1] = 5
    hands = hidden_card_estimates(logits, counts, np.array([1, 2, 1]), known)
    card = gd.card_str(4)
    assert hands[0] == {"cards_left": 1, "expected": {card: 1}, "projected_cards": [card]}
    assert card in hands[1]["projected_cards"]


def test_registry_does_not_evict_active_games(table, monkeypatch):
    from play import server

    monkeypatch.setattr(server, "MAX_GAMES", 1)
    table.active = 1
    with pytest.raises(ValueError, match="牌桌已满"):
        table.server.new_game()
    table.active = 0
    replacement = table.server.new_game()
    assert list(table.server.games) == [replacement.id]
    assert table.server.request("/api/state", {"id": table.id})[1] == 404
