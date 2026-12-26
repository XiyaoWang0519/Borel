"""The blind table must protect the assignment, the cards and the player's choice."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from unittest.mock import Mock

import gd
import pytest

from play import server
from play.server import PlayServer
from tests.support.play import blind_trial as blind_trial
from tests.support.play import new, play


def test_partner_can_match_one_opponent_but_arms_must_differ(trial, tmp_path, monkeypatch):
    partner = str(tmp_path / "secret-0.pt")
    other = str(tmp_path / "secret-1.pt")
    with pytest.raises(ValueError, match="distinct opponent"):
        PlayServer(partner, trial=(other, other))
    table = PlayServer(partner, trial=(other, partner), records=tmp_path / "shared")
    for arm in (0, 1):
        monkeypatch.setattr(server.secrets, "randbelow", lambda n: arm if n == 2 else 571)
        view = new(table, save=True, player="a" * 32)
        game = table.games[view["id"]]
        assert game.model is not game.rival
        assert game.model.stream is game.rival.stream
        assert (game.model.actor is game.rival.actor) == (arm == 1)
        assert game.record.data["arm"] == arm
        assert game.record.data["models"] == [trial.models[0], trial.models[1], trial.models[0]]
        while not view["result"]:
            view = play(table, view)
        assert game.model.decisions and game.rival.decisions


def test_private_by_default_and_cannot_use_model_endpoints(trial, tmp_path):
    assert trial.info() == {"trial": True, "model_brand": "Borel"}
    with pytest.raises(ValueError):
        trial.request("/api/new", {"save": "yes", "player": "a" * 32})
    with pytest.raises(ValueError):
        trial.request("/api/new", {"save": True, "player": "name@example.org"})
    v = new(trial, save=False)
    for path in ("hint", "insight", "mark"):
        assert trial.request("/api/" + path, {"id": v["id"], "since": v["event_count"]})[1] == 404
    while v["result"] is None:
        v = play(trial, v)
    assert v["marks"] is None and not (tmp_path / "records").exists()
    assert trial.request("/api/state", {"id": v["id"]})[0]["marks"] is None


def test_same_partner_both_arms_and_private_review(trial, tmp_path, monkeypatch, capsys):
    from play.trial import main, replay, summarize

    monkeypatch.setattr(server.secrets, "randbelow", lambda n: 0 if n == 2 else 571)
    v = new(trial, save=True, player="a" * 32)
    game = trial.games[v["id"]]
    assert game.rival is not game.model
    while not v["result"]:
        v = play(trial, v)
    assert v["marks"] == []
    assert game.rival.events_seen == game.model.events_seen
    assert game.rival.decisions and game.model.decisions
    moves = game.events
    before = len(moves)
    body = dict(id=game.id, since=before, marked=True)
    for event in (0, -1, True, before, next(i for i, e in enumerate(moves) if e.get("seat") == 0)):
        with pytest.raises(ValueError):
            trial.request("/api/mark", {**body, "event": event})
    i = next(i for i, e in enumerate(moves) if e.get("seat") in (1, 3) and not e["pass"])
    for marked in (True, True, False, True):
        reply, code = trial.request("/api/mark", {**body, "event": i, "marked": marked})
        assert code == 200 and reply["marks"] == ([i] if marked else [])
    assert len(moves) == before
    assert trial.request("/api/state", {"id": game.id})[0]["marks"] == [i]

    # The arm and the public stream last across rounds, including the tribute.
    v = play(trial, v)
    while not v["result"]:
        v = play(trial, v)
    assert v["marks"] == [i] and game.rival.events_seen == game.model.events_seen
    path, = (tmp_path / "records").glob("*.json")
    raw = path.read_text()
    assert "a" * 32 not in raw and game.id not in raw
    record = json.loads(raw)
    assert record["arm"] == 0 and len(record["rounds"]) == 2
    position = replay(record, i)
    assert position["seat"] == moves[i]["seat"]
    assert position["model"] == trial.models[1]
    monkeypatch.setattr("sys.argv", ["play.trial", str(path.parent), "--marks"])
    main()
    assert json.loads(capsys.readouterr().out) == {"file": path.name, **position}
    assert not {"seed", "player", "hands"} & position.keys()
    assert sorted(position["cards"]) == sorted(gd.card_str(c) for c in moves[i]["cards"])
    assert replay(record)["rounds"] == 2
    assert summarize([record])["match"]["paired_players"] == 0

    monkeypatch.setattr(server.secrets, "randbelow", lambda n: 1 if n == 2 else 571)
    other = trial.games[new(trial, save=True, player="a" * 32)["id"]]
    assert other.model.actor is game.model.actor and other.rival.actor is not game.rival.actor
    assert other.model.stream is not game.model.stream
    reports = [json.loads(p.read_text()) for p in path.parent.glob("*.json")]
    assert {r["arm"] for r in reports} == {0, 1}
    assert summarize(reports)["players"] == 1
    record["engine"] = "changed"
    with pytest.raises(ValueError, match="engine"):
        replay(record)


def test_marked_replay_reads_one_prefix_and_preserves_each_view(tmp_path, monkeypatch, capsys):
    from play.trial import Record, main, move, replay

    record = Record(tmp_path, "player", ["partner", "a", "b"], 1, 571)
    engine, state = PlayServer.new_engine(), gd.MatchState()
    engine.new_match(state, record.data["seed"])
    for index in range(1, 13):
        action = engine.legal_actions(state)[engine.greedy(state)]
        record.data["actions"].append([index, state.to_move, move(action)])
        engine.apply(state, action)
    marks = [i for i, seat, _ in record.data["actions"] if seat]
    record.data["marks"] = [marks[-1], marks[1], marks[0], marks[1]]
    # A saved prefix suffices. A broken tail must only affect a full verification.
    record.data["actions"].append([13, -1, []])
    record.save()
    expected = [dict(file=record.path.name, **replay(record.data, i)) for i in record.data["marks"]]
    monkeypatch.setattr("sys.argv", ["play.trial", str(record.path), "--marks"])
    create = Mock(wraps=PlayServer.new_engine)
    monkeypatch.setattr(PlayServer, "new_engine", create)
    main()
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == expected
    create.assert_called_once_with()
    with pytest.raises(ValueError, match="wrong seat"):
        replay(record.data)
    record.data["actions"].pop()
    record.data["marks"].append(123)
    record.save()
    with pytest.raises(ValueError, match="missing event"):
        main()
    record.data["marks"] = None
    record.save()
    with pytest.raises(ValueError, match="invalid marks"):
        main()


def test_replay_does_not_import_model_runtime():
    from tests.support.isolated import run_isolated

    run_isolated("""
        from play.trial import replay, engine_digest
        record = dict(version=1, engine=engine_digest(), seed=123, actions=[], rounds=[], marks=[])
        assert replay(record) == dict(rounds=0, actions=0, marks=[])
    """, blocked_packages={"torch"}, blocked_modules=set())


def test_capacity_replacement_and_expiration(trial):
    a, b = new(trial), new(trial)
    with pytest.raises(ValueError, match="牌桌已满"):
        trial.new_game()
    assert set(trial.games) == {a["id"], b["id"]}
    trial.games[a["id"]].active = 1
    with pytest.raises(ValueError):
        trial.new_game({"replace": a["id"], "since": a["event_count"]})
    trial.games[a["id"]].active = 0
    c = new(trial, replace=a["id"], since=a["event_count"])
    assert set(trial.games) == {b["id"], c["id"]}
    trial.games[c["id"]].touched -= 3600
    assert trial.request("/api/state", {"id": c["id"]})[1] == 404
    assert new(trial)["id"] != c["id"]


def test_failed_redeal_keeps_old_table_and_creates_no_assignment(trial, monkeypatch):
    original = new(trial)
    before = trial.games[original["id"]]
    trial.tables = 1

    def fail(self):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(server.Game, "advance", fail)
    with pytest.raises(RuntimeError):
        trial.new_game(dict(replace=before.id, since=len(before.events), save=True, player="a" * 32))
    assert trial.games == {before.id: before}
    assert not list(trial.records.glob("*.json"))
    assert trial.request("/api/state", {"id": before.id})[1] == 200


def test_new_table_never_moves_the_weights_of_a_running_game(trial, monkeypatch):
    a = trial.games[new(trial)["id"]]
    prefix = a.model.events_seen

    def moved(*args, **kwargs):
        raise AssertionError("moved shared weights")

    monkeypatch.setattr(a.model.actor, "to", moved)
    b = trial.games[new(trial)["id"]]
    assert a.model.actor is b.model.actor and a.model.events_seen == prefix
    assert a.model.stream is not b.model.stream


def test_table_reserved_before_inference_and_released_on_failure(trial, monkeypatch):
    trial.tables = 1
    entered, finish = threading.Event(), threading.Event()

    def fail(self):
        entered.set()
        assert finish.wait(5)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(server.Game, "advance", fail)
        first = pool.submit(trial.new_game)
        try:
            assert entered.wait(3)
            with pytest.raises(server.TableFull):
                trial.new_game()
        finally:
            finish.set()
        with pytest.raises(RuntimeError, match="interrupted"):
            first.result()
    assert not trial.games and trial.creating == 0
    assert new(trial)["id"] in trial.games


def test_blind_http_view_has_no_remote_assets_or_model_details(trial, capsys):
    trial.tables = 1
    httpd = server.TableHTTPServer(("127.0.0.1", 0), server.make_handler(trial))
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    client = HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)

    def request(path, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        client.request("POST" if origin else "GET", path, "{}" if origin else None, headers)
        result = client.getresponse()
        return result.status, result.read()

    try:
        code, page = request("/")
        assert code == 200 and b"https://" not in page and b"secret-" not in page
        assert json.loads(request("/api/info")[1]) == trial.info()
        assert request("/api/new", "https://other.example")[0] == 403
        here = f"http://127.0.0.1:{httpd.server_port}"
        assert request("/api/new", here)[0] == 200
        assert request("/api/new", here)[0] == 429
        assert "127.0.0.1" not in capsys.readouterr().err
    finally:
        client.close()
        httpd.shutdown()
        thread.join()
        httpd.server_close()


def test_player_weight_and_dropout():
    from play.trial import summarize

    def result(player, arm, winner):
        rounds = [] if winner is None else [[winner, 2, winner]]
        return dict(player=player, arm=arm, models=["p", "a", "b"], engine="e", rounds=rounds,
                    marks=[], version=1)

    data = [result("regular", 0, 0)] * 50 + [result("regular", 1, 1),
            result("new", 0, 1), result("new", 1, 0), result("gone", 0, None)]
    s = summarize(data)
    assert s["players"] == 3 and s["started"] == [52, 2]
    assert s["match"]["completed"] == [51, 2]
    assert s["match"]["paired_players"] == 2
    assert s["match"]["paired_difference"] == 0
    assert s["first_round"]["human_win_rate"] == [0.5, 0.5]
    assert summarize([data[0]])["match"]["paired_difference"] is None
    with pytest.raises(ValueError):
        summarize([*data, {**data[0], "models": ["p", "c", "b"]}])


def test_combined_table_routes_by_match_and_keeps_consent_local(trial, tmp_path):
    practice = PlayServer(str(tmp_path / "secret-1.pt"))
    table = server.CombinedTable(practice, trial)
    assert table.info() == {"combined": True, "model_brand": "Borel"}
    for body in ({}, {"mode": "practice", "save": True}, {"mode": "unknown"}):
        with pytest.raises(ValueError):
            table.request("/api/new", body)
    ordinary, code = table.request("/api/new", {"mode": "practice"})
    assert code == 200 and ordinary["model"] == "secret-1"
    query = dict(id=ordinary["id"], since=ordinary["event_count"], mode="trial")
    assert table.request("/api/hint", query)[1] == 200
    assert table.request("/api/mark", query)[1] == 404
    blind = new(table, mode="trial")
    query = dict(id=blind["id"], since=blind["event_count"], mode="practice")
    for endpoint in ("hint", "insight", "mark"):
        assert table.request("/api/" + endpoint, query)[1] == 404
    restored, code = table.request("/api/state", query)
    assert code == 200 and restored["trial"] and "model" not in restored
    assert not trial.records.exists()
    saved = new(table, mode="trial", save=True, player="b" * 32,
                replace=blind["id"], since=blind["event_count"])
    assert saved["marks"] == [] and trial.records.exists()
    again, code = table.request("/api/new", dict(mode="practice", replace=saved["id"],
                                                 since=saved["event_count"]))
    assert code == 200 and again["model"] == ordinary["model"] and not trial.games
