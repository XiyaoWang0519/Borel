"""Local WSGI contract and bounded parallel decisions for the hosted table."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest

from play.public import Application, Limits
from play.server import CombinedTable, PlayServer
from tests.support.play import blind_trial as blind_trial


@pytest.fixture
def app(trial, tmp_path):
    practice = PlayServer(str(tmp_path / "secret-0.pt"), share_partner=trial)
    assert practice.policy is trial.policy
    practice.strict_capacity = True
    practice.tables = 1
    return Application(CombinedTable(practice, trial, workers=2), "table.example")


def request(app, path, body=None, **changes):
    data = json.dumps(body).encode() if body is not None else b""
    env = {"REQUEST_METHOD": "POST" if data else "GET", "PATH_INFO": path,
           "HTTP_HOST": "table.example", "HTTP_ORIGIN": "https://table.example",
           "CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(data)),
           "wsgi.input": BytesIO(data), "HTTP_X_TABLE_CLIENT": "192.0.2.1", **changes}
    response = []
    result = b"".join(app(env, lambda status, headers: response.extend([status, dict(headers)])))
    status, headers = response
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    if headers["Content-Type"].startswith("application/json"):
        assert headers["Cache-Control"] == "no-store"
        result = json.loads(result)
    return int(status[:3]), result


def test_only_public_files_and_same_origin_requests(app):
    assert b"https://" not in request(app, "/")[1]
    assert request(app, "/healthz") == (200, {"ready": True})
    assert request(app, "/api/info")[1]["limited"]
    for path in ("/records", "/server.py", "/models/theorem.pt", "/.git/config"):
        assert request(app, path)[0] == 404
    for changes in ({"HTTP_HOST": "other.example"}, {"HTTP_ORIGIN": ""},
                    {"HTTP_ORIGIN": "https://other.example"}, {"CONTENT_TYPE": "text/plain"}):
        assert request(app, "/api/new", {}, **changes)[0] == 403
    assert request(app, "/api/new", {}, CONTENT_LENGTH="16385")[0] == 413
    assert request(app, "/api/new", [1])[0] == 400
    assert not app.table.blind.games


def test_burst_limit_refill_and_ipv6_prefix(monkeypatch):
    now = 1000
    monkeypatch.setattr("play.public.time.monotonic", lambda: now)
    limits = Limits()
    for _ in range(4):
        assert limits.allow("2001:db8::1", True)
    assert not limits.allow("2001:db8::2", True)
    assert limits.allow("2001:db8::1", False)
    assert limits.allow("2001:db8:1::1", True)
    now += 15
    assert limits.allow("2001:db8::2", True)
    assert not limits.allow("2001:db8::1", True)


def test_practice_capacity_and_switch(app):
    path = "/api/new"
    code, practice = request(app, path, {"mode": "practice"})
    assert code == 200
    assert request(app, path, {"mode": "practice"})[0] == 429
    repl = {"replace": practice["id"], "since": practice["event_count"]}
    code, blind = request(app, path, dict(repl, mode="trial", save=False))
    assert code == 200 and blind["trial"] and "model" not in blind
    assert not app.table.practice.games and not app.table.blind.records.exists()
    assert request(app, "/api/insight", {"id": blind["id"]})[0] == 404
    assert request(app, path, {"mode": "practice"})[0] == 200
    assert request(app, path, {"mode": "trial"})[0] == 429
    assert request(app, "/api/state", {"id": blind["id"]})[0] == 200


def test_two_decisions_can_overlap_without_a_third(app):
    gate = app.table.practice.lock
    assert gate is app.table.blind.lock
    ready = threading.Barrier(3)
    done = threading.Event()

    def hold():
        with gate:
            ready.wait(timeout=5)
            assert done.wait(timeout=5)

    with ThreadPoolExecutor(2) as pool:
        pending = [pool.submit(hold) for _ in range(2)]
        try:
            ready.wait(timeout=5)
            assert not gate.acquire(blocking=False)
        finally:
            done.set()
        for task in pending:
            task.result()


def test_process_games_match_scalar_across_rounds(trial, tmp_path):
    from play.inference import BlindInference
    from play.server import Game

    def run(seed):
        game = Game(trial, seed, trial.rivals[0] if seed % 2 else trial.policy)
        for round_no in range(2):
            if round_no:
                game.next_round()
            while not game.last_result:
                actions = game.engine.legal_actions(game.state)
                action = actions[game.engine.greedy(game.state)]
                game.human_play(list(action.cards), 0)
        return game.events

    seeds = (571, 572)
    expected = [run(seed) for seed in seeds]
    trial.inference = BlindInference([trial.policy, trial.rivals[0]],
                                     [tmp_path / "secret-0.pt", tmp_path / "secret-1.pt"], 2)
    try:
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(run, seeds)) == expected
    finally:
        trial.inference.close()


def test_incremental_matches_whole_turn_and_rejects_retries(trial, monkeypatch):
    from tests.support.play import new, play

    monkeypatch.setattr("play.server.secrets.randbelow", lambda n: 0 if n == 2 else 571)
    whole = new(trial, save=False)
    part = new(trial, save=False, incremental=True)
    requests = 0
    while True:
        while part["more"]:
            assert not part["pending"] and not part["result"]
            query = dict(id=part["id"], since=part["event_count"])
            restored, code = trial.request("/api/state", query)
            assert code == 200 and restored["more"] and not restored["events"]
            part, code = trial.request("/api/continue", query)
            assert code == 200 and part["events"]
            ai = [e for e in part["events"] if e["kind"] == "play" and e["seat"] != 0]
            assert len(ai) == 1 and "forced" not in ai[0]
            stale, code = trial.request("/api/continue", query)
            assert code == 409 and stale["stale"] and stale["events"] == part["events"]
            requests += 1
        assert trial.games[whole["id"]].events == trial.games[part["id"]].events
        assert whole["pending"] == part["pending"]
        if whole["result"]:
            break
        whole, part = play(trial, whole), play(trial, part)
    assert requests > 0 and part["result"] == whole["result"]
    with pytest.raises(ValueError, match="No pending"):
        trial.request("/api/continue", dict(id=part["id"], since=part["event_count"]))
