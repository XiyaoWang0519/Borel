"""Replay each stored game and every divergent suffix, then resample whole deals."""

import gzip
import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
E = Path("docs/reports/data/borel2-endgame-2026-12-29")
P = Path("docs/reports/data/borel2-passes-2026-12-29")
sys.path[:0] = [str(P), str(E)]
from check_endings import choices
from recheck import check_deals

N = 256
ARMS = ("hard", "soft", "pair")
KEYS = [f"{a}-{s}" for a in ARMS for s in range(3101, 3104)]
ACTOR = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"
POLICY = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"


def read(name):
    return json.loads(gzip.decompress((D / name).read_bytes()))


def score(order, team):
    assert sorted(order) == list(range(4))
    return (1 if order[0] % 2 == team else -1) * (4 - order.index((order[0] + 2) % 4))


def replay(g, part, changes):
    import gd
    from rounds import eligible
    from select_endings import engine

    from eval.duplicate import deal_set_sha256, generate_deals
    from infra.history_artifacts import engine_digest

    e = engine()
    assert engine_digest() == g["engine"]
    deals = generate_deals(N, g["seed"])
    assert deal_set_sha256(deals) == g["hash"]
    num = 0
    team_deals = set()
    for j, (deal, game) in enumerate(zip(deals, g["rows"], strict=True)):
        s = gd.MatchState()
        e.set_deal(s, deal)
        picks = iter(game["picks"])
        step = 0
        while s.phase == gd.Phase.Play:
            legal = e.legal_actions(s)
            k = 0 if len(legal) == 1 and legal[0].is_pass else next(picks)
            if eligible(s, legal):
                num += 1
                team_deals.add((j, s.to_move % 2))
            for team, (at, path, order, pay) in changes.get((game["i"], step), []):
                assert (
                    at == step
                    and s.to_move % 2 == team
                    and eligible(s, legal)
                    and k != path[0]
                )
                b = gd.MatchState.deserialize(s.serialize())
                for action in path:
                    assert b.phase == gd.Phase.Play and 0 <= action < len(
                        e.legal_actions(b)
                    )
                    e.apply(b, e.legal_actions(b)[action])
                assert b.phase == gd.Phase.RoundEnd
                res = e.end_round(b)
                assert list(res.order) == order and res.seat_return[team] == pay
            assert 0 <= k < len(legal)
            e.apply(s, legal[k])
            step += 1
        assert next(picks, None) is None and s.phase == gd.Phase.RoundEnd
        assert list(e.end_round(s).order) == game["order"]
        assert all(at < step for i, at in changes if i == game["i"])
    return num, len(team_deals)


def training(seen):
    previous = Path("docs/reports/data/borel2-short-search-2026-12-29")
    lines = changes = informative = clear = count = 0
    with (
        zipfile.ZipFile(previous / "games.zip") as games,
        zipfile.ZipFile(previous / "four.zip") as roots,
    ):
        for part in range(20001, 20017):
            filename = f"part-{part}.json.gz"
            record = json.loads(gzip.decompress(games.read("draw/" + filename)))
            assert record["policy"] == POLICY and record["file"] == ACTOR
            check_deals(part, record, seen)
            tasks = json.loads(gzip.decompress(roots.read(filename)))["rows"]
            labels = read(f"labels-{part}.json.gz")
            for item, label in zip(tasks, labels, strict=True):
                q = item["q"]
                assert q["i"] == label["i"] and len(label["p"]) == q["worlds"]
                p = np.asarray(label["p"])
                v = np.asarray(label["r"]).reshape(q["worlds"], q["legal"])
                assert (
                    (p > 0).all()
                    and np.isclose(p.sum(), 1)
                    and np.isin(abs(v), [1, 2, 3]).all()
                )
                values = p @ v
                np.testing.assert_allclose(values, label["v"], atol=1e-10)
                baseline = item["record"]["baseline"]
                gain = values.max() - values[baseline]
                changes += int(gain > 1e-8)
                clear += int(gain >= 0.1)
                informative += int(np.ptp(values) > 1e-8)
                lines += v.size
                count += 1
    print(
        "training cases, branches, informative, corrections, >=0.1",
        count,
        lines,
        informative,
        changes,
        clear,
    )
    metrics = json.loads((D / "trained.json").read_text())
    assert count == 1099 and set(metrics) == set(KEYS)
    for k in KEYS:
        m = metrics[k]
        assert (m["n"], m["informative"], m["mistakes"]) == (
            count,
            informative,
            changes,
        )
        print(
            k,
            "corrected, swaps, expected gain",
            m["learned"],
            m["swaps"],
            round(m["learned_gain"], 6),
        )


def full(verify):
    out = np.zeros((2048, 2, len(KEYS)))
    first = np.zeros_like(out)
    swapped = np.zeros_like(out, dtype=bool)
    totals = np.zeros(2, dtype=int)
    seen = set()
    training(seen)
    with zipfile.ZipFile(P / "rounds.zip") as games:
        for part in range(1, 64):
            draw = json.loads(
                gzip.decompress(games.read(f"draw/part-{part:02d}.json.gz"))
            )
            check_deals(part, draw, seen)
    for part in range(20017, 20025):
        g = read(f"part-{part}.json.gz")
        assert g["policy"] == POLICY and g["file"] == ACTOR
        check_deals(part, g, seen)
        log = read(f"played-{part}.json.gz")
        assert log["keys"] == KEYS
        changes = {}
        for i, team, results in log["changes"]:
            assert i // N == part and team in (0, 1)
            before = g["rows"][i % N]
            assert before["i"] == i and score(before["order"], 0) == before["net"]
            for tag, row in results.items():
                at, path, order, pay = row
                assert score(order, team) == pay
                changes.setdefault((i, at), []).append((team, row))
                ix = (i - 20017 * N, team, KEYS.index(tag))
                assert not swapped[ix]
                swapped[ix] = True
                out[ix] = pay - score(before["order"], team)
                first[ix] = int(order[0] % 2 == team) - int(
                    before["order"][0] % 2 == team
                )
        expected = (log["eligible"], log["team_deals"])
        totals += expected
        if verify:
            assert replay(g, part, changes) == expected
    assert len(seen) == 4096 + 2048 + 16128
    print("opportunities,team-deals", totals)
    print(
        "per seed in method order: changed,better,worse,first delta,sum",
        swapped.sum((0, 1)),
        (out > 0).sum((0, 1)),
        (out < 0).sum((0, 1)),
        first.sum((0, 1)),
        out.sum((0, 1)),
    )
    return out.mean(1)


def transfer():
    log = read("transfer.json.gz")
    assert log["keys"] == KEYS and len(log["rows"]) == 4212
    selected = iter(log["rows"])
    results = []
    with zipfile.ZipFile(E / "played.zip") as src:
        for part in range(1, 64):
            data = json.loads(gzip.decompress(src.read(f"played-{part:02d}.json.gz")))
            assert data["actor"] == ACTOR
            for q, r in zip(data["questions"]["rows"], data["table"], strict=True):
                i, b, *moves = next(selected)
                assert (
                    i == q["i"]
                    and len(moves) == 9
                    and all(0 <= k < q["legal"] for k in moves)
                )
                old, _, t, _, values, _, _, lines = choices(q, r)
                assert old == b
                actual = lines[r["truth"]]
                results.append(
                    [
                        actual[moves] - actual[b],
                        np.array(moves) != b,
                        (np.array(moves) == t) & (b != t),
                        np.full(9, b != t),
                        np.full(9, actual[t] - actual[b]),
                        values[moves] - values[b],
                    ]
                )
    assert next(selected, None) is None
    x = np.array(results)
    print(
        "transfer changed,teacher hits,teacher changes,teacher levels,expected gain",
        x[:, 1:].sum(0),
    )
    print(
        "transfer better,worse,sum",
        (x[:, 0] > 0).sum(0),
        (x[:, 0] < 0).sum(0),
        x[:, 0].sum(0),
    )
    print("teacher helped, student also helped", ((x[:, 4] > 0) & (x[:, 0] > 0)).sum(0))
    print("teacher stayed, student hurt", ((x[:, 3] == 0) & (x[:, 0] < 0)).sum(0))
    return x[:, 0]


def summary(y):
    m = y.reshape(len(y), 3, 3)
    print("per seed means", m.mean(0))
    a = m.mean(-1)
    rng = np.random.default_rng(20261231)
    for j, k in [(0, None), (1, None), (2, None), *combinations(range(3), 2)]:
        d = a[:, j] if k is None else a[:, j] - a[:, k]
        values, counts = np.unique(d, return_counts=True)
        sims = rng.multinomial(len(d), counts / len(d), size=50000) @ values / len(d)
        interval = np.quantile(sims, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6])
        print(
            ARMS[j],
            "-",
            ARMS[k] if k is not None else "base",
            np.round([d.mean(), *interval], 7),
            np.count_nonzero(d),
        )


if __name__ == "__main__":
    assert __debug__
    summary(full("--replay" in sys.argv))
    summary(transfer())
