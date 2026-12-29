"""Single-table Sketch games. Only decision_inputs changes between the two passes."""

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SOURCE = "c05fe2c6cc18806d911d8c6ec443c848668b911da2edc40e76ffa17d8947969d"
SKETCH = "6ee9ff34dfffe24e0c2175f3253a5edaf928669eccc9afa8273c3db506311a99"
MODEL = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"
OLD = "edd6ae460e7778aa4ae5290ac05ebcf8e3d5014c3cec57869d4ed0af0baedc2d"
NEW = "aa4d2113618325fdc7702ec35f789ba4c4723439820589bb751338a3c684d862"
GROUPS = 16


def deals(group):
    from eval.duplicate import make_deal

    rng = random.Random(3319300000 + 100 * group if group >= 0 else 3319290000)
    return [make_deal(rng, 0.5) for _ in range(4 if group >= 0 else 1)]


def files(before, player):
    import torch
    from eval import history_policy as hp
    from infra.history_artifacts import engine_digest, source_identity

    assert engine_digest() == ENGINE
    assert source_identity()["source_sha256"] == SOURCE

    def digest(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    assert [digest(p) for p in (before, hp.__file__, player)] == [OLD, NEW, SKETCH]
    spec = importlib.util.spec_from_file_location("eval._previous_policy", before)
    prior = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prior
    spec.loader.exec_module(prior)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy = hp.load_history_policy(player)
    assert policy.policy_id == MODEL and policy.heuristic_tribute and not policy.sample
    assert not policy.actor.training and all(
        p.device.type == "cpu" and p.dtype == torch.float32 for p in policy.actor.parameters()
    )
    return policy, (prior.HistoryPolicy.decision_inputs, hp.HistoryPolicy.decision_inputs)


def run_group(group, policy, methods):
    import gd
    import torch
    from eval.duplicate import play_round, deal_set_sha256

    games = deals(group)
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    actual = policy.select

    def record(engine, state, actions, rng):
        k = actual(engine, state, actions, rng)
        log.append([int(state.phase), int(state.to_move), len(actions), k])
        return k

    policy.select = record
    order = [group % 2, 1 - group % 2]
    output = [None, None]
    try:
        for arm in order:
            policy.decision_inputs = methods[arm].__get__(policy)
            rows = []
            start = time.monotonic_ns()
            begin = time.process_time_ns()
            for game in games:
                state = gd.MatchState()
                engine.set_deal(state, game)
                policy.start_match()
                log = []
                score = play_round(engine, state, (policy, policy))
                rows.append(
                    dict(
                        path=log,
                        events=policy.events_seen,
                        order=list(score.order),
                        reward=score.seat_return[0],
                        steps=score.decisions,
                    )
                )
            elapsed = time.process_time_ns() - begin
            wall = time.monotonic_ns() - start
            output[arm] = dict(ns=elapsed, wall=wall, games=rows)
    finally:
        del policy.select
        del policy.decision_inputs
    return dict(
        group=group,
        order=order,
        arms=output,
        deals=deal_set_sha256(games),
        runtime=[
            ENGINE,
            SOURCE,
            MODEL,
            str(torch.__version__),
            str(np.__version__),
            torch.get_num_threads(),
        ],
    )


def verify_path(game, row):
    import gd

    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.set_deal(state, game)
    count = events = 0
    while state.phase != gd.Phase.RoundEnd:
        opts = engine.legal_actions(state)
        if state.phase == gd.Phase.Play and len(opts) == 1 and opts[0].is_pass:
            k = 0
        else:
            phase, seat, n, k = row["path"][count]
            assert (phase, seat, n) == (int(state.phase), int(state.to_move), len(opts))
            if state.phase != gd.Phase.Play:
                assert k == engine.greedy(state)
            count += 1
        engine.apply(state, opts[k])
        events += 1
    result = engine.end_round(state)
    assert count == row["steps"] and events == row["events"]
    assert row["order"] == list(result.order) and result.seat_return[0] == row["reward"]


def verify(records, replay=False, pilot=False):
    expected = range(-1, 0) if pilot else range(GROUPS)
    metrics = dict(decisions=0, candidates=0, play=0, play_candidates=0, exchanges=0, events=0)
    for group, r in zip(expected, records, strict=True):
        assert r["group"] == group and r["order"] == [group % 2, 1 - group % 2]
        assert r["runtime"] == [ENGINE, SOURCE, MODEL, "2.16.0+cpu", "2.5.5", 1]
        assert len(bytes.fromhex(r["deals"])) == 32
        first, second = r["arms"]
        assert first["games"] == second["games"] and len(first["games"]) == (1 if pilot else 4)
        if replay:
            from eval.duplicate import deal_set_sha256

            current = deals(group)
            assert deal_set_sha256(current) == r["deals"]
        for i, g in enumerate(first["games"]):
            assert 0 < len(g["path"]) == g["steps"] <= g["events"] <= 2000
            assert sorted(g["order"]) == list(range(4))
            a, b, c, _ = g["order"]
            assert g["reward"] == (1 - 2 * (a % 2)) * (
                3 if a % 2 == b % 2 else 2 if a % 2 == c % 2 else 1
            )
            metrics["events"] += g["events"]
            for phase, seat, n, k in g["path"]:
                assert phase in [1, 2, 3] and seat in range(4) and 0 <= k < n
                metrics["decisions"] += 1
                metrics["candidates"] += n
                if phase == 3:
                    metrics["play"] += 1
                    metrics["play_candidates"] += n
                else:
                    metrics["exchanges"] += 1
            if replay:
                verify_path(current[i], g)
    if not pilot:
        idx = (
            np.random.default_rng(2026122996).integers(8, size=(10000, 2, 8)) * 2
            + np.arange(2)[None, :, None]
        )
        for key in ("ns", "wall"):
            x = np.array([[a[key] for a in r["arms"]] for r in records])
            assert x.shape == (16, 2) and x.dtype.kind == "i" and x.min() > 0
            a, b = x[idx].sum((1, 2)).T
            metrics[key] = dict(
                seconds=(x.sum(0) / 1e9).tolist(),
                saved=[
                    1 - x[:, 1].sum() / x[:, 0].sum(),
                    *np.quantile(1 - b / a, [0.025, 0.975]).tolist(),
                ],
            )
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--run", nargs=2, type=Path, metavar=("BEFORE", "SKETCH"))
    p.add_argument("--engine", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    assert __debug__
    if a.run:
        policy, methods = files(*a.run)
        warm = run_group(-1, policy, methods)
        verify([warm], True, True)
        if a.pilot:
            return
        with a.file.open("xb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as out:
                for i in range(GROUPS):
                    item = run_group(i, policy, methods)
                    out.write((json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n").encode())
                    out.flush()
                    print(i, flush=True)
    verify([json.loads(line) for line in gzip.decompress(a.file.read_bytes()).splitlines()], a.engine)


if __name__ == "__main__":
    main()
