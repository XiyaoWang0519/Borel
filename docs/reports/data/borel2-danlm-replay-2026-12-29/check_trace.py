"""Link the six local replays to the archived outcomes, optionally replay every action."""

import argparse
import gzip
import json
from pathlib import Path

RUNS = {
    "214/default": "214-trace",
    "216/default": "216-trace",
    "214/flip": "214-flip",
    "216/flip": "216-flip",
    "214/compatible": "mkl-214-trace",
    "216/compatible": "confirmed-216-trace",
}


def actions(trace):
    return [(r["seat"], r["phase"], r["play"]) for r in trace["decisions"]]


def replay(trace, deal):
    import gd

    def key(a):
        return [
            a.type,
            int(a.key),
            int(a.bomb_size),
            int(a.wilds),
            int(a.fh_pair_rank),
            list(map(int, a.cards)),
        ]

    ref = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    canon = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    ref.auto_pass = canon.auto_pass = False
    state = gd.MatchState()
    ref.set_deal(state, deal)
    indices = []
    for seat, phase, move in actions(trace):
        assert (int(state.to_move), int(state.phase)) == (seat, phase)
        legal = (ref if seat % 2 != trace["leg"] else canon).legal_actions(state)
        (index,) = (i for i, a in enumerate(legal) if key(a) == move)
        indices.append(index)
        ref.apply(state, legal[index])
    assert state.phase == gd.Phase.RoundEnd
    out = ref.end_round(state)
    assert (
        list(out.order) == trace["result"]["order"]
        and list(out.seat_return) == trace["result"]["returns"]
    )
    return indices


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rounds", type=Path)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--current", type=Path)
    ap.add_argument("--engine", action="store_true")
    args = ap.parse_args()
    assert __debug__
    if args.pack:
        source = {k: json.loads((args.pack / (v + ".json")).read_text()) for k, v in RUNS.items()}
        args.traces.write_bytes(
            gzip.compress(json.dumps(source, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
        )
    traces = json.loads(gzip.decompress(args.traces.read_bytes()))
    records = json.loads(gzip.decompress(args.rounds.read_bytes()))
    old = records["records"]["u16120"]
    new = records["records"]["replay"]
    assert old["policy_id"] == new["policy_id"] and old["checkpoint_id"] == new["checkpoint_id"]
    different = [
        (i, j)
        for i, (r, s) in enumerate(zip(old["legs"], new["legs"], strict=True))
        for j, (a, b) in enumerate(zip(r, s, strict=True))
        if a != b
    ]
    assert different == [(1059, 0)] and set(traces) == set(RUNS)
    base = traces["216/default"]
    f = traces["216/flip"]
    assert actions(base)[:5] == actions(f)[:5] and actions(base)[5] != actions(f)[5]
    if args.engine:
        from eval.danlm.pure_arena import generate_deals
        from infra.history_artifacts import engine_digest

        assert engine_digest() == records["common"]["engine_digest"]
        deal = generate_deals(1060, 2026111001, 0.5)[-1]
    results = {}
    for k, t in traces.items():
        v, mode = k.split("/")
        assert t["torch"] == "2." + v[1:] + ".0+cpu"
        assert (
            t["deal"] == 1059 and t["leg"] == 0 and t["seed"] == records["common"]["seed"] == 2026111001
        )
        assert t["source"] == old["source_sha256"] and t["engine"] == records["common"]["engine_digest"]
        assert t["policy"] == old["policy_id"] and t["checkpoint"] == old["checkpoint_id"]
        assert t["flip"] == (5 if mode == "flip" else None)
        log = t["decisions"]
        r = t["result"]
        assert len(log) == r["decisions"] and [d["i"] for d in log] == list(range(len(log)))
        assert r["tribute"] == "single" and r["v1t_declared_wild"] == 0
        assert [r["returns"][0], len(log)] == (new if mode == "default" else old)["legs"][1059][0]
        assert actions(t) == actions(base if mode == "default" else f)
        p = log[5]
        assert p["seat"] == 1 and p["side"] == "danlm" and p["n"] == 14
        assert p["gap"] > 0 and min((d for d in log if "gap" in d), key=lambda d: d["gap"])["i"] == 5
        assert [p["choice"], p["other"]] == ([8, 0] if mode == "compatible" else [0, 8])
        assert log[4]["play"][-1] == [49] and p["play"][-1] == (
            [] if mode == "default" else [16, 18, 19, 37]
        )
        if args.engine:
            t["replayed"] = replay(t, deal)
        results[k] = dict(
            steps=len(log),
            order=r["order"],
            score=r["returns"][0],
            pass_minus_bomb=(-1 if p["choice"] else 1) * p["gap"],
            played=p["play"][0],
        )
    if args.current:
        recent = json.loads(args.current.read_text())
        metadata = []
        for run, mode, cbwr in zip(recent, ("default", "compatible"), (None, "COMPATIBLE"), strict=True):
            assert run["deal_offset"] == 1059 and run["deals"] == run["scored_deals"] == 1
            assert (
                run["deal_set_sha256"]
                == "7f553c9d0aa2d0f7e252fc9c1cec94015b64b78a282967653e75e9ba447a59b3"
            )
            assert (
                run["source_sha256"]
                == "3a842d3f817b892ec3d58f427dd5b5bd395e9d307cecad4da75673479636c6eb"
            )
            for key in ("policy_id", "checkpoint_id", "checkpoint_sha256"):
                assert run[key] == new[key]
            for key in ("danlm_weights_sha256", "engine_digest", "seed", "tribute_fraction", "referee"):
                assert run[key] == records["common"][key]
            evaluator = run["evaluator"]
            config = evaluator["cpu_runtime"]
            assert config.pop("MKL_CBWR") == cbwr and config["torch"] == "2.16.0+cpu"
            assert config["torch_threads"] == evaluator["torch_threads"] == 1
            metadata.append(evaluator)
            (row,) = run["per_deal"]
            assert row["scored"] and row["tribute"] == "single"
            assert row["legs"][0]["finish_order"] == results["216/" + mode]["order"]
            actual = [[l["reward"], l["decisions"]] for l in row["legs"]]
            assert actual == (new if mode == "default" else old)["legs"][1059]
            assert run["levels_per_round"] == row["score"] == sum(l[0] for l in actual) / 2
            assert run["decisions"] == sum(l[1] for l in actual)
            results["new/" + mode] = actual
        assert metadata[0] == metadata[1]
    if args.engine:
        from eval.danlm.pure_arena import compare, replay as replay_indices

        pair = []
        for mode in ("default", "compatible"):
            file = args.traces.with_name(f"actions-{mode}.json")
            report = json.loads(file.read_text())
            assert (
                report["source_sha256"]
                == "29b20050e4ad7eb65ec7ce7d1350ba025edf35a6f402914499768ac0b8c62e81"
            )
            assert report["deal_offset"] == 1059 and report["deals"] == 1
            assert report["evaluator"]["cpu_runtime"]["MKL_CBWR"] == (
                None if mode == "default" else "COMPATIBLE"
            )
            for key in ("checkpoint_sha256", "policy_id", "checkpoint_id"):
                assert report[key] == new[key]
            for key in ("danlm_weights_sha256", "engine_digest", "seed", "tribute_fraction", "referee"):
                assert report[key] == records["common"][key]
            results["recorded/" + mode] = replay_indices(report)
            recorded = report["per_deal"][0]["legs"][0]["action_indices"]
            assert recorded == traces["216/" + mode]["replayed"]
            pair.append(report)
        assert compare(*pair)["action_indices"] == dict(
            legs_compared=2, legs_different=1, examples=[dict(deal=0, leg=0, step=5)]
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
