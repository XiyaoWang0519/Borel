"""Keep the four-draw first choices, then change who takes over. No extra draws."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from check_four import N, FIRST, CODE, ENGINE, read, validate, intervals
from check_responses import FILES, POLICIES, REPLIES, pay


def branches(part, tasks, players, saved, stats):
    from respond import Root, play, engine, generate_deals, seed_for

    ref = engine()
    deals = generate_deals(N, seed_for(part))
    rows = []
    for j, r in enumerate(tasks):
        q = r["q"]
        root = Root(ref, deals[q["i"] % N], q)
        assert root.visible == r["visible"]
        moves = [r["record"]["baseline"], r["choice"]]
        routes = {}
        for mode in REPLIES:
            routes[mode] = [
                play(
                    ref,
                    root,
                    k,
                    mode,
                    stats,
                    players,
                    saved[j]["routes"][mode][i] if saved is not None else None,
                )
                for i, k in enumerate(moves)
            ]
        rows.append(dict(i=q["i"], routes=routes))
    return rows


def inspect(a):
    players = None
    if a.replay or a.models:
        import torch
        from infra.history_artifacts import engine_digest, source_identity
        from respond import models

        assert engine_digest() == ENGINE
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if a.models:
            assert source_identity()["source_sha256"] == CODE
            assert torch.get_float32_matmul_precision() == "highest"
            players = models(a.models)
    archive = None if a.models else json.loads(gzip.decompress(a.output.read_bytes()))
    counts, stats = Counter(), Counter()
    parts, examples = {}, {}
    data = []
    for part in [FIRST] if a.pilot else range(FIRST + 1, FIRST + 17):
        name = f"part-{part}.json.gz"
        probe = read(a.four, name)
        raw = read(a.games, "draw/" + name)
        packet = json.loads(gzip.decompress(probe))
        assert packet["sha"] == hashlib.sha256(raw).hexdigest() and packet["part"] == part
        games = json.loads(gzip.decompress(raw))["rows"]
        tasks = []
        for r in packet["rows"]:
            counts["questions"] += 1
            check = validate(r, games[r["q"]["i"] % N])
            if check["changed"]:
                tasks.append(r)
        saved = None if archive is None else archive["parts"][str(part)]["lines"]
        if a.models or a.replay:
            lines = branches(part, tasks, players, saved, stats)
        else:
            lines = saved
        parts[str(part)] = dict(sha=hashlib.sha256(probe).hexdigest(), lines=lines)
        for line, r in zip(lines, tasks, strict=True):
            q = r["q"]
            assert q["i"] == line["i"] and set(line["routes"]) == set(REPLIES)
            scores = {}
            for mode in REPLIES:
                pair = line["routes"][mode]
                actual = []
                for j, ((route, order), first) in enumerate(
                    zip(pair, [r["record"]["baseline"], r["choice"]], strict=True)
                ):
                    assert route[0] == first
                    actual.append(pay(order, q["seat"]))
                    if mode == "same":
                        counts["repeated"] += 1
                        counts["path_diff"] += int(route != r["grade"]["paths"][j])
                        counts["net_diff"] += int(actual[-1] != r["grade"]["net"][j])
                x, y = actual
                gain = y - x
                scores[mode] = gain
                scores[mode + "_first"] = int(y > 0) - int(x > 0)
                counts[mode + "_better"] += int(gain > 0)
                counts[mode + "_worse"] += int(gain < 0)
                if gain and mode + ("_up" if gain > 0 else "_down") not in examples:
                    examples[mode + ("_up" if gain > 0 else "_down")] = q["i"]
            for mode in ("mixed", "sketch"):
                scores[mode + "_vs_same"] = scores[mode] - scores["same"]
                if scores[mode] * scores["same"] < 0:
                    counts[mode + "_opposite"] += 1
                    examples.setdefault(mode + "_opposite", q["i"])
            data.append(scores)
    out = dict(
        parts=parts,
        stats=dict(stats) if a.replay or a.models else archive["stats"],
        files=FILES,
        policies=POLICIES,
        code=CODE,
        engine=ENGINE,
        threads=1,
    )
    if a.models:
        out.update(torch=str(torch.__version__), precision=torch.get_float32_matmul_precision())
        with a.output.open("xb") as f:
            f.write(
                gzip.compress(json.dumps(out, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
            )
    else:
        out.update(torch=archive["torch"], precision="highest")
        assert out == archive
    assert out["stats"]["lines"] == 6 * len(data) == 3 * counts["repeated"]
    return dict(
        counts=counts,
        stats=out["stats"],
        torch=out["torch"],
        examples=examples,
        changes=len(data),
        totals={k: sum(x[k] for x in data) for k in data[0]},
        per_deal=None if a.pilot else intervals(data, 16 * N),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("four", type=Path)
    ap.add_argument("output", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--models", type=Path)
    mode.add_argument("--replay", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    assert __debug__
    print(json.dumps(inspect(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
