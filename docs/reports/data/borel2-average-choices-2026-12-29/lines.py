"""Settle and independently replay each distinct move selected on a disputed decision."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import time

import numpy as np
import torch

from continue_game import Line, WIDTH, replay, rollout
from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.duplicate import generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from inspect_choices import IDS, ORDER, Position, choices, select
from positions import deposit, engine, load, signature


def run(games, path, part, model):
    data, digest = load(path, "score", part)
    assert (
        data["source"] == SOURCE
        and data["engine"] == ENGINE
        and data["part"] == part
        and data["order"] == ORDER
    )
    assert {k: v["policy"] for k, v in data["players"].items()} == IDS
    q, _, paths = select(games, part)
    assert all(data[k] == v for k, v in q.items())
    ref, deals = engine(), generate_deals(N, seed_for(part))
    roots, plan, lines = {}, [], []
    for j, (row, r) in enumerate(zip(q["rows"], data["answers"], strict=True)):
        raw = np.frombuffer(base64.b64decode(r["scores"], validate=True), dtype="<f4").reshape(
            4, row["options"]
        )
        assert np.isfinite(raw).all() and choices(raw)[0] == r["choices"]
        pos = Position(ref, deals[row["i"] % N], row)
        assert [signature(pos.legal[k]) for k in r["choices"]] == r["moves"]
        unique = set(r["choices"])
        if len(unique) > 1:
            roots[j] = pos
            for k in sorted(unique):
                plan.append((j, k))
                if model:
                    lines.append(Line(ref, pos, len(lines), k, False))
    if model:
        for start in range(0, len(lines), WIDTH):
            rollout(ref, [model], lines[start : start + WIDTH])
        results = [dict(j=j, **line.result(ref)) for (j, k), line in zip(plan, lines, strict=True)]
    else:
        old, _ = load(path, "roll", part)
        results = old["results"]
    same, diffs = 0, []
    for (j, k), result in zip(plan, results, strict=True):
        assert result["j"] == j and result["picks"][0] == k
        replay(ref, roots[j], result)
        row = q["rows"][j]
        if row["sketch"] == k:
            same += 1
            if row["prefix"] + result["picks"] != paths[j]:
                diffs.append(j)
    data = dict(
        part=part,
        source=SOURCE,
        engine=ENGINE,
        score=digest,
        model=SKETCH,
        width=WIDTH,
        results=results,
        repeats=same,
        different=diffs,
    )
    if not model:
        assert old == data
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--parts", type=int, default=PARTS)
    p.add_argument("--model")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    assert __debug__ and engine_digest() == ENGINE and 1 <= args.parts <= PARTS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = None
    if not args.verify:
        assert source_identity()["source_sha256"] == SOURCE and args.model
        model = load_policy(args.model)
        assert model.policy_id == SKETCH and not model.sample and not model.actor.training
        assert all(x.device.type == "cpu" and x.dtype == torch.float32 for x in model.actor.parameters())
        (args.directory / "roll").mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        dest = args.directory / f"roll/part-{part:02}.json.gz"
        if not args.verify and dest.exists():
            continue
        t = time.monotonic()
        data = run(args.games, args.directory, part, model)
        if not args.verify:
            deposit(dest, data)
        print(part, data["repeats"], len(data["different"]), round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
