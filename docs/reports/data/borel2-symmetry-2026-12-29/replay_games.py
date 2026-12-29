"""Only settle distinct choices, in the original seating and suit labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from continue_game import Line, WIDTH, replay, rollout
from decide import IDS
from draw import SOURCE, ENGINE, SKETCH, PARTS
from eval.policies import load_policy
from frames import find, source
from infra.history_artifacts import engine_digest, source_identity
from orbit import align
from pairs import original
from positions import deposit, engine, load, signature


def run(games, path, part, model):
    raw = path / f"score/part-{part:02}.npz"
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    with np.load(raw, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        logits = f["actions"]
    draw, deals, sha = source(games, part)
    assert meta["draw"] == sha and meta["source"] == SOURCE and meta["part"] == part
    assert meta["engine"] == ENGINE and meta["model"]["policy"] == IDS["u16824"]
    ref = engine()
    offset = 0
    roots, paths = {}, {}
    plan, lines = [], []
    it = iter(meta["rows"])
    skipped = []
    for deal, game in zip(deals, draw["rows"], strict=True):
        i = game["i"]
        if i % 4 != 1:
            continue
        view, state = find(ref, deal, game)
        if view is None:
            skipped.append([i, state])
            continue
        row = next(it)
        assert row["i"] == i and row["identity"] == view.identity().hex() and row["seat"] == view.seat
        moves = ref.legal_actions(state)
        assert row["legal"] == [signature(m) for m in moves]
        assert row["picks"] == align(logits[:, offset : offset + len(moves)]).argmax(1).tolist()
        offset += len(moves)
        if len(set(row["picks"])) > 1:
            roots[i] = SimpleNamespace(state=state, stream=view.stream, seat=view.seat, legal=moves)
            steps, _ = original(ref, deal, game)
            paths[i] = [step.index for step in steps[view.stream.prefix :]]
            for k in sorted(set(row["picks"])):
                plan.append((i, k))
                if model is not None:
                    lines.append(Line(ref, roots[i], len(lines), k, False))
    assert offset == logits.shape[1] and next(it, None) is None and skipped == meta["excluded"]
    if model:
        for j in range(0, len(lines), WIDTH):
            rollout(ref, [model], lines[j : j + WIDTH])
        results = [dict(i=i, **line.result(ref)) for (i, k), line in zip(plan, lines, strict=True)]
    else:
        old, _ = load(path, "roll", part)
        results = old["results"]
    repeats = 0
    differences = []
    for (i, k), r in zip(plan, results, strict=True):
        assert r["i"] == i and r["picks"][0] == k
        replay(ref, roots[i], r)
        if paths[i][0] == k:
            repeats += 1
            if r["picks"] != paths[i]:
                differences.append(i)
    data = dict(
        part=part,
        source=SOURCE,
        engine=ENGINE,
        model=SKETCH,
        score=digest,
        width=WIDTH,
        results=results,
        repeats=repeats,
        different=differences,
    )
    if not model:
        assert old == data
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--parts", type=int, default=PARTS)
    args = parser.parse_args()
    assert __debug__ and engine_digest() == ENGINE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = None
    if args.model:
        assert source_identity()["source_sha256"] == SOURCE
        model = load_policy(args.model)
        assert model.policy_id == SKETCH and not model.actor.training and not model.sample
        assert all(t.device.type == "cpu" and t.dtype == torch.float32 for t in model.actor.parameters())
    for part in range(args.parts):
        target = args.path / f"roll/part-{part:02}.json.gz"
        if model and target.exists():
            continue
        start = time.monotonic()
        data = run(args.games, args.path, part, model)
        if model:
            deposit(target, data)
        print(
            part, data["repeats"], len(data["different"]), round(time.monotonic() - start, 2), flush=True
        )


if __name__ == "__main__":
    main()
