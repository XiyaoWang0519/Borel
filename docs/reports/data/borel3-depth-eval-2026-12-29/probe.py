"""Paired fixed-depth evaluation. Record each actual choice, including any scalar replays."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import json
import os
from pathlib import Path
import platform
import time
from unittest.mock import patch

import numpy as np
import torch

from eval import borel3 as ev
from train.borel3.model import Borel3Actor, Borel3Config


def recipe(rep, gpu):
    if gpu:
        return Borel3Config(feedback=True), (1, 4), 4, 4
    return (
        Borel3Config(
            width=32, head_dim=16, move_width=16, feedback=(rep // 2) % 2 == 1, shared=rep % 2 == 0
        ),
        ((1, 4), (1, 2), (2, 4))[rep % 3],
        3,
        2,
    )


def state():
    return [torch.get_rng_state()] + (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    )


def run(actor, seed, depths, n, size):
    serial, batched = [], []
    original = ev.Borel3Policy.select
    fast = ev.greedy_play
    wave = ev._batch
    single = getattr(ev, "_single_choice", None)
    rescored = []

    def resolve(engine, model, table, actions, depth, prefixes):
        choice = single(engine, model, table, actions, depth, prefixes)
        lane = table.stream.match_id
        target = batched[-1][lane]
        assert target[-1][-1] is None
        assert prefixes == [row[1] for row in target[:-1] if row[0] == table.state.to_move]
        target[-1][-1] = choice
        rescored.append([sum(len(x) for x in batched[:-1]) + lane, len(target) - 1, choice])
        return choice

    def select(policy, engine, state, actions, rng):
        if policy.stream.prefix == 0:
            serial.append([])
        k = original(policy, engine, state, actions, rng)
        serial[-1].append([state.to_move, policy.stream.prefix, len(actions), policy.depth, k])
        return k

    def greedy(engine, model, tables, actions, depth, history):
        picks = fast(engine, model, tables, actions, depth, history)
        for t, legal, d, k in zip(tables, actions, depth, picks, strict=True):
            batched[-1][t.stream.match_id].append([t.state.to_move, t.stream.prefix, len(legal), d, k])
        return picks

    def batch(model, hands, lo, hi):
        batched.append([[] for _ in range(3 * len(hands))])
        return wave(model, hands, lo, hi)

    gpu = actor.history.bos.is_cuda
    before = state()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start, cpu = time.monotonic(), time.process_time()
    with (
        patch.object(ev.Borel3Policy, "select", select),
        patch.object(ev, "greedy_play", greedy),
        patch.object(ev, "_batch", batch),
        patch.object(ev, "_single_choice", resolve) if single else nullcontext(),
    ):
        report = ev.compare(actor, *depths, n, seed, batch_size=size)
    if gpu:
        torch.cuda.synchronize()
    elapsed, seconds = time.monotonic() - start, time.process_time() - cpu
    peak = torch.cuda.max_memory_allocated() if gpu else None
    assert all(torch.equal(a, b) for a, b in zip(before, state(), strict=True))
    # All decisions of the effective four legs, in output order. Retain
    # discarded attempts separately if a small top-two gap forced replay.
    called = iter(serial)
    attempted = [v for wave in batched for v in wave]
    fallback = report["evaluator"].get("replayed_deals", [])
    moves = []
    retries = []
    for i in range(n):
        if size and i not in fallback:
            base, x, y = attempted[3 * i : 3 * i + 3]
            moves.append([base, base, x, y])
        else:
            if size:
                retries.append(attempted[3 * i : 3 * i + 3])
            moves.append([next(called) for _ in range(4)])
    assert next(called, None) is None
    answer = dict(report=report, cpu=seconds, wall=elapsed, peak=peak, moves=moves, retries=retries)
    if single:
        assert len(rescored) == report["evaluator"]["rescored_decisions"]
        answer["rescored"] = rescored
    return answer


def measure(output, rep, gpu):
    cfg, depths, n, batch = recipe(rep, gpu)
    if rep == 99:
        n, batch = 1, 1
    torch.manual_seed(241200 + rep)
    actor = Borel3Actor(cfg).to("cuda" if gpu else "cpu").eval()
    timings = {}
    for mode in ("reference", "batched") if rep % 2 == 0 else ("batched", "reference"):
        record = run(actor, 3294300000 + rep * 1000, depths, n, None if mode == "reference" else batch)
        timings[mode] = record
        print(
            rep,
            mode,
            "wall",
            round(record["wall"], 3),
            "cpu",
            round(record["cpu"], 3),
            "replayed",
            record["report"]["evaluator"].get("replayed_deals", []),
            "rescored",
            len(record.get("rescored", [])),
            flush=True,
        )
    a, b = timings["reference"], timings["batched"]
    assert a["report"]["model"] == b["report"]["model"]
    info = dict(
        rep=rep,
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        device=torch.cuda.get_device_name() if gpu else "cpu",
        cuda=torch.version.cuda,
        precision=torch.get_float32_matmul_precision(),
        override=os.getenv("NVIDIA_TF32_OVERRIDE"),
        order=list(timings),
        **timings,
    )
    content = json.dumps(info, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    with (output / f"rep-{rep:02}.json.gz").open("xb") as f:
        f.write(gzip.compress(content, mtime=0))
    print(
        "checked",
        rep,
        "same_moves",
        a["moves"] == b["moves"],
        "same_records",
        a["report"]["records"] == b["report"]["records"],
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--only", type=int, nargs="+")
    args = ap.parse_args()
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.cuda:
        assert torch.cuda.is_available() and torch.cuda.get_device_name() == "Tesla T4"
    assert not os.getenv("NVIDIA_TF32_OVERRIDE")
    start = 20 if hasattr(ev, "_single_choice") else 0
    full = [99, *range(12, 20)] if args.cuda else [99, *range(start, start + 12)]
    selected = args.only or full
    assert set(selected) <= set(full)
    args.output.mkdir(parents=True, exist_ok=True)
    for rep in selected:
        if not (args.output / f"rep-{rep:02}.json.gz").exists():
            measure(args.output, rep, args.cuda)


if __name__ == "__main__":
    main()
