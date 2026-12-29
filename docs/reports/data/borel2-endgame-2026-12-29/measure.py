"""Replay a fixed number of completed search branches with/without forked KV."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from eval.policies import load_policy
from eval.search import SearchConfig, SearchPolicy
from positions import fixture

ACTOR = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def attach(search):
    """Record the model calls used by a search, outside any timed sections."""
    base = search.blueprint
    original_batch, original_act = base.batch_inputs, base.act
    actor = base.actor
    original_score = actor.score_candidates
    original_sample = search.sample_world
    worlds, rows = [], []
    events, scores = [], []

    def observe_batch(streams, *args, **kwargs):
        events[:] = [s.arrays() for s in streams]
        return original_batch(streams, *args, **kwargs)

    def observe_logits(*args, **kwargs):
        value = original_score(*args, **kwargs)
        scores[:] = [value[0].detach().cpu().numpy()]
        return value

    def observe_choice(inputs, generator=None, encoded=None):
        scores.clear()
        choices = original_act(inputs, generator, encoded)
        (logits,) = scores
        assert np.isfinite(logits).all()
        offsets = inputs.offsets.numpy()
        assert len(choices) == len(offsets) - 1
        for row, choice in enumerate(choices):
            lo, hi = offsets[row : row + 2]
            values = logits[lo:hi]
            assert int(choice) == int(values.argmax())
            public = events[row] if events else base.stream.arrays()
            assert int(inputs.prefix[row]) == len(public[0])
            key = digest(
                *public,
                inputs.seat[row].numpy(),
                inputs.obs[row].numpy(),
                inputs.cand[lo:hi].numpy(),
                inputs.round_index[row].numpy(),
            )
            rows.append([key, int(choice), values.tolist()])
        return choices

    def observe_world(state, seat, rng):
        sample = original_sample(state, seat, rng)
        worlds.append(hashlib.sha256(sample.serialize()).hexdigest())
        return sample

    base.batch_inputs = observe_batch
    base.act = observe_choice
    actor.score_candidates = observe_logits
    search.sample_world = observe_world
    return worlds, rows


def run(model, engine, state, stream, seed, enabled, trace):
    base = copy.copy(model)
    base.start_match()
    base.stream = copy.deepcopy(stream)
    cfg = SearchConfig(
        sampler="conditional",
        time_ms=600000,
        max_worlds=4,
        min_worlds=4,
        top_actions=3,
        max_rollout_steps=0,
        rollout_batch_size=12,
        rollout_kv_cache=enabled,
    )
    search = SearchPolicy(base, cfg)
    actions = engine.legal_actions(state)
    before = state.serialize()
    history = digest(*stream.arrays())
    rng = random.Random(seed)
    if trace:
        worlds, rows = attach(search)
    try:
        wall = time.perf_counter()
        cpu = time.process_time()
        choice = search.select(engine, state, actions, rng)
        cpu = time.process_time() - cpu
        wall = time.perf_counter() - wall
    finally:
        # The blueprint is copied shallowly. Never leave a hook on the shared actor.
        if trace:
            del base.actor.score_candidates, base.act, base.batch_inputs, search.sample_world
    assert before == state.serialize() and history == digest(*base.stream.arrays())
    assert search.completed == 1 and not search.fallbacks
    (record,) = search.decisions
    assert record["worlds"] == 4 and not record["budget_exhausted"] and record["choice"] == choice
    record.pop("elapsed_ms")
    entry = dict(kv=enabled, result=record, rng=rng.getrandbits(64))
    if trace:
        weights = np.array(search._world_weights, dtype=np.float32)
        assert len(weights) == 162 and len(worlds) == 4
        entry.update(worlds=worlds, rows=rows, belief=digest(weights))
    else:
        entry.update(cpu=cpu, wall=wall)
    return entry


def measure(model, index, out):
    start = time.perf_counter()
    eng, root, stream, seed, skipped = fixture(index)
    sample_seed = 3294300000 + index
    timed = []
    for rep in range(2):
        enabled = bool((rep + index) % 2)
        for cache in [enabled, not enabled]:
            timed.append(run(model, eng, root, stream, sample_seed, cache, False))
    alternate = root.determinize_uniform(root.to_move, 991)
    assert np.array_equal(alternate.observation(root.to_move), root.observation(root.to_move))
    replaced = any(alternate.hand(i) != root.hand(i) for i in range(4))
    traces = [
        run(model, eng, where, stream, sample_seed, cache, True)
        for where, cache in [(root, False), (root, True), (alternate, True)]
    ]
    item = dict(
        index=index,
        seed=seed,
        skipped=skipped,
        round=int(root.round_index),
        prefix=stream.prefix,
        sample_seed=sample_seed,
        replaced=replaced,
        public=digest(*stream.arrays()),
        timed=timed,
        traces=traces,
    )
    if out is not None:
        with gzip.open(out / f"part-{index:02d}.json.gz", "wt") as f:
            json.dump(item, f, allow_nan=False, separators=(",", ":"))
    print(
        index,
        stream.prefix,
        [len(t["rows"]) for t in traces],
        replaced,
        all(t["result"] == timed[0]["result"] for t in timed + traces),
        traces[1] == traces[2],
        [round(t["cpu"], 3) for t in timed],
        round(time.perf_counter() - start, 2),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == ACTOR
    model = load_policy(str(args.checkpoint))
    assert not model.sample and next(model.actor.parameters()).dtype == torch.float32
    print(
        "Python",
        platform.python_version(),
        "NumPy",
        np.__version__,
        "torch",
        torch.__version__,
        "threads",
        torch.get_num_threads(),
        "summaries",
        model.actor.config.round_summary_tokens,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        measure(model, -2, args.out)
    else:
        measure(model, -1, None)
        for index in range(48):
            if not (args.out / f"part-{index:02d}.json.gz").exists():
                measure(model, index, args.out)


if __name__ == "__main__":
    main()
