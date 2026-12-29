"""One round per table, no optimizer. Lock primary trajectories and exercise real continuations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from bench.borel3_speed import Borel3Config, TrainConfig, Trainer, sample_summary
from bench.state_fingerprint import fingerprint
from infra.history_artifacts import source_identity, engine_digest
from train.borel3 import rollout
from train.history_transfers import configure_float32_precision

SOURCE = "36efe2aef7732bdfcc2188a295e7f0228187bace1db8f376303bcc030ef98a76"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def run(model, config, device):
    gc.collect()
    trainer = Trainer(model, config, device)
    results = {}
    calls = []
    original = rollout._prefer_disagreements
    choose = rollout.depth_choices
    play = rollout._batched_play
    active = 0

    def compare(*args, **kwargs):
        actions, a, b = choose(*args, **kwargs)
        calls.append([len(actions), a, b, actions[a].type, actions[b].type])
        return actions, a, b

    def play_count(*args, **kwargs):
        nonlocal active
        if kwargs.get("greedy"):
            active += len(args[2])
        return play(*args, **kwargs)

    def screen(engine, actor, roots, limit, quota, rng, **kwargs):
        assert (limit, quota) == (2, 1) and len(roots) == (33 if config.prioritize_close else 5)
        assert not results and kwargs["prioritize_close"] == config.prioritize_close
        selected = original(engine, actor, roots, limit, quota, rng, **kwargs)
        # Already shuffled. Inspect metadata only after both roots have been chosen.
        assert len(selected) == 2 and selected[0] is roots[0] and roots[0].disagreement is None
        results.update(
            kept=len(roots),
            raw=sum(
                r.logits.nbytes + len(r.record["state"]) + sum(t.nbytes for t in r.record["events"])
                for r in roots
            ),
            roots=[r.row for r in roots],
            selected=[x.row for x in selected],
            gap=[r.gap() for r in roots],
        )
        return selected

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.monotonic()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (
        patch.object(rollout, "depth_choices", compare),
        patch.object(rollout, "_prefer_disagreements", screen),
        patch.object(rollout, "_batched_play", play_count),
    ):
        start = sync()
        data = trainer.collect()
        elapsed = sync() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    assert trainer.version == trainer.samples == 0 and len(data.pairs) == 2
    assert active > 0
    compact = data.buffer.compact()
    results.update(
        config=asdict(config),
        probes=calls,
        seconds=elapsed,
        peak=peak,
        branch_rows=active,
        pairs=[(i, p.actions, p.probability, p.to_end) for i, p in data.pairs.items()],
        trajectory=sample_summary(data, planning=True),
        depths=fingerprint(data.depths)["sha256"],
        final=fingerprint([(t.state.hash(), t.stream.arrays()) for t in trainer.tables])["sha256"],
        sampler=fingerprint((trainer.sampler.get_state(), trainer.rng.bit_generator.state))["sha256"],
        buffer=fingerprint({k: v for k, v in compact.items() if k not in ("logp", "old_value")})[
            "sha256"
        ],
    )
    return results


def pair(seed, device, model):
    config = TrainConfig(
        seed=seed,
        depth=0,
        tables=8 if device == "cuda" else 1,
        fast=True,
        fast_learner=True,
        early_exit=True,
        batch_branches=True,
        batch_rows=64,
        batch_history=8192,
        branch_points=2,
        plan_branches=True,
        finish_share=0.25,
    )
    rows = [
        run(model, replace(config, prioritize_close=p), device)
        for p in ((False, True) if seed % 2 else (True, False))
    ]
    a, b = rows
    for key in ("final", "sampler", "depths", "buffer"):
        assert a[key] == b[key], (seed, key)
    assert a["trajectory"]["main_trajectory"] == b["trajectory"]["main_trajectory"]
    return rows


def main(path, smoke):
    torch.set_num_threads(1)
    assert source_identity()["source_sha256"] == SOURCE and engine_digest() == ENGINE
    device = "cpu" if smoke else "cuda"
    assert smoke or torch.cuda.device_count() == 1
    precision = configure_float32_precision(False)
    assert smoke or precision["effective"] == "ieee"
    model = Borel3Config(slots=64, feedback=True)
    if smoke:
        model = replace(model, width=32, head_dim=16, move_width=16)
    result = dict(
        source=SOURCE,
        engine=ENGINE,
        model=asdict(model),
        device="cpu" if smoke else torch.cuda.get_device_name(),
        precision=precision,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        warmup=[] if smoke else pair(57, device, model),
        samples=[],
    )
    for seed in range(57, 59 if smoke else 89):
        result["samples"].append(pair(seed, device, model))
        print("paired", seed, flush=True)
    assert source_identity()["source_sha256"] == SOURCE
    with gzip.open(path, "xt") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.out, args.smoke)
