"""Paired single-thread timings. Run in the frozen base checkout."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

import train.history_candidate_router as router
from train.history_model import HistoryActor
from eval.batched import EvalConfig, play_duplicate_batch
from eval.danlm import pure_arena
from eval.duplicate import deal_set_sha256, generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(module) -> None:
    router.report_attention = module.report_attention
    router.feedback_attention = module.feedback_attention


def load(path: Path):
    spec = importlib.util.spec_from_file_location("router_" + digest(path)[:8], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "late", "latest", "danlm", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026122903)
    pure_arena._init_worker(str(args.late), str(args.danlm), 1)
    a = pure_arena._WORKER["policy"]
    b = load_policy(str(args.latest))
    paths = [Path(router.__file__), args.candidate]
    modules = list(map(load, paths))
    config = EvalConfig(batch_size=8, kv_cache=True)
    assert not a.sample and not b.sample
    source = source_identity()["source_sha256"]
    meta = dict(kind="configuration", source=source, engine=engine_digest(), torch=str(torch.__version__),
                numpy=np.__version__, routers=list(map(digest, paths)),
                policies=[a.policy_id, b.policy_id], danlm=digest(args.danlm),
                eval_config=asdict(config), threads=[torch.get_num_threads(), torch.get_num_interop_threads()])
    order_rng = random.Random(2026122903)
    schedule = {}
    for name in ("batch", "danlm"):
        schedule[name] = [0, 1] * 6
        order_rng.shuffle(schedule[name])
    with args.output.open("x") as output:
        def write(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=output, flush=True)

        write(meta)
        # Only instrument the excluded warm-up. Check the two complete legs on
        # both implementations before taking the first uninstrumented timing.
        original = HistoryActor.score_candidates
        stats = dict(calls=0, scores=0, longest=0)
        scores = hashlib.sha256()

        def observe(self, inputs, *args, **kwargs):
            assert torch.is_inference_mode_enabled()
            result = original(self, inputs, *args, **kwargs)
            logits = result[0]
            assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
            scores.update(logits.detach().numpy().tobytes())
            stats["calls"] += 1
            stats["scores"] += logits.numel()
            stats["longest"] = max(stats["longest"], len(logits))
            return result

        HistoryActor.score_candidates = observe
        try:
            for impl, mod in enumerate(modules):
                install(mod)
                scores = hashlib.sha256()
                stats = dict(calls=0, scores=0, longest=0)
                warm = play_duplicate_batch(generate_deals(2, 3291499000), (a, a), (b, b),
                                            3291499000, config)
                row = dict(**stats, sha256=scores.hexdigest(), outcome=[asdict(s) for s in warm])
                assert row["longest"] > 256
                if impl:
                    assert row == reference
                reference = row
            write(dict(kind="excluded_warmup", **reference))
        finally:
            HistoryActor.score_candidates = original

        for i in range(12):
            for name in ("batch", "danlm"):
                first = schedule[name][i]
                seed = (3291500000 if name == "batch" else 3291600000) + i * 1000
                if name == "batch":
                    deals = generate_deals(8, seed)
                else:
                    deals = pure_arena.generate_deals(2, seed, 0.5)
                    items = [dict(deal=pure_arena.deal_to_json(d), index=j, seed=seed+j)
                             for j, d in enumerate(deals)]
                times = [None, None]
                for j, impl in enumerate((first, 1-first)):
                    install(modules[impl])
                    t0, c0 = time.perf_counter_ns(), time.process_time_ns()
                    if name == "batch":
                        played = play_duplicate_batch(deals, (a, a), (b, b), seed, config)
                    else:
                        _, played = pure_arena._run_deals(items)
                    times[impl] = dict(cpu=time.process_time_ns()-c0, wall=time.perf_counter_ns()-t0)
                    if j:
                        assert prior == played
                    prior = played
                write(dict(kind=name, i=i, seed=seed, deals=len(deals), first=first,
                           deal_hash=deal_set_sha256(deals), times_ns=times,
                           results=[asdict(s) for s in played] if name == "batch" else played))
                print(i, name, first, times, flush=True)
        assert source_identity()["source_sha256"] == source
        write(dict(kind="done"))


if __name__ == "__main__":
    main()
