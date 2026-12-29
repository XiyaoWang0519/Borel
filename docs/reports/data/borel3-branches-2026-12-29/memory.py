"""Peak device allocation on the same oversized learner decision. No optimizer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from bench.state_fingerprint import fingerprint
from infra.history_artifacts import source_identity, engine_digest
from train.borel3 import attention
from train.borel3.attention import Candidates, Layer
from train.borel3.batched import LearnerHistory, RoundView
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, decision_inputs, make_engine
from train.history_transfers import configure_float32_precision, float32_precision_record

BEFORE = "903fcf75f8428e22caf5af5497a70185ed6b185206679d0de1c1594706008881"
AFTER = "9916f3f4b8c9112148f758964b33f51fd30ccc2e8df84512196146966cd99e3e"


def load_before(path: Path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == BEFORE
    assert hashlib.sha256(Path(attention.__file__).read_bytes()).hexdigest() == AFTER
    spec = importlib.util.spec_from_file_location("old_attention", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Layer.private


def run(actor, view, inputs, cuda: bool) -> tuple[dict, dict]:
    actor.zero_grad(set_to_none=True)
    gc.collect()
    stats = {}
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()["num_alloc_retries"]
        stats.update(base=torch.cuda.memory_allocated())
    start = time.perf_counter()
    history = LearnerHistory(
        actor.history, [view], np.array([0]), np.array([0]), reason=tuple(actor.reason)
    )
    public, visible = history.read(np.array([0]))
    rows = inputs.rows
    layout = Candidates.packed(inputs.offsets, rows, len(rows))
    assert len(layout.blocks) == 11 and len(rows) == 5272 and history.projected
    outputs = actor._score(
        inputs.obs, inputs.cand, rows, layout, public, visible, (1, 2, 4), projected=True
    )
    loss = sum(
        o.board.square().mean() + o.log_probs[1::7].mean() + o.features[::11].mean()
        for o in outputs.values()
    )
    if cuda:
        stats.update(live=torch.cuda.memory_allocated(), peak_forward=torch.cuda.max_memory_allocated())
    loss.backward()
    history.backward()
    if cuda:
        torch.cuda.synchronize()
    stats.update(seconds=time.perf_counter() - start)
    if cuda:
        stats.update(
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            retries=torch.cuda.memory_stats()["num_alloc_retries"] - before,
        )
    cpu = {str(d) + "." + k: v.detach().cpu() for d, o in outputs.items() for k, v in vars(o).items()}
    gradients = {k: p.grad.detach().cpu() for k, p in actor.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(v).all() for v in [*cpu.values(), *gradients.values(), loss])
    stats.update(
        outputs=fingerprint(cpu)["sha256"],
        gradients=fingerprint(gradients)["sha256"],
        loss=float(loss.detach()),
        active=len(gradients),
    )
    return stats, {"outputs": cpu, "gradients": gradients}


def errors(ref: dict, other: dict) -> dict:
    result = {}
    for group, tensors in ref.items():
        assert tensors.keys() == other[group].keys()
        maximum = square = norm = 0.0
        for k, a in tensors.items():
            b = other[group][k]
            torch.testing.assert_close(a, b, rtol=5.0e-4, atol=1.0e-5)
            err = a - b
            maximum = max(maximum, float(err.abs().max()))
            square += float(err.square().sum())
            norm += float(a.square().sum())
        result[group] = dict(max_abs=maximum, relative_l2=(square / norm) ** 0.5)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cuda = not args.cpu_smoke
    if cuda:
        assert torch.cuda.device_count() == 1
    device = "cuda" if cuda else "cpu"
    precision = configure_float32_precision(False)
    if cuda:
        assert precision["effective"] == "ieee"
    original = Layer.private
    before = load_before(args.before)
    order = [0, 1] * 4
    random.Random(2026122907).shuffle(order)
    engine = make_engine()
    table = Table.new(engine, 3628)
    legal = table.pending(engine)
    assert len(legal) == 5272
    inputs = decision_inputs(engine, [table], [legal], device)
    view = RoundView.current(table.stream, int(inputs.seat[0]), 0, 0)
    with args.out.open("x") as stream:

        def write(**row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        write(
            kind="config",
            before=BEFORE,
            after=AFTER,
            source=source_identity()["source_sha256"],
            engine=engine_digest(),
            seed=3628,
            count=len(legal),
            order=order,
            device=device,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name() if cuda else None,
            cuda=torch.version.cuda,
            precision=precision,
        )
        for feedback in (False, True):
            torch.manual_seed(17)
            model = Borel3Config(feedback=feedback)
            actor = Borel3Actor(model).to(device)
            assert actor.training and all(p.dtype == torch.float32 for p in actor.parameters())
            write(kind="actor", model=asdict(model), params=fingerprint(actor.state_dict())["sha256"])
            ref = None
            try:
                for i, first in enumerate([0] + (order if cuda else []), -1):
                    for which in (first, 1 - first):
                        Layer.private = (before, original)[which]
                        stats, measured = run(actor, view, inputs, cuda)
                        if ref is None:
                            ref, loss = measured, stats["loss"]
                        assert abs(loss - stats["loss"]) < 1.0e-4
                        write(
                            kind="sample",
                            feedback=feedback,
                            i=i,
                            candidate=bool(which),
                            errors=errors(ref, measured),
                            **stats,
                        )
                        del measured
                    print("verified", feedback, i, flush=True)
            finally:
                Layer.private = original
            del actor
        write(kind="done", precision=float32_precision_record(False))


if __name__ == "__main__":
    main()
