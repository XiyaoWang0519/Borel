"""Separate identical-route replay noise from the optional branch batching."""

from __future__ import annotations
from base64 import b64encode
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from paired_probe import PairedProbe, speed
from bench.state_fingerprint import fingerprint
from infra.history_artifacts import engine_digest, source_identity
from vector_case import SOURCE, ENGINE, command


def weights(probe):
    return {
        name: torch.cat([p.detach().flatten() for p in getattr(probe, name).parameters()]).cpu().numpy()
        for name in ("actor", "critic", "aux")
    }


def distance(ref, data):
    out = {}
    for name, x in data.items():
        baseline = ref[name]
        delta = x.astype(np.float64) - baseline
        out[name] = dict(
            count=int((delta != 0).sum()),
            maximum=float(abs(delta).max()),
            relative=float(np.linalg.norm(delta) / np.linalg.norm(baseline.astype(np.float64))),
        )
    return out


def inspect(case, deterministic, steps):
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(1)
    assert speed.configure_float32_precision(False)["effective"] == "ieee"
    assert torch.cuda.device_count() == 1
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    args, model, cases = speed.options(command(case, Path("unused.jsonl"))[3:])
    probe = PairedProbe(model, cases["reference"], "cuda")
    cfg = cases["early"]
    cfgs = {"original": cfg, "duplicate": cfg, "batch": replace(cfg, batch_branches=True)}
    arms = list(cfgs)
    start = time.monotonic()
    yield dict(
        case=case,
        source=SOURCE,
        engine=ENGINE,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        deterministic=deterministic,
        configs={k: asdict(v) for k, v in cfgs.items()},
        steps=steps,
    )
    for i in range(steps):
        saved = {}
        with probe.snapshot() as state:
            k = i % len(arms)
            for arm in arms[k:] + arms[:k]:
                probe.reset(state, cfgs[arm])
                row = probe.measure()
                data = probe.rollout.buffer.compact()
                row.update(
                    arm=arm,
                    logp=b64encode(data["logp"].astype("<f4").tobytes()).decode(),
                    rest=fingerprint({k: v for k, v in data.items() if k != "logp"})["sha256"],
                )
                saved[arm] = row, weights(probe)
            for arm, (row, params) in saved.items():
                row["vs_original"] = distance(saved["original"][1], params)
                yield row
            del saved, params
    yield dict(done=True, elapsed=time.monotonic() - start)


if __name__ == "__main__":
    case, det, count, dst = sys.argv[1:]
    with Path(dst).open("x") as f:
        for row in inspect(case, bool(int(det)), int(count)):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
