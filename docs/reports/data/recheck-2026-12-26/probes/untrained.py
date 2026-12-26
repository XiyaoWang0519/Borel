"""Recreate the untrained 064 control, preserving historical initialization order.

Use the same inputs and environment as extract.py. Parallel workers require
Linux with fork and one Torch / BLAS thread per process. No training.
"""
import argparse
import gzip
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from eval.rerun import SeatRerunner
from extract import MODELS, forward, load
from infra.model_identity import model_digest
from readouts import probes, summarize, truth
from train.history_model import HistoryActor


def batch(start: int) -> dict:
    return forward(model, engine, points[start:start + 32])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(181200)
    meta = json.loads(gzip.decompress(
        (Path(__file__).resolve().parents[2] / "theorem-neurons-2026-12-18.json.gz").read_bytes()))
    runner = SeatRerunner.from_checkpoints({k: str(args.root / MODELS[k])
                                          for k in ("5828", "36456", "68722")})
    for k, identity in runner.identities.items():
        assert meta["identities"][k]["model_digest"] == identity["model_digest"]
    model = HistoryActor(runner.actors["68722"].config).eval()
    engine = runner.engine
    del runner
    held, points, _ = load(args.root, meta)
    starts = range(0, len(points), 32)
    if args.workers == 1:
        chunks = list(map(batch, starts))
    else:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            chunks = list(pool.imap(batch, starts))
    features = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    assert all(np.isfinite(v).all() for v in features.values())
    z = truth(held, points, np.arange(len(points)))
    params, values, _ = probes(z, features)
    print(json.dumps(dict(torch=torch.__version__, seed=181200, points=len(points),
                          digest=model_digest(model.state_dict()),
                          scope="New untrained control. Original initialization digest unavailable.",
                          params=params, readouts=summarize(z, values)), indent=1, allow_nan=False))
