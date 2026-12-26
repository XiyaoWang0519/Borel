"""Paired check of the two V1T modes on new deals. Use the project root.

Set V1T_ONNX, PYTHONPATH=python:oracle:. and single-threaded BLAS. Run
python -m eval.v1t.arena --checkpoint SKETCH --seed 2026122623 --deals 64
--threads 1 --workers 2 --output native.json. Repeat with --portable, then
again with --portable --workers 1. Pass the three output files in this order.
"""
import json
from pathlib import Path
import sys

import numpy as np


def compare(native: dict, portable: dict, single: dict) -> dict:
    keys = ("checkpoint_id", "policy_id", "checkpoint_sha256", "v1t_model_sha256", "seed",
            "deals", "tribute_fraction", "level", "referee")
    identity = {k: native[k] for k in keys}
    if any(r[k] != v for k, v in identity.items() for r in (portable, single)):
        raise ValueError("model, deals, or rules differ")
    if native["v1t_runtime"]["portable"] or not portable["v1t_runtime"]["portable"]:
        raise ValueError("expected native and portable in that order")
    if (native["workers"], portable["workers"], single["workers"]) != (2, 2, 1):
        raise ValueError("expected two workers, then two, then one")
    if any(single[k] != v for k, v in portable.items() if k not in {"workers", "elapsed_seconds"}):
        raise ValueError("portable run changed with worker count")
    scores = np.array([native["pair_scores"], portable["pair_scores"]])
    if scores.shape != (2, identity["deals"]):
        raise ValueError("incomplete paired scores")
    delta = scores[1] - scores[0]
    draws = np.random.default_rng(20261226).choice(delta, size=(20000, len(delta))).mean(1)
    keep = ("v1t_runtime", "decisions", "round_win_rate", "pair_scores", "v1t_declared_wild_choices")
    return dict(identity=identity, native={k: native[k] for k in keep},
                portable={k: portable[k] for k in keep}, portable_worker_equivalence=True,
                changed_deal_scores=int(np.count_nonzero(delta)), portable_minus_native=delta.mean(),
                paired_95=np.quantile(draws, [.025, .975]).tolist())


if __name__ == "__main__":
    result = compare(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:]))
    print(json.dumps(result, indent=2, allow_nan=False))
