"""Measure the single-seat Botzone policy and the matching torch reference."""

import gzip
import json
import time
from collections import deque
from pathlib import Path
import sys
import numpy as np
import torch
from eval.botzone import judge
from eval.botzone.numpy_actor import NumpyHistoryActor
from eval.botzone.bot import Bot
from train.history_model import HistoryActor
from infra.history_artifacts import sha256, source_identity, engine_digest

torch.set_num_threads(1)
weights, reference, out, games, seed, fmt = sys.argv[1:]


def dump(p, data):
    with Path(p).open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


reference_scores = HistoryActor.score_candidates
numpy_scores = NumpyHistoryActor.candidate_logits
original_respond = Bot._logits
pending = deque()
log = []
snap = {}


def record_reference(actor, inputs, *args, **kwargs):
    result = reference_scores(actor, inputs, *args, **kwargs)
    assert inputs.decisions == 1 and not pending
    pending.append(
        (
            result[0].detach().numpy(),
            inputs.cand.detach().numpy(),
            inputs.obs[0].detach().numpy(),
            int(inputs.seat[0]),
            int(inputs.round_index[0]),
            int(inputs.prefix[0]),
        )
    )
    return result


def record_numpy(actor, state, cand, obs=None, **kwargs):
    result = numpy_scores(actor, state, cand, obs, **kwargs)
    ref, ref_cand, ref_obs, seat, rnd, prefix = pending.popleft()
    assert ref.shape == result.shape and result.dtype == np.float32
    assert np.isfinite(result).all() and np.isfinite(ref).all()
    assert np.array_equal(cand, ref_cand) and np.array_equal(obs, ref_obs)
    chosen = int(ref.argmax())
    ordered = np.partition(ref, -2)
    log.append(
        dict(
            seat=seat,
            r=rnd,
            prefix=prefix,
            n=len(cand),
            delta=float(np.abs(ref - result).max()),
            torch=chosen,
            numpy=int(result.argmax()),
            margin=float(ordered[-1] - ordered[-2]),
        )
    )
    return result


def record_logits(bot, request, built, actions):
    t0 = time.perf_counter()
    result = original_respond(bot, request, built, actions)
    log[-1]["ms"] = 1000 * (time.perf_counter() - t0)
    return result


HistoryActor.score_candidates = record_reference
NumpyHistoryActor.candidate_logits = record_numpy
Bot._logits = record_logits
before = source_identity()
report = judge.run(
    ["bot", "greedy", "bot", "greedy"],
    int(games),
    int(seed),
    weights,
    reference=reference,
    history_format=fmt,
)
assert not pending
with gzip.open(out + ".rows.json.gz", "xt") as f:
    json.dump(log, f, allow_nan=False)
after = source_identity()
with np.load(weights, allow_pickle=False) as w:
    config = json.loads(str(w["__config__"]))
    keys = [k for k in w.files if k.startswith("grid.")]
    assert keys and not any(
        k.startswith(("critic.", "teaching_head.", "response_head.")) for k in w.files
    )
assert len(log) == report["counts"]["agree_same"] + report["counts"].get("agree_different", 0)
stats = dict(
    decisions=len(log),
    candidates=sum(x["n"] for x in log),
    max_candidates=max(x["n"] for x in log),
    over1000=sum(x["n"] > 1000 for x in log),
    different=[x for x in log if x["torch"] != x["numpy"]],
    max_difference=max(x["delta"] for x in log),
    grid_tensors=len(keys),
    torch=str(torch.__version__),
    numpy=np.__version__,
    digest=sha256(Path(weights)),
    checkpoint=config["checkpoint_id"],
    engine=engine_digest(),
    source=before["source_sha256"],
    source_end=after["source_sha256"],
    history_format=fmt,
    report=report,
)
dump(out + ".json", stats)
print(json.dumps({k: v for k, v in stats.items() if k not in ("report", "different")}, indent=2))
print(
    "counts", report["counts"], "illegal", len(report["illegal"]), "warnings", report["note_samples"][:3]
)
