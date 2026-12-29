"""Record the existing belief head, without passing in evaluation labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from draw import ENGINE, N, PARTS, SOURCE
from eval.policies import load_policy
from frames import View, prepare, score_labels
from infra.history_artifacts import engine_digest, source_identity
from score import POLICIES
from train.history_aux import belief_loss
from train.public_history import PublicStream


@torch.inference_mode()
def predict(policy, views: list[View], blank: bool = False) -> np.ndarray:
    actor = policy.actor
    streams = [PublicStream(0) if blank else v.stream for v in views]
    offsets = np.cumsum([0] + [len(x.cand) for x in views])
    x = policy.batch_inputs(
        streams,
        np.arange(len(views)),
        np.array([x.seat for x in views]),
        np.stack([v.obs for v in views]),
        np.concatenate([v.cand for v in views]),
        offsets,
        round_index=np.zeros(len(views), dtype=np.int64),
    )
    state = actor.decision_states(None, x)
    result = actor.belief_logits(state).numpy()
    assert result.dtype == np.float32 and result.shape == (len(views), 54, 3)
    assert np.isfinite(result).all()
    return result


def capture(args, actors, receipts, part: int):
    views, (idx, alt), arrays, info, states = prepare(args.source, part, limit=args.limit)
    names = list(actors) + ["blank"]
    scores = {}
    checks = {}
    for key in names:
        policy = actors["u16824"] if key == "blank" else actors[key]

        def forward(group):
            return predict(policy, group, blank=key == "blank")

        scores[key] = np.concatenate([forward(views[i : i + 32]) for i in range(0, len(views), 32)])
        old = forward([views[idx]])
        new = forward([alt])
        assert old.tobytes() == new.tobytes()
        error = float(np.max(np.abs(old[0] - scores[key][idx])))
        assert error < 5e-4, (part, key, error)
        checks[key] = dict(scalar_error=error, swap_sha256=hashlib.sha256(old.tobytes()).hexdigest())
    # The evaluator reads privileged labels only after all predictions are fixed.
    labels = score_labels(views, states, arrays)
    for key, logits in scores.items():
        losses = belief_loss(torch.from_numpy(logits), torch.from_numpy(labels.transpose(0, 2, 1)))
        checks[key].update({k: float(v) for k, v in losses.items()})
    alive = arrays["unseen"] > 0
    info.update(
        source=SOURCE,
        engine=ENGINE,
        actors=receipts,
        checks=checks,
        names=names,
        torch=str(torch.__version__),
        numpy=np.__version__,
        batch=32,
        threads=torch.get_num_threads(),
    )
    return dict(
        **arrays,
        labels=labels,
        logits=np.stack([scores[k][alive] for k in names]),
        metadata=np.array(json.dumps(info, sort_keys=True, allow_nan=False)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--parts", type=int, default=PARTS)
    parser.add_argument("--limit", type=int, default=N)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    actors, receipts = {}, {}
    for arg in args.models:
        name, path = arg.split("=", 1)
        actor = load_policy(path)
        assert actor.policy_id == POLICIES[name] and not actor.sample and actor.device.type == "cpu"
        assert "belief" in actor.actor.aux_head_names and not actor.actor.training
        actors[name] = actor
        with open(path, "rb") as stream:
            receipts[name] = dict(
                policy=actor.policy_id, sha256=hashlib.file_digest(stream, "sha256").hexdigest()
            )
    assert actors.keys() == POLICIES.keys()
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(args.parts):
        target = args.output / f"part-{i:02}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
                assert meta["part"] == i and meta["actors"] == receipts
                assert len(data["rows"]) + len(meta["excluded"]) == args.limit
            continue
        start = time.monotonic()
        data = capture(args, actors, receipts, i)
        with target.open("xb") as f:
            np.savez_compressed(f, **data)
        print(
            i,
            len(data["rows"]),
            data["logits"].shape[1],
            target.stat().st_size,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    assert source_identity()["source_sha256"] == SOURCE


if __name__ == "__main__":
    main()
