"""Uniform average of N history checkpoints of one lineage, for evaluation.

    python -m train.checkpoint_average --output avg4.pt u85312.pt u85808.pt u86304.pt u86800.pt

Every actor and critic tensor is the plain mean of the inputs' tensors,
accumulated in float64 and stored in the input dtype. The inputs must be
``history_ppo`` checkpoints of the same lineage and architecture. The result
is a ``history_ppo`` checkpoint that ``eval.policies.load_policy`` loads like
any other; it carries no optimizer, RNG or population state, records its
inputs under ``averaged_from``, and ``train.history_ppo`` refuses to resume it.
The last input supplies the remaining metadata (config, progress, identity).
Use a new output path. The .actor.pt suffix is reserved for eval.export_actor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import tempfile
from pathlib import Path
from typing import Sequence

import torch

from infra.model_identity import model_digest
from infra.history_artifacts import sha256
from train.actor.checkpoint import (
    STAGE, history_actor_from_payload, load_history_checkpoint_payload, save_history_checkpoint,
)
from train.borel3 import STAGE as BOREL3
from train.ckpt import load_checkpoint
from train.public_history import TOKEN_SCHEMA_VERSION

# Per-input training state that does not survive averaging.
DROPPED_KEYS = ("population", "schema_version", "tables", "auxiliary", "critic", "slim_copy_of_sha256")


def _weights(count: int, weights: Sequence[float] | None) -> list[float]:
    values = [1.] * count if weights is None else list(weights)
    if (len(values) != count or any(not math.isfinite(w) or w < 0 for w in values)
            or not 0 < sum(values) < math.inf):
        raise ValueError("need one finite non-negative weight per input and a positive finite sum")
    return values


def average_state_dicts(states: Sequence[dict[str, torch.Tensor]],
                        weights: Sequence[float] | None = None) -> dict[str, torch.Tensor]:
    """Elementwise weighted mean of floating tensors; other tensors must be equal."""
    if len(states) < 2:
        raise ValueError("averaging needs at least two state dicts")
    values = _weights(len(states), weights)
    denominator = sum(values)
    for state in states[1:]:
        if state.keys() != states[0].keys():
            raise ValueError("state dicts have different parameter names")
    averaged = {}
    for key in states[0]:
        first = states[0][key]
        for state in states[1:]:
            if state[key].shape != first.shape or state[key].dtype != first.dtype:
                raise ValueError(f"{key}: shape or dtype differs between inputs")
        if first.is_floating_point():
            total = torch.zeros(first.shape, dtype=torch.float64)
            for state, weight in zip(states, values):
                total.add_(state[key].detach().cpu().double(), alpha=weight)
            averaged[key] = (total / denominator).to(first.dtype)
            if not torch.isfinite(averaged[key]).all():
                raise ValueError(f"{key}: non-finite averaged tensor")
        else:
            if any(not torch.equal(state[key].cpu(), first.cpu()) for state in states[1:]):
                raise ValueError(f"{key}: non-floating tensor differs between inputs")
            averaged[key] = first.detach().cpu().clone()
    return averaged


def build_average(paths: Sequence[Path], *, weights: Sequence[float] | None = None,
                  include_critic: bool | None = None, allow_mixed_lineage: bool = False,
                  require_engine: bool = True) -> dict:
    """Build an evaluation payload. Only the legacy history CLI permits absent engine IDs."""
    if len(paths) < 2:
        raise ValueError("averaging needs at least two checkpoints")
    values = _weights(len(paths), weights)
    denominator = sum(values)
    inputs, payloads = [], []
    for path, weight in zip(paths, values):
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        digest = sha256(path)
        if any(item["sha256"] == digest for item in inputs):
            raise ValueError("the same checkpoint file is listed twice")
        payload = load_checkpoint(path)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"{path}: checkpoint changed during export")
        if payload.get("averaged_from"):
            raise ValueError(f"{path} is already an average")
        stage = payload.get("stage")
        if (stage not in (STAGE, BOREL3) or not payload.get("lineage")
                or payload.get("init") != "random" or payload.get("teacher") is not None):
            raise ValueError(f"{path}: expected a Borel self-play checkpoint with lineage")
        identity = payload.get("run_identity", {})
        engine = identity.get("engine_digest")
        if require_engine and not engine:
            raise ValueError(f"{path}: missing engine_digest")
        if (payload.get("token_schema") != TOKEN_SCHEMA_VERSION
                or identity.get("token_schema", TOKEN_SCHEMA_VERSION) != TOKEN_SCHEMA_VERSION):
            raise ValueError(f"{path}: token_schema mismatch")
        if payloads:
            first = payloads[0]
            if engine != first.get("run_identity", {}).get("engine_digest"):
                raise ValueError(f"{path}: engine_digest mismatch")
            if stage != first["stage"] or payload["model_config"] != first["model_config"]:
                raise ValueError(f"{path}: architecture or model_config mismatch")
            if payload["lineage"] != first["lineage"] and not allow_mixed_lineage:
                raise ValueError(f"{path}: lineage mismatch")
        if stage == STAGE:
            if payload.get("critic") and include_critic is not False:
                load_history_checkpoint_payload(payload)
            else:
                history_actor_from_payload(payload)
        progress = payload["progress"]
        inputs.append(dict(path=str(path), sha256=digest, model_digest=model_digest(payload["model"]),
                           updates=progress.get("updates", progress.get("update")),
                           decisions=progress.get("decisions"), lineage=payload["lineage"],
                           weight=weight / denominator))
        payloads.append(payload)
    reference = payloads[-1]
    averaged = {key: value for key, value in reference.items() if key not in DROPPED_KEYS}
    if len({item["lineage"] for item in inputs}) > 1:
        averaged["lineage"] = "mixed"
    critics = [p["critic"] for p in payloads if p.get("critic")]
    if include_critic and len(critics) != len(paths):
        raise ValueError("missing critic weights")
    if include_critic is not False and len(critics) == len(paths):
        averaged["critic"] = average_state_dicts(critics, values)
    averaged.update(model=average_state_dicts([p["model"] for p in payloads], values),
                    optimizer={}, rng={}, averaged_from=inputs,
                    averaging_method="uniform" if weights is None else "weighted")
    return averaged


def average_checkpoints(paths: Sequence[Path], output: Path) -> dict:
    """Legacy uniform history export, including older files without run_identity."""
    output = Path(output)
    if output.name.endswith(".actor.pt"):
        raise ValueError("the .actor.pt suffix is reserved for inference exports")
    if output.exists():
        raise FileExistsError(output)
    averaged = build_average([Path(p) for p in paths], include_critic=True, require_engine=False)
    inputs = averaged["averaged_from"]
    averaged["averaged_from"] = dict(method=averaged.pop("averaging_method"),
                                     count=len(inputs), inputs=inputs)
    # A concurrent writer may have created the destination during the average.
    # Publish the finished file only if that name is still free.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        save_history_checkpoint(staged, averaged)
        digest = sha256(staged)
        os.link(staged, output)
    return dict(output=str(output), sha256=digest,
                model_digest=model_digest(averaged["model"]), lineage=averaged["lineage"],
                **averaged["averaged_from"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(average_checkpoints(args.checkpoints, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
