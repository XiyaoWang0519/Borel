"""Audit an exact Borel 2 replay independently of throughput measurements.

The same script can run against two different source trees. Keep this file
outside the frozen tree and put the desired package roots on PYTHONPATH.
No raw observations, hands, model tensors or learner targets leave training.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from train import history_ddp, history_ppo
from train.ckpt import load_cpu

Json = dict[str, Any]
TRACE = "trajectory.jsonl"
METRICS = (
    "update", "decisions", "step_decisions", "update_samples", "minibatches", "microbatches",
    "policy_loss", "value_loss", "entropy", "aux_loss", "next_loss", "belief_loss", "outcome_loss",
    "lead_loss", "response_loss", "teaching_loss", "teaching_coefficient", "actor_grad_norm",
    "critic_grad_norm", "encoder_grad_norm", "clip_fraction", "approx_kl",
)


def _require(value: bool, msg: str) -> None:
    if not value:
        raise ValueError(msg)


def fingerprint(value: Any) -> Json:
    """Stable SHA-256 over typed fields, shapes and bits, including signed zeros."""
    digest = hashlib.sha256()
    counts = dict(tensors=0, bytes=0, leaves=0)

    def tag(text: str) -> None:
        raw = text.encode()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)

    def emit(item: Any) -> None:
        if isinstance(item, dict):
            tag(f"map:{len(item)}")
            for key in sorted(item, key=repr):
                emit(key)
                emit(item[key])
        elif isinstance(item, (tuple, list)):
            tag(f"{type(item).__name__}:{len(item)}")
            for child in item:
                emit(child)
        elif isinstance(item, (torch.Tensor, np.ndarray, np.generic)):
            ary = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
            _require(not ary.dtype.hasobject, "object array in audit")
            tag(str((type(item).__name__, ary.dtype.str, ary.shape)))
            digest.update(np.ascontiguousarray(ary))
            counts["tensors"] += 1
            counts["bytes"] += ary.nbytes
        else:
            if isinstance(item, float):
                tag("float")
                digest.update(struct.pack("<d", item))
            elif isinstance(item, (int, str, bytes, bool, type(None))):
                tag(f"{type(item).__name__}:{item!r}")
            else:
                raise TypeError(type(item))
            counts["leaves"] += 1

    emit(value)
    return dict(sha256=digest.hexdigest(), **counts)


def _histogram(values: np.ndarray) -> dict[str, int]:
    widths, counts = np.unique(values, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(widths, counts, strict=True)}


def _collection(rows: Any) -> Json:
    values = {k: getattr(rows, k) for k in (
        "env_id", "match_id", "round_index", "seat", "phase", "offsets", "counts",
        "choices", "logp", "prefix", "identities", "acting", "policy", "effective_prefix")}
    for k in ("obs", "cand"):
        # Binary inputs may be packed earlier in one arm. Check every byte
        # before canonicalizing the representation for the comparison.
        raw = getattr(rows, k)
        packed = np.asarray(raw, np.uint8)
        _require(np.array_equal(packed, raw) and bool((packed <= 1).all()), f"invalid {k}")
        values[k] = packed
    _require(bool(((rows.choices >= 0) & (rows.choices < rows.counts)).all()), "invalid action")
    return fingerprint(values)


def _learner(trainer: Any, stats: Json) -> Json:
    # Executed before next_iteration() discards all completed rounds.
    buffer = trainer.buffer
    data = buffer.compact()
    ids = buffer.samples
    _require(len(ids) == stats["update_samples"], "learner row count mismatch")
    fields = ("obs", "hidden", "cand_count", "cand", "cand_start", "chosen", "logp",
              "version", "env", "match", "prefix", "seat", "phase", "round", "traj")
    targets = ("value", "returns", "advantage", "reward", "done")
    return dict(buffer=fingerprint({k: data[k] for k in fields}), samples=fingerprint(ids),
                targets=fingerprint({k: getattr(buffer, k)[ids] for k in targets}),
                learning=_histogram(data["cand_count"][ids]))


@contextmanager
def record(trainer: Any, checkpoint_sha256: str) -> Iterator[None]:
    """Wrap an existing trainer for a diagnostic segment in a fresh directory."""
    _require(bool(re.fullmatch("[0-9a-f]{64}", checkpoint_sha256)), "need the full starting digest")
    _require(not trainer.config.tf32 and torch.are_deterministic_algorithms_enabled(),
             "exact replay requires deterministic algorithms and IEEE FP32")
    update, learn, store = trainer.update, trainer.learn, trainer.collector._store
    path = trainer.output / TRACE
    batches: list[Json] = []
    shapes: list[np.ndarray] = []
    info: Json = {}

    def audit_step(rows, stats):
        batches.append(_collection(rows))
        shapes.append(np.stack([rows.counts, rows.acting, rows.policy, rows.seat, rows.prefix,
                                rows.identities, rows.round_index], axis=1))
        return store(rows, stats)

    def audit_learn():
        stats = learn()
        _require(not info, "multiple learner calls for one update")
        info.update(_learner(trainer, stats))
        return stats

    def audit_update():
        batches.clear()
        shapes.clear()
        info.clear()
        line = update()
        _require(line["float32_precision"] == "ieee" and line["critic_seat_lookup_misses"] == 0,
                 "unexpected training path")
        metrics = {k: line[k] for k in METRICS}
        _require(all(v is None or math.isfinite(v) for v in metrics.values()), "non-finite metrics")
        counts, acting, policy, seats, prefixes, versions, rounds = np.concatenate(shapes).T
        _require(len(counts) == line["step_decisions"] and
                 sum(info["learning"].values()) == line["update_samples"], "incomplete update audit")
        info.update(collection=fingerprint(batches), start=checkpoint_sha256, metrics=metrics,
                    all_rows=_histogram(counts), actor_rows=_histogram(counts[acting.astype(bool)]),
                    opponent_rows=_histogram(counts[(acting == 0) & (policy != 0)]),
                    seats=_histogram(seats), versions=_histogram(versions),
                    rounds=_histogram(rounds), max_prefix=int(prefixes.max()),
                    sampling=fingerprint(trainer.generator.get_state()),
                    assignments=fingerprint(trainer.collector.assignments),
                    population=fingerprint(dict(trainer.population.decisions)))
        # State comparison is deliberately expensive. It happens only here.
        info["state"] = {key: fingerprint(getattr(trainer, key).state_dict())
                         for key in ("actor", "critic", "actor_optimizer", "critic_optimizer")}
        stream.write(json.dumps(info, allow_nan=False) + "\n")
        stream.flush()
        return line

    with (path.open("x") as stream, patch.object(trainer.collector, "_store", audit_step),
          patch.object(trainer, "learn", audit_learn), patch.object(trainer, "update", audit_update)):
        yield


def _state(path: Path) -> Json:
    state = load_cpu(path)
    result = {key: fingerprint(state[key]) for key in (
        "model", "critic", "model_config", "lineage", "token_schema", "optimizer", "rng", "population")}
    result["progress"] = fingerprint({k: v for k, v in state["progress"].items() if k != "elapsed_seconds"})
    result["updates"] = state["progress"]["updates"]
    return result


def _read(folder: Path, rank: int) -> list[Json]:
    root = folder / f"rank-{rank}" if rank else folder
    rows = [json.loads(s) for s in (root / TRACE).read_bytes().splitlines()]
    _require(bool(rows), "empty audit")
    first = rows[0]["metrics"]["update"]
    for i, row in enumerate(rows):
        _require(row["metrics"]["update"] == first + i and row["start"] == rows[0]["start"],
                 "discontinuous audit")
        _require(sum(row["learning"].values()) == row["metrics"]["update_samples"] and
                 sum(row["all_rows"].values()) == row["metrics"]["step_decisions"], "bad row counts")
    return rows


def compare(left: Path, right: Path) -> Json:
    """Compare every rank, every update and every stored training checkpoint."""
    from bench.borel2_wall import RUNTIME_FLAGS

    _require(not left.samefile(right), "need two independent directories")
    a, b = [json.loads((p / "manifest.json").read_bytes()) for p in (left, right)]
    for field in ("engine_digest", "lineage", "model_config", "torch", "reward", "action_set",
                  "token_schema", "float32_precision"):
        _require(a[field] == b[field], f"{field} changed")
    for key in a["config"].keys() | b["config"].keys():
        if key not in RUNTIME_FLAGS:
            _require(a["config"].get(key) == b["config"].get(key), f"recipe changed at {key}")
    for key in ("world_size", "ddp_backend", "gpu_leaders"):
        _require(a.get("distributed", {}).get(key) == b.get("distributed", {}).get(key),
                 f"distributed layout changed at {key}")
    ranks = a.get("distributed", {}).get("world_size", 1)
    _require(ranks > 0, "invalid rank count")
    reports = []
    start, ids = None, None
    leaders: list[list[Json]] = []
    for rank in range(ranks):
        x, y = _read(left, rank), _read(right, rank)
        if not rank:
            ids = [r["metrics"]["update"] for r in x]
            start = x[0]["start"]
            leaders = [[r["state"] for r in stream] for stream in (x, y)]
            _require(bool(re.fullmatch("[0-9a-f]{64}", start)), "invalid checkpoint digest")
        for stream in (x, y):
            _require(start == stream[0]["start"] and ids == [r["metrics"]["update"] for r in stream],
                     "different start or update range")
        issues = []
        for i, (u, v) in enumerate(zip(x, y, strict=True)):
            changed = [k for k in sorted(u.keys() | v.keys())
                       if k not in u or k not in v or fingerprint(u[k]) != fingerprint(v[k])]
            for side, item, lead in zip(("left", "right"), (u, v), leaders, strict=True):
                if item["state"] != lead[i]:
                    changed.append(side + "_rank_disagreement")
            if changed:
                issues.append(dict(update=u["metrics"]["update"], fields=changed))
        reports.append(dict(rank=rank, samples=sum(r["metrics"]["update_samples"] for r in x),
                            decisions=sum(r["metrics"]["step_decisions"] for r in x),
                            max_candidates=max(int(k) for r in x for k in r["all_rows"]),
                            max_prefix=max(r["max_prefix"] for r in x),
                            left=fingerprint(x), right=fingerprint(y), mismatches=issues))
    names = sorted(p.name for p in left.glob("update-*.pt"))
    _require(names == sorted(p.name for p in right.glob("update-*.pt")), "different periodic saves")
    files = {}
    for name in ["latest.pt", *names]:
        x, y = _state(left / name), _state(right / name)
        if name == "latest.pt":
            _require(ids and x["updates"] == y["updates"] == ids[-1] == a["config"]["updates"]
                     == b["config"]["updates"], "incomplete segment")
        files[name] = dict(left=x, right=y, difference=[k for k in x if x[k] != y[k]])
    return dict(exact=not any(row["mismatches"] for row in reports)
                and not any(row["difference"] for row in files.values()),
                sources=[m["source"]["source_sha256"] for m in (a, b)],
                start=start, updates=ids, ranks=reports, checkpoints=files)


def _install() -> None:
    # Also installed when the distributed launcher spawns its rank processes.
    _require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
             "set CUBLAS_WORKSPACE_CONFIG=:4096:8 before recording")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(173)
    run = history_ppo.run_profiled

    def audited(trainer, rank=0):
        with record(trainer, os.environ["BOREL2_AUDIT_START"]):
            run(trainer, rank)

    history_ppo.run_profiled = audited


def main(argv: list[str]) -> int:
    if argv[:1] == ["record"]:
        from infra.history_artifacts import sha256

        args = argv[1:]
        module = history_ddp if any(s.split("=")[0] == "--world-size" for s in args) else history_ppo
        opts = module.build_parser().parse_args(args)
        _require(opts.resume is not None and not opts.allow_engine_change, "need a compatible checkpoint")
        os.environ["BOREL2_AUDIT_START"] = sha256(Path(opts.resume))
        _install()
        return module.main(args)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compare"])
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args(argv)
    result = compare(opts.base, opts.candidate)
    with opts.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("exact replay" if result["exact"] else "trajectory mismatch", flush=True)
    return 0 if result["exact"] else 1


if __name__ == "__mp_main__" and sys.argv[1:2] == ["record"]:
    _install()
if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
