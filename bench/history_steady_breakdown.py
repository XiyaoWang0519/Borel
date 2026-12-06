"""Learner forward/backward split by submodule on long-history (steady-state) minibatches.

Resumes a ``history_ppo`` checkpoint into a scratch directory (nothing is saved),
or builds a fresh actor with ``--fresh`` (router4 structure, ``--width``/``--layers``
widths), then advances the vector environments without learning (collect, values
and GAE, ``SequenceRolloutBuffer.next_iteration``, ``MatchEventStore.prune``: the
trainer's own between-update API) until the collected learner rows reach
``--target-prefix`` mean public-stream prefix, as a long training run does
(``mean_prefix`` about 500-650 for router4). The last collection's real PPO
minibatches are then timed:

- ``full``: ``minibatch_loss`` split into host batch build and upload, forward,
  and backward of ``policy_total + value_total`` (synchronized wall time);
- ``regions``: the inputs each submodule received in that forward are captured
  (detached, gradient-carrying where they were) and replayed standalone, forward
  and forward plus backward: ``stream_encoder`` (``encode_stream``: embeddings,
  Transformer, norm), ``private_decoder``, ``candidate_router``, ``action_tower``,
  ``critic``. Replays omit the glue between modules, so regions need not sum to
  ``full``; each region's share is read against ``full``.

Every number is the median over ``--repeats`` timed passes after ``--warmup``.
FP32 IEEE unless ``--tf32``. A CPU run is a smoke test of the procedure only; the
measurement is on the training GPU::

    PYTHONPATH=python:oracle:. python -m bench.history_steady_breakdown \\
        --checkpoint latest.pt --device cuda --num-envs 256 --target-prefix 550 \\
        --output steady.json

The collection uses the checkpoint's population and rollout options except
``--num-envs``/``--steps``. Pass ``--allow-source-change`` /
``--allow-engine-change`` as for a resume when this tree differs from the
checkpoint's.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np
import torch

from train.history_config import HistoryPPOConfig
from train.history_ppo import HistoryTrainer
from train.history_rollout import CollectStats, _PhaseTimer
from train.history_transfers import configure_float32_precision, float32_precision_record

REGIONS = ("stream_encoder", "private_decoder", "candidate_router", "action_tower", "critic")


def fresh_config(width: int, layers: int, num_envs: int, steps: int, seed: int) -> HistoryPPOConfig:
    """The router4 recipe's structure at a chosen width (no checkpoint needed)."""
    return HistoryPPOConfig(
        width=width, layers=layers, heads=max(1, width // 16), num_envs=num_envs,
        steps_per_update=steps, seed=seed, minibatch_matches=8, response_mode="auxiliary",
        aux_heads="next,belief,outcome,lead", private_decoder_layers=3, private_query_slots=4,
        private_hidden=width, trunk_hidden=width, hidden_norm=True, candidate_afterstate=True,
        critic_seat_identity=True, candidate_router_rounds=4, candidate_router_width=width,
        candidate_router_heads=max(1, width // 16), candidate_router_slots=8,
        rollout_kv_cache=True, rollout_paged_cache=True, rollout_decoder_kv_cache=True,
        batch_snapshot_policies=True, snapshot_updates=1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _detach(value: Any) -> Any:
    """Inputs for a standalone replay: same values, cut from the captured graph."""
    if isinstance(value, torch.Tensor):
        out = value.detach()
        return out.requires_grad_() if value.requires_grad and value.is_floating_point() else out
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_detach(v) for v in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_detach(v) for v in value)
    if isinstance(value, dict):
        return {k: _detach(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out = dataclasses.replace(value, **{f.name: _detach(getattr(value, f.name))
                                            for f in dataclasses.fields(value) if f.init})
        for f in dataclasses.fields(value):
            if not f.init:
                setattr(out, f.name, _detach(getattr(value, f.name)))
        return out
    return value


def _tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _tensors(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _tensors(v)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from _tensors(getattr(value, f.name))


class Recorder:
    """Instance-level wrappers that capture each region's call arguments."""

    def __init__(self, trainer: HistoryTrainer) -> None:
        actor = trainer.actor
        owners = {"stream_encoder": (actor, "encode_stream"),
                  "private_decoder": (actor.private_decoder, "forward"),
                  "candidate_router": (actor.candidate_router, "forward"),
                  "action_tower": (actor.action_tower, "forward"),
                  "critic": (trainer.critic, "forward")}
        self.targets: dict[str, tuple[Any, str, Callable]] = {}
        self.calls: dict[str, list] = {}
        self.active = False
        for name, (owner, attr) in owners.items():
            if owner is None:
                continue
            original = getattr(owner, attr)
            self.targets[name] = (owner, attr, original)
            setattr(owner, attr, self._wrapper(name, original))

    def _wrapper(self, name: str, original: Callable) -> Callable:
        def wrapped(*args, **kwargs):
            if self.active:
                self.calls.setdefault(name, []).append((_detach(args), _detach(kwargs)))
            return original(*args, **kwargs)
        return wrapped

    def capture(self, call: Callable[[], Any]) -> dict[str, list]:
        self.calls, self.active = {}, True
        try:
            call()
        finally:
            self.active = False
        return self.calls

    def replay(self, name: str, calls: list, backward: bool) -> None:
        original = self.targets[name][2]
        outputs = [original(*args, **kwargs) for args, kwargs in calls]
        if backward:
            loss = sum(t.float().sum() for t in _tensors(outputs)
                       if t.is_floating_point() and t.requires_grad)
            if isinstance(loss, torch.Tensor):
                loss.backward()

    def close(self) -> None:
        for owner, attr, _ in self.targets.values():
            if attr in vars(owner):
                delattr(owner, attr)


def _zero(trainer: HistoryTrainer) -> None:
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    trainer.critic_optimizer.zero_grad(set_to_none=True)


def _timed(device: torch.device, call: Callable[[], Any]) -> float:
    _sync(device)
    start = time.perf_counter()
    call()
    _sync(device)
    return time.perf_counter() - start


def _full(trainer: HistoryTrainer, rows: np.ndarray) -> dict[str, float]:
    phases = CollectStats()
    trainer.learn_mark = _PhaseTimer(phases, trainer.device, True)
    try:
        losses = trainer.minibatch_loss(rows)   # marks batch_and_upload, forward
        mark = trainer.learn_mark
        (losses["policy_total"] + losses["value_total"]).backward()
        mark("backward")
    finally:
        trainer.learn_mark = HistoryTrainer.learn_mark
        _zero(trainer)
    return dict(phases.phase_seconds)


def _describe(trainer: HistoryTrainer, rows: np.ndarray) -> dict[str, Any]:
    prefix = trainer.buffer.compact()["prefix"][rows]
    inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, "cpu")
    counts = np.diff(inputs.offsets.numpy())
    return dict(rows=int(len(rows)), mean_prefix=float(prefix.mean()),
                max_prefix=int(prefix.max()), candidates=int(counts.sum()),
                max_candidates=int(counts.max()))


def advance(trainer: HistoryTrainer, target_prefix: float, max_collections: int
            ) -> tuple[list[dict], bool]:
    """Collect without learning until the learner rows reach ``target_prefix``.

    Leaves the last collection finalized in the buffer (values, GAE, samples)."""
    history = []
    for index in range(max_collections):
        if index:
            cited = trainer.buffer.next_iteration()
            trainer.store.prune(cited)
        started = time.perf_counter()
        trainer.collect()
        trainer.learn_summary()
        rows = trainer.buffer.samples
        prefix = trainer.buffer.compact()["prefix"][rows] if len(rows) else np.zeros(1)
        history.append(dict(collection=index, learner_rows=int(len(rows)),
                            mean_prefix=float(prefix.mean()), max_prefix=int(prefix.max()),
                            seconds=time.perf_counter() - started))
        if len(rows) and history[-1]["mean_prefix"] >= target_prefix:
            return history, True
    return history, False


def run(*, checkpoint: str | None, device: str, output_dir: str, num_envs: int,
        steps: int, target_prefix: float, max_collections: int, minibatches: int,
        warmup: int, repeats: int, tf32: bool, width: int, layers: int, seed: int,
        allow_source_change: bool = False, allow_engine_change: bool = False
        ) -> dict[str, Any]:
    started = time.perf_counter()
    configure_float32_precision(tf32)
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        stored = HistoryPPOConfig.from_payload(payload["config"])
        del payload
        overrides: dict[str, Any] = dict(num_envs=num_envs, tf32=tf32, profile_collection=False,
                                         profile_learn=False)
        if stored.microbatch_matches:
            overrides["microbatch_matches"] = 0
        trainer = HistoryTrainer(HistoryPPOConfig(updates=stored.updates), output_dir,
                                 device=device, resume=checkpoint, resume_overrides=overrides,
                                 allow_source_change=allow_source_change,
                                 allow_engine_change=allow_engine_change)
        trainer.config.steps_per_update = steps    # scratch trainer only; nothing is saved
    else:
        cfg = fresh_config(width, layers, num_envs, steps, seed)
        cfg.tf32 = tf32
        trainer = HistoryTrainer(cfg, output_dir, device=device)
    history, reached = advance(trainer, target_prefix, max_collections)
    advanced = time.perf_counter()

    batches = []
    for index, rows in enumerate(trainer.minibatches()):
        if index >= minibatches:
            break
        batches.append(np.asarray(rows))
    if not batches:
        raise RuntimeError("the last collection finished no round; raise --steps or --num-envs")
    recorder = Recorder(trainer)
    precision_record = float32_precision_record(tf32, trainer.device)
    try:
        captured = [recorder.capture(lambda rows=rows: _full(trainer, rows)) for rows in batches]
        _zero(trainer)
        samples: list[dict[str, list[float]]] = [dict() for _ in batches]
        for repeat in range(warmup + repeats):
            for index, rows in enumerate(batches):
                full = _full(trainer, rows)
                timings = {f"full.{k}": v for k, v in full.items()}
                for name, calls in captured[index].items():
                    with torch.no_grad():
                        timings[f"{name}.forward"] = _timed(
                            trainer.device, lambda: recorder.replay(name, calls, False))
                    timings[f"{name}.forward_backward"] = _timed(
                        trainer.device, lambda: recorder.replay(name, calls, True))
                    _zero(trainer)
                if repeat >= warmup:
                    for key, value in timings.items():
                        samples[index].setdefault(key, []).append(value)
    finally:
        recorder.close()
        configure_float32_precision(False)

    per_batch = []
    totals: dict[str, float] = {}
    for index, rows in enumerate(batches):
        medians = {k: statistics.median(v) * 1e3 for k, v in samples[index].items()}
        for key, value in medians.items():
            totals[key] = totals.get(key, 0.0) + value
        per_batch.append(dict(**_describe(trainer, rows),
                              calls={k: len(v) for k, v in captured[index].items()},
                              ms=medians))
    full_fb = totals.get("full.forward", 0.0) + totals.get("full.backward", 0.0)
    regions = {}
    for name in REGIONS:
        if f"{name}.forward_backward" in totals:
            fb = totals[f"{name}.forward_backward"]
            regions[name] = dict(forward_ms=totals[f"{name}.forward"], forward_backward_ms=fb,
                                 share_of_full_forward_backward=fb / full_fb if full_fb else None)
    learn_rows = np.concatenate(batches)
    prefix = trainer.buffer.compact()["prefix"][learn_rows]
    return dict(
        checkpoint=checkpoint, fresh=None if checkpoint else dict(width=width, layers=layers,
                                                                   seed=seed),
        device=str(trainer.device), num_envs=num_envs, steps=steps,
        target_prefix=target_prefix, reached_target=reached, advance=history,
        measured=dict(minibatches=len(batches), rows=int(len(learn_rows)),
                      mean_prefix=float(prefix.mean()), max_prefix=int(prefix.max())),
        warmup=warmup, repeats=repeats,
        float32_precision=precision_record,
        full_ms={k.split(".", 1)[1]: v for k, v in totals.items() if k.startswith("full.")},
        full_forward_backward_ms=full_fb, regions=regions, minibatch_detail=per_batch,
        seconds=dict(advance=advanced - started, measure=time.perf_counter() - advanced),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="history_ppo checkpoint to resume (scratch only)")
    source.add_argument("--fresh", action="store_true",
                        help="random router4-structured actor at --width/--layers")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="", help="JSON result (default: stdout only)")
    parser.add_argument("--scratch", default="", help="scratch trainer directory "
                        "(default: a temporary directory; never the lineage's own)")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128, help="vector steps per collection")
    parser.add_argument("--target-prefix", type=float, default=550.0,
                        help="mean learner-row prefix the advance stops at")
    parser.add_argument("--max-collections", type=int, default=200)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tf32", action="store_true", help="time with TF32 matmuls")
    parser.add_argument("--width", type=int, default=128, help="--fresh only")
    parser.add_argument("--layers", type=int, default=4, help="--fresh only")
    parser.add_argument("--seed", type=int, default=7, help="--fresh only")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--allow-engine-change", action="store_true")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="steady-breakdown-") as tmp:
        result = run(checkpoint=args.checkpoint, device=args.device,
                     output_dir=args.scratch or tmp, num_envs=args.num_envs, steps=args.steps,
                     target_prefix=args.target_prefix, max_collections=args.max_collections,
                     minibatches=args.minibatches, warmup=args.warmup, repeats=args.repeats,
                     tf32=args.tf32, width=args.width, layers=args.layers, seed=args.seed,
                     allow_source_change=args.allow_source_change,
                     allow_engine_change=args.allow_engine_change)
    if not result["reached_target"]:
        print(f"note: mean prefix {result['measured']['mean_prefix']:.0f} stayed below "
              f"--target-prefix {args.target_prefix:g}; raise --max-collections", file=sys.stderr)
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
