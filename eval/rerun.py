"""Reruns from stored decision points, with a model and a move rule per seat.

Borel 2 component 1 (plan: docs/reports/borel2-components-brief-2026-12-16.md,
section 4). It builds on ``eval.q_offline``: the same engine settings (house
rules, the lineage's action set, lone passes as public events), the same
inverse-CDF draw from a branch's own uniform stream and the same tribute
heuristic. ``eval.q_offline.Rerunner`` and its subcommands are unchanged; with
one model in all four seats this module makes the same choices from the same
draws (``tests/test_rerun.py``).

Seats. Each seat names a model (loaded once; decisions are batched per model)
and a rule: ``sample`` (the inverse CDF of the actor's probabilities at one
uniform draw of the branch's stream) or ``greedy`` (the highest-scored
candidate, the first on ties, as ``HistoryActor.act(greedy=True)`` picks it).

Start points (``RerunPoint``). A point keeps the complete ``MatchState`` before
the decision, the public event stream, each seat's model identity and rule,
the match seed, round and decision index, the candidates with the mover's
probabilities, the highest-scored candidate and the original choice, plus the
original's later draws and choices to the end of that round. ``save_points``
and ``load_points`` write and read a list of points.

Two continuations, kept in separate result fields and never mixed:

* ``expand``: every distinct candidate of a set is forced once at the point.
  After it all four seats play greedily with their own models until the round
  ends. The result is the mover's team net levels for each candidate and the
  difference to the highest-scored candidate (``greedy_*`` fields; a zero
  difference is kept).
* ``resample``: one candidate is forced, then K continuations follow the seat
  rules recorded at the point, each with its own draws (``resample_*``
  fields; the truth reruns of ``eval.q_offline``).

A branch never draws from another branch's stream and never touches the
original state or stream, so the order of branches, the batch size and
whether a branch shares a batch with others do not change its result
(``tests/test_rerun.py``; the batched actor call is the only shared step).

    PYTHONPATH=python:oracle:. python -m eval.rerun record \\
        --seat CKPT_A:sample --seat CKPT_B:greedy --seat CKPT_A:greedy --seat CKPT_B:greedy \\
        --matches 4 --max-rounds 3 --point-rate 0.1 --output points.pkl
    PYTHONPATH=python:oracle:. python -m eval.rerun expand --points points.pkl \\
        --candidates 4 --output expand.json
    PYTHONPATH=python:oracle:. python -m eval.rerun check --points points.pkl --output check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Mapping, Sequence

import numpy as np

from train.rerun import (
    MODES, POINT_SCHEMA, RerunPoint, SeatRerunner as _SeatRerunner, SeatSpec, points_of, seat_specs,
    # Re-export the in-memory API for existing replay tools.
    RerunBranch as RerunBranch, _Table as _Table, all_greedy as all_greedy,
    copy_stream as copy_stream, stream_from_record as stream_from_record, stream_record as stream_record,
)


class SeatRerunner(_SeatRerunner):
    """Add evaluation checkpoint loading to the shared in-memory runner."""

    @classmethod
    def from_checkpoints(cls, paths: Mapping[str, str], device: str = "cpu",
                         threads: int = 1) -> "SeatRerunner":
        """Load each distinct checkpoint once (training checkpoints or Borel actor files)."""
        import torch
        from eval.history_policy import load_history_policy_payload, read_policy_payload
        from train.history_config import HistoryPPOConfig

        torch.set_num_threads(threads)
        actors, identities, action_sets = {}, {}, set()
        for key, path in paths.items():
            payload = read_policy_payload(Path(path))
            policy = load_history_policy_payload(path, payload)
            if not policy.heuristic_tribute:
                raise ValueError("learned-tribute checkpoints are not supported here yet")
            wild = payload["config"].get("wild_usage", "all")
            actors[key] = policy.actor
            identities[key] = {"model": key, "checkpoint": str(path),
                               "model_digest": policy.checkpoint_id,
                               "policy_id": policy.policy_id, "wild_usage": wild}
            action_sets.add(wild)
        if len(action_sets) > 1:
            raise ValueError("all seats must share one action set (wild_usage)")
        wild = action_sets.pop() if action_sets else "all"
        action_config = HistoryPPOConfig(wild_usage=wild).action_config()
        return cls(actors, action_config, device, identities)


def save_points(path: str | Path, points: Sequence[RerunPoint], meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump({"schema": POINT_SCHEMA, "meta": dict(meta or {}),
                     "points": [p.to_record() for p in points]}, handle,
                    protocol=pickle.HIGHEST_PROTOCOL)


def load_points(path: str | Path) -> tuple[list[RerunPoint], dict]:
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    if data.get("schema") != POINT_SCHEMA:
        raise ValueError(f"{path} is not a {POINT_SCHEMA} file")
    return [RerunPoint.from_record(r) for r in data["points"]], data.get("meta", {})


def replay_matches_original(runner: SeatRerunner, point: RerunPoint) -> bool:
    """Rerun ``point`` with the original's later draws: same choices and round result."""
    b = runner.branch(point, replay=list(point.later_draws))
    runner.run([b])
    return b.choices == point.later_choices and b.result == point.round_result


# ---- CLI ------------------------------------------------------------------------------

def _parse_seats(items: Sequence[str]) -> tuple[dict[str, str], tuple[SeatSpec, ...]]:
    if len(items) != 4:
        raise SystemExit("give --seat four times: CHECKPOINT:sample or CHECKPOINT:greedy")
    paths, models, modes = {}, [], []
    for item in items:
        path, sep, mode = item.rpartition(":")
        if not sep or mode not in MODES:
            raise SystemExit(f"bad --seat {item!r}: use CHECKPOINT:sample or CHECKPOINT:greedy")
        paths.setdefault(path, path)
        models.append(path)
        modes.append(mode)
    return paths, seat_specs(models, modes)


def _meta(args: argparse.Namespace, runner: SeatRerunner) -> dict:
    from infra.history_artifacts import source_identity

    source = source_identity()
    return {"args": vars(args), "models": runner.identities,
            "source": {k: source.get(k) for k in ("revision", "dirty", "source_sha256")}}


def record(args: argparse.Namespace) -> None:
    paths, seats = _parse_seats(args.seat)
    runner = SeatRerunner.from_checkpoints(paths, args.device, args.threads)
    started = time.perf_counter()
    branches = []
    for m in range(args.matches):
        seed = args.seed + m
        branches.append(runner.new_match(seed, seats, rng=np.random.default_rng([args.seed, m]),
                                         max_rounds=args.max_rounds,
                                         point_rng=random.Random(seed + 7),
                                         point_rate=args.point_rate))
    runner.run(branches)
    points = [p for m, b in enumerate(branches) for p in points_of(b, m)]
    meta = _meta(args, runner)
    meta["seconds"] = round(time.perf_counter() - started, 2)
    meta["model_decisions"] = int(sum(b.steps for b in branches))
    save_points(args.output, points, meta)
    print(json.dumps({"points": len(points), "matches": args.matches,
                      "model_decisions": meta["model_decisions"], "seconds": meta["seconds"]}))


def _runner_for(points: Sequence[RerunPoint], args) -> SeatRerunner:
    paths = {}
    for p in points:
        for s in p.seats:
            paths.setdefault(s["model"], s.get("checkpoint", s["model"]))
    return SeatRerunner.from_checkpoints(paths, args.device, args.threads)


def expand_command(args: argparse.Namespace) -> None:
    points, _ = load_points(args.points)
    runner = _runner_for(points, args)
    started = time.perf_counter()
    rows = []
    for begin in range(0, len(points), args.batch_points):
        rows.extend(runner.expand(points[begin:begin + args.batch_points],
                                  max_candidates=args.candidates))
    report = {"meta": _meta(args, runner), "seconds": round(time.perf_counter() - started, 2),
              "rows": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"points": len(rows), "seconds": report["seconds"]}))


def resample_command(args: argparse.Namespace) -> None:
    points, _ = load_points(args.points)
    runner = _runner_for(points, args)
    rows = [runner.resample(p, p.chosen if args.choice == "chosen" else p.top, args.reruns,
                            [args.seed, i]) for i, p in enumerate(points)]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"meta": _meta(args, runner), "rows": rows},
                                            indent=1) + "\n")
    print(json.dumps({"points": len(rows)}))


def check_command(args: argparse.Namespace) -> int:
    """Every point repeats its original round from the stored draws."""
    points, _ = load_points(args.points)
    runner = _runner_for(points, args)
    failed = [p.key for p in points if not replay_matches_original(runner, p)]
    report = {"meta": _meta(args, runner), "points": len(points), "failed": failed}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"points": len(points), "failed": len(failed)}))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=4)

    r = sub.add_parser("record", help="play matches and store start points")
    common(r)
    r.add_argument("--seat", action="append", default=[], required=True,
                   help="CHECKPOINT:sample or CHECKPOINT:greedy, once per seat (0..3)")
    r.add_argument("--matches", type=int, default=4)
    r.add_argument("--max-rounds", type=int, default=3, help="rounds per match (0: whole match)")
    r.add_argument("--point-rate", type=float, default=0.1)
    r.add_argument("--seed", type=int, default=20261216)
    r.add_argument("--output", required=True)
    e = sub.add_parser("expand", help="force candidates, then all seats greedy")
    common(e)
    e.add_argument("--points", required=True)
    e.add_argument("--candidates", type=int, default=4, help="per point (0: every candidate)")
    e.add_argument("--batch-points", type=int, default=64)
    e.add_argument("--output", required=True)
    s = sub.add_parser("resample", help="force one candidate, then the recorded seat rules")
    common(s)
    s.add_argument("--points", required=True)
    s.add_argument("--choice", choices=("chosen", "top"), default="chosen")
    s.add_argument("--reruns", type=int, default=16)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--output", required=True)
    c = sub.add_parser("check", help="replay every point with its original draws")
    common(c)
    c.add_argument("--points", required=True)
    c.add_argument("--output")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check_command(args)
    {"record": record, "expand": expand_command, "resample": resample_command}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
