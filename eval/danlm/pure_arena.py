"""Duplicate evaluation against DanLM v1 without DanLM's binaries: runs on Linux.

    PYTHONPATH=python:oracle:. python -m eval.danlm.pure_arena duplicate --checkpoint X.pt \\
        --deals 4000 --seed 2026111001 --tribute-fraction 0.5 --workers 4 --output out.json
    python -m eval.danlm.pure_arena merge shard-*.json --output out.json
    python -m eval.danlm.pure_arena compare lockstep.json out.json

The opponent is ``eval.danlm.pure.DanLMPlayer``: DanLM v1's weights run by our
own code, checked decision for decision against the compiled agent
(``eval.danlm.pure_verify``). It needs only ``gd``, numpy and torch, plus the
weight file from a DanLM checkout (``DANLM_V1_WEIGHTS`` or ``DANLM_ROOT``).

Deals, seeds and seating are those of ``eval.danlm.arena`` and
``eval.danlm.batched_arena``; the report has the same fields and the same
``per_deal`` records, so ``eval.paired`` reads it. One thing differs: **our
engine is the referee here**, DanLM's engine there. Where the two engines
disagree (DanLM lets a lone wild card be declared at another rank; a few of our
candidate plays have no DanLM row) a round can run differently. ``compare``
counts the legs that differ between two reports of the same deals.

``--deal-offset`` and ``merge`` split one evaluation over several machines:
shard k plays deals ``offset..offset+deals-1`` of the seed's sequence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from eval.danlm.arena import (deal_from_json, deal_to_json, generate_deals, score_duplicate)
from eval.danlm.pure import DanLMPlayer, PureDanLM, default_weights_path
from eval.duplicate import bootstrap_interval, deal_set_sha256
from eval.v1t.arena import play_leg

_WORKER: dict[str, Any] = {}
SEATINGS = (("a", ("ours", "danlm", "ours", "danlm")), ("b", ("danlm", "ours", "danlm", "ours")))


def _init_worker(checkpoint: str, weights: str | None, torch_threads: int) -> None:
    import torch

    from eval.policies import load_policy

    torch.set_num_threads(torch_threads)
    _WORKER["policy"] = load_policy(checkpoint)
    _WORKER["danlm"] = DanLMPlayer(PureDanLM(weights))


def _run_deals(job: list[dict]) -> list[dict]:
    """Both legs of each deal, as ``eval.danlm.arena`` leg records."""
    policy, danlm = _WORKER["policy"], _WORKER["danlm"]
    out = []
    for item in job:
        deal = deal_from_json(item["deal"])
        for leg, seats in SEATINGS:
            r = play_leg(deal, seats, policy, danlm, random.Random(item["seed"]))
            counts = {"danlm_declared_wild": r["v1t_declared_wild"]} if r["v1t_declared_wild"] else {}
            out.append({"id": f"deal-{item['index']}/{leg}", "status": "ok", "seats": list(seats),
                        "finish_order": r["order"], "rewards": r["returns"],
                        "decisions": r["decisions"], "tribute": r["tribute"], "failure": None,
                        "divergences": {"counts": counts, "samples": {}}})
    return out


def run_duplicate(checkpoint: str, deals: int, seed: int, workers: int = 1,
                  tribute_fraction: float = 0.5, *, weights: str | None = None,
                  deal_offset: int = 0, torch_threads: int = 1, chunk: int = 4,
                  bootstrap_samples: int = 2000) -> dict:
    from eval.policies import checkpoint_path_from_spec, load_policy
    from infra.history_artifacts import sha256, source_identity

    deal_specs = generate_deals(deal_offset + deals, seed, tribute_fraction)[deal_offset:]
    items = [{"index": j, "deal": deal_to_json(deal), "seed": seed + deal_offset + j}
             for j, deal in enumerate(deal_specs)]
    jobs = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    started = time.monotonic()
    if workers <= 1:
        _init_worker(checkpoint, weights, torch_threads)
        records = [r for job in jobs for r in _run_deals(job)]
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker,
                                 initargs=(checkpoint, weights, torch_threads)) as pool:
            records = [r for group in pool.map(_run_deals, jobs) for r in group]
    elapsed = time.monotonic() - started
    policy = load_policy(checkpoint)
    path = checkpoint_path_from_spec(checkpoint)
    weights_path = Path(weights) if weights else default_weights_path()
    declared = sum(r["divergences"]["counts"].get("danlm_declared_wild", 0) for r in records)
    summary = {"mode": "duplicate", "checkpoint": checkpoint, "checkpoint_name": policy.name,
               "checkpoint_id": getattr(policy, "checkpoint_id", None),
               "checkpoint_sha256": sha256(path) if path.is_file() else None,
               "danlm": "DanLM v1 weights run by eval.danlm.pure",
               "danlm_weights_sha256": sha256(weights_path),
               "referee": "gd (house rules)",
               "deals": deals, "seed": seed, "tribute_fraction": tribute_fraction,
               "deal_offset": deal_offset, "deal_set_sha256": deal_set_sha256(deal_specs),
               "source_sha256": source_identity()["source_sha256"],
               "elapsed_seconds": elapsed,
               **score_duplicate(records, len(deal_specs), seed, bootstrap_samples),
               "decisions": sum(r["decisions"] for r in records),
               "danlm_declared_wild_choices": declared,
               "reading": "levels_per_round is our team's mean net level gain per round over "
                          "both legs of each deal, scored by gd; round_win_rate is the fraction "
                          "of legs whose first finisher is on our team. per_deal holds both legs "
                          "of every deal, for eval.paired. danlm_declared_wild_choices counts "
                          "DanLM picks of a lone wild card declared at another rank, which gd "
                          "plays at the level rank.",
               "evaluator": {"backend": "eval.danlm.pure_arena", "device": "cpu",
                             "workers": workers, "torch_threads": torch_threads}}
    if deal_offset:
        summary["deal_set_note"] = (f"deals {deal_offset}..{deal_offset + deals - 1} of the "
                                    "seed's sequence; per_deal 'deal' indices are relative")
    eval_loop_steps = getattr(getattr(policy, "actor", None), "eval_loop_steps", None)
    if eval_loop_steps is not None:
        summary["eval_loop_steps"] = int(eval_loop_steps)
    return summary


# -- shards ------------------------------------------------------------------

_SAME = ("checkpoint_sha256", "eval_loop_steps", "danlm_weights_sha256",
         "seed", "tribute_fraction", "source_sha256")


def merge(reports: list[dict], bootstrap_samples: int = 2000) -> dict:
    """One report from shards that together cover deals ``0..N-1`` of one seed."""
    reports = sorted(reports, key=lambda r: r.get("deal_offset", 0))
    first = reports[0]
    per_deal, expected = [], 0
    for report in reports:
        for key in _SAME:
            if report.get(key) != first.get(key):
                raise ValueError(f"shards differ in {key}: {report.get(key)!r} vs {first.get(key)!r}")
        if report.get("deal_offset", 0) != expected:
            raise ValueError(f"shards do not tile the deals: expected offset {expected}, "
                             f"found {report.get('deal_offset', 0)}")
        for entry in report["per_deal"]:
            per_deal.append(dict(entry, deal=expected + entry["deal"]))
        expected += report["deals"]
    scored = [d["score"] for d in per_deal if d["scored"]]
    by_tribute: dict[str, list[float]] = {}
    for d in per_deal:
        if d["scored"]:
            by_tribute.setdefault(d["tribute"], []).append(d["score"])
    legs = 2 * len(scored)
    deal_specs = generate_deals(expected, first["seed"], first["tribute_fraction"])
    out = {k: v for k, v in first.items() if k not in ("deal_set_note", "per_deal")}
    out.update({
        "deals": expected, "deal_offset": 0, "deal_set_sha256": deal_set_sha256(deal_specs),
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in reports),
        "shards": [{"deal_offset": r.get("deal_offset", 0), "deals": r["deals"],
                    "elapsed_seconds": r["elapsed_seconds"]} for r in reports],
        "scored_deals": len(scored),
        "excluded_deals_mirror_failed": expected - len(scored),
        "excluded_deal_ids": [d["deal"] for d in per_deal if not d["scored"]],
        "levels_per_round": float(np.mean(scored)),
        "levels_per_round_ci95": list(bootstrap_interval(scored, first["seed"], bootstrap_samples)),
        "round_win_rate": sum(d["round_wins"] for d in per_deal if d["scored"]) / legs,
        "round_legs": legs,
        "by_tribute": {k: {"deals": len(v), "levels_per_round": float(np.mean(v))}
                       for k, v in by_tribute.items()},
        "decisions": sum(r.get("decisions", 0) for r in reports),
        "danlm_declared_wild_choices": sum(r.get("danlm_declared_wild_choices", 0) for r in reports),
        "per_deal": per_deal})
    return out


def compare(a: dict, b: dict, seed: int = 0, bootstrap_samples: int = 2000) -> dict:
    """Leg-by-leg difference of two reports of the same deals (``b`` minus ``a``)."""
    if a["deal_set_sha256"] != b["deal_set_sha256"]:
        raise ValueError("the two reports are of different deal sets")
    diffs, legs, legs_differ, deals_differ, examples = [], 0, 0, 0, []
    for da, db in zip(a["per_deal"], b["per_deal"]):
        if not (da["scored"] and db["scored"]):
            continue
        diffs.append(db["score"] - da["score"])
        changed = [i for i in (0, 1) if da["legs"][i]["reward"] != db["legs"][i]["reward"]]
        legs += 2
        legs_differ += len(changed)
        deals_differ += bool(changed)
        if changed and len(examples) < 20:
            examples.append({"deal": da["deal"], "legs": changed,
                             "a": [leg["reward"] for leg in da["legs"]],
                             "b": [leg["reward"] for leg in db["legs"]]})
    return {"deals_compared": len(diffs), "legs_compared": legs,
            "legs_with_a_different_reward": legs_differ, "deals_with_a_different_score": deals_differ,
            "a_levels_per_round": a["levels_per_round"], "b_levels_per_round": b["levels_per_round"],
            "mean_difference_b_minus_a": float(np.mean(diffs)),
            "difference_ci95": list(bootstrap_interval(diffs, seed, bootstrap_samples)),
            "examples": examples}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("duplicate", help="play the deals")
    p.add_argument("--checkpoint", required=True, help="our load_policy spec (history_ppo .pt)")
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026111001)
    p.add_argument("--tribute-fraction", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--deal-offset", type=int, default=0,
                   help="first deal of the seed's sequence to play (for shards)")
    p.add_argument("--weights", default=None,
                   help="DanLM v1 weight file (default: DANLM_V1_WEIGHTS, else the DanLM checkout)")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("merge", help="combine shard reports")
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("compare", help="leg-by-leg difference of two reports of the same deals")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.mode == "compare":
        report = compare(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0
    if args.output.exists():
        raise SystemExit(f"Refusing to replace {args.output}")
    if args.mode == "merge":
        report = merge([json.loads(path.read_text()) for path in args.reports])
    else:
        report = run_duplicate(args.checkpoint, args.deals, args.seed, args.workers,
                               args.tribute_fraction, weights=args.weights,
                               deal_offset=args.deal_offset, torch_threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    ci = report["levels_per_round_ci95"] or [float("nan")] * 2
    print(f"{report['checkpoint_name']} vs DanLM v1 (gd referee): {report['levels_per_round']:+.4f} "
          f"[{ci[0]:+.4f}, {ci[1]:+.4f}] over {report['scored_deals']} deals, "
          f"win rate {report['round_win_rate']:.4f}, {report['elapsed_seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
