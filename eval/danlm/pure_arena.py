"""Duplicate evaluation against DanLM v1 without DanLM's binaries: runs on Linux.

    PYTHONPATH=python:oracle:. python -m eval.danlm.pure_arena duplicate --checkpoint X.pt \\
        --deals 4000 --seed 2026111001 --tribute-fraction 0.5 --workers 4 --output out.json
    python -m eval.danlm.pure_arena merge shard-*.json --expected-deals 4000 --output out.json
    python -m eval.danlm.pure_arena compare lockstep.json out.json

The opponent is ``eval.danlm.pure.DanLMPlayer``: DanLM v1's weights run by our
own code, checked decision for decision against the compiled agent
(``eval.danlm.pure_verify``). It needs only ``gd``, numpy and torch, plus the
weight file from a DanLM checkout (``DANLM_V1_WEIGHTS`` or ``DANLM_ROOT``).

Deals, seeds and seating are those of ``eval.danlm.arena`` and
``eval.danlm.batched_arena``; the report has the same fields and the same
``per_deal`` records, so ``eval.paired`` reads it. One thing differs: **our
engine is the referee here**, DanLM's engine there. A few of our candidate
plays have no DanLM row, so a round can run differently. Both engines honor
the declared rank of a pure wild single or pair. ``compare``
counts the legs that differ between two reports of the same deals.

``--batch-size N`` groups up to N duplicate deals per worker. It batches only
greedy CPU Borel play and caches each leg's public history independently.
``--danlm-cache`` separately enables incremental DanLM play for either backend.
Both flags default to off. Keep their settings identical across shards.

``--deal-offset`` and ``merge`` split one evaluation over several machines:
shard k plays deals ``offset..offset+deals-1`` of the seed's sequence.
"""
from __future__ import annotations

import argparse
from copy import copy
from functools import partial
from itertools import zip_longest
import json
import os
from pathlib import Path
import platform
import random
import time
from typing import Any

import numpy as np

from eval.danlm.pure import DanLMPlayer, PureDanLM, default_weights_path
from eval.danlm.results import (checked_rows, collect_chunks, danlm_cache_enabled,
                                score_duplicate, summarize)
from eval.danlm.rounds import (deal_from_json, deal_to_json, generate_deals, play_leg as play_leg,
                               play_round, play_turns, start_round, tribute_kind)
from eval.duplicate import bootstrap_interval, deal_set_sha256

_WORKER: dict[str, Any] = {}
SEATINGS = (("a", ("ours", "danlm", "ours", "danlm")), ("b", ("danlm", "ours", "danlm", "ours")))


def _init_worker(checkpoint: str, weights: str | None, torch_threads: int) -> None:
    import torch

    from eval.policies import load_policy

    torch.set_num_threads(torch_threads)
    _WORKER["policy"] = load_policy(checkpoint)
    _WORKER["danlm"] = DanLMPlayer(PureDanLM(weights))


def _cpu_runtime() -> dict:
    """Capture settings in the process that played. MKL_CBWR is a request, not a kernel trace."""
    import torch

    return {"system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "mkl_available": torch.backends.mkl.is_available(), "MKL_CBWR": os.getenv("MKL_CBWR")}


def _play_batch(cases: list[tuple], policy, model: PureDanLM, *, danlm_cache: bool = False,
                record_actions: bool = False) -> list[dict]:
    """Batch Borel play only. Each leg owns its referee, streams and DanLM state."""
    from eval.batched import BatchActor
    from eval.history_events import HistoryStreamStore
    from eval.history_policy import HistoryPolicy

    if type(policy) is not HistoryPolicy or policy.sample or policy.device.type != "cpu":
        raise ValueError("--batch-size needs a greedy CPU history policy")
    streams = HistoryStreamStore(len(cases))
    actor = BatchActor(policy, 0, streams, kv_cache=True)
    players, games = [], {}
    for slot, (deal, seats, seed) in enumerate(cases):
        player = copy(policy)
        player.stream = streams.streams[slot]
        players.append(player)
        opponent = DanLMPlayer(model, cache_play=danlm_cache)
        games[slot] = play_turns(deal, seats, player, opponent, random.Random(seed),
                                record_actions=record_actions)
    answers = [None] * len(cases)
    results = [None] * len(cases)
    with actor.cache.frozen_weights():
        while games:
            slots, seats, rounds, obs, moves = [], [], [], [], []
            for slot in list(games):
                try:
                    engine, state, actions = games[slot].send(answers[slot])
                except StopIteration as finished:
                    results[slot] = finished.value
                    del games[slot]
                    continue
                players[slot].verify_stream(state)
                seat = int(state.to_move)
                slots.append(slot)
                seats.append(seat)
                rounds.append(state.round_index)
                obs.append(state.observation(seat))
                moves.append([engine.encode_action(a, state, seat) for a in actions])
            if slots:
                offsets = np.cumsum([0] + [len(row) for row in moves])
                choices = actor.act_history(np.asarray(slots), np.asarray(seats), np.stack(obs),
                                            np.concatenate(moves), offsets, np.asarray(rounds))
                for slot, choice in zip(slots, choices, strict=True):
                    answers[slot] = int(choice)
    return results


def _run_deals(job: list[dict], *, batched: bool = False,
               danlm_cache: bool = False, record_actions: bool = False) -> tuple[dict, list[dict]]:
    """Both legs of each deal, as ``eval.danlm.arena`` leg records."""
    policy, danlm = _WORKER["policy"], _WORKER["danlm"]
    cases, labels = [], []
    for item in job:
        deal = deal_from_json(item["deal"])
        for leg, seats in SEATINGS:
            cases.append((deal, seats, item["seed"]))
            labels.append((f"deal-{item['index']}/{leg}", seats))
    if batched:
        results = _play_batch(cases, policy, danlm.model, danlm_cache=danlm_cache,
                              record_actions=record_actions)
    else:
        if danlm_cache:
            danlm = DanLMPlayer(danlm.model, cache_play=True)
        results = [play_round(deal, seats, policy, danlm, random.Random(seed),
                              record_actions=record_actions)
                   for deal, seats, seed in cases]
    out = [{"id": name, "status": "ok", "seats": list(seats),
            "finish_order": r["order"], "rewards": r["returns"],
            "decisions": r["decisions"], "tribute": r["tribute"], "failure": None,
            "danlm_declared_wild": r["declared_wild"],
            **({"action_indices": r["action_indices"]} if record_actions else {}),
            "divergences": {"counts": {}, "samples": {}}}
           for (name, seats), r in zip(labels, results, strict=True)]
    return {"cpu_runtime": _cpu_runtime(),
            "checkpoint_name": policy.name, "checkpoint_id": getattr(policy, "checkpoint_id", None),
            "policy_id": getattr(policy, "policy_id", None)}, out


def run_duplicate(checkpoint: str, deals: int, seed: int, workers: int = 1,
                  tribute_fraction: float = 0.5, *, weights: str | None = None,
                  deal_offset: int = 0, torch_threads: int = 1, chunk: int = 4,
                  bootstrap_samples: int = 2000, batch_size: int | None = None,
                  danlm_cache: bool = False, record_actions: bool = False) -> dict:
    from eval.inputs import danlm_inputs
    from infra.history_artifacts import engine_digest, source_identity

    if deals < 1 or deal_offset < 0:
        raise ValueError("positive deal count and nonnegative offset required")
    if type(danlm_cache) is not bool:
        raise ValueError("danlm_cache must be boolean")
    if type(record_actions) is not bool:
        raise ValueError("record_actions must be boolean")
    if batch_size is not None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch size must be a positive number of duplicate deals")
        chunk = batch_size
    run = partial(_run_deals, batched=batch_size is not None, danlm_cache=danlm_cache,
                  record_actions=record_actions)
    files = danlm_inputs(checkpoint, Path(weights) if weights else default_weights_path())
    deal_specs = generate_deals(deal_offset + deals, seed, tribute_fraction)[deal_offset:]
    items = [{"index": j, "deal": deal_to_json(deal), "seed": seed + deal_offset + j}
             for j, deal in enumerate(deal_specs)]
    jobs = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    started = time.monotonic()
    if workers <= 1:
        _init_worker(checkpoint, weights, torch_threads)
        identity, records = collect_chunks(map(run, jobs))
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker,
                                 initargs=(checkpoint, weights, torch_threads)) as pool:
            identity, records = collect_chunks(pool.map(run, jobs))
    elapsed = time.monotonic() - started
    runtime = identity.pop("cpu_runtime")
    summary = {"mode": "duplicate", "checkpoint": checkpoint, **identity,
               "engine_digest": engine_digest(),
               **{key: file.digest() for key, file in files.items()},
               "danlm": "DanLM v1 weights run by eval.danlm.pure",
               "referee": "gd (house rules)",
               "deals": deals, "seed": seed, "tribute_fraction": tribute_fraction,
               "deal_offset": deal_offset, "deal_set_sha256": deal_set_sha256(deal_specs),
               "source_sha256": source_identity()["source_sha256"],
               "elapsed_seconds": elapsed,
               **score_duplicate(records, len(deal_specs), seed, bootstrap_samples, include_order=True),
               "decisions": sum(r["decisions"] for r in records),
               "danlm_declared_wild_choices": sum(r["danlm_declared_wild"] for r in records),
               "reading": "levels_per_round is our team's mean net level gain per round over "
                          "both legs of each deal, scored by gd; round_win_rate is the fraction "
                          "of legs whose first finisher is on our team. per_deal holds both legs "
                          "of every deal, for eval.paired. danlm_declared_wild_choices counts "
                          "DanLM plays of a wild single or two wilds as a pair below level, "
                          "including the last play of a hand. Earlier reports without per-leg "
                          "danlm_declared_wild did not count engine-provided declarations.",
               "evaluator": {"backend": "eval.danlm.pure_arena", "device": "cpu",
                             "workers": max(1, workers), "torch_threads": runtime["torch_threads"],
                             "cpu_runtime": runtime}}
    if batch_size is not None:
        summary["evaluator"].update(batch_size=batch_size, kv_cache=True)
    if danlm_cache:
        summary["evaluator"]["danlm_cache"] = True
    if record_actions:
        summary["evaluator"]["record_actions"] = True
    if deal_offset:
        summary["deal_set_note"] = (f"deals {deal_offset}..{deal_offset + deals - 1} of the "
                                    "seed's sequence; per_deal 'deal' indices are relative")
    return summary


# -- shards ------------------------------------------------------------------

_SAME = ("checkpoint_sha256", "policy_id", "danlm_weights_sha256", "referee", "danlm", "engine_digest",
         "seed", "tribute_fraction", "wild_usage", "source_sha256")


def merge(reports: list[dict], bootstrap_samples: int = 2000, *,
          expected_deals: int | None = None) -> dict:
    """One report from shards that together cover deals ``0..N-1`` of one seed."""
    if not reports:
        raise ValueError("no shards supplied")
    reports = sorted(reports, key=lambda r: r.get("deal_offset", 0))
    first = reports[0]
    if first.get("referee") != "gd (house rules)" or not first.get("danlm_weights_sha256"):
        raise ValueError("merge expects pure DanLM reports")
    shards = [checked_rows(r) for r in reports]
    total = sum(map(len, shards))
    if expected_deals is not None and total != expected_deals:
        raise ValueError(f"expected {expected_deals} deals, found {total}")
    deal_specs = generate_deals(total, first["seed"], first["tribute_fraction"])
    per_deal, expected = [], 0
    has_counts = "danlm_declared_wild" in shards[0][0]["legs"][0]
    has_order = "finish_order" in shards[0][0]["legs"][0]
    for report, rows in zip(reports, shards):
        if danlm_cache_enabled(report) != danlm_cache_enabled(first):
            raise ValueError("shards differ in evaluator danlm_cache")
        for key in ("batch_size", "kv_cache", "record_actions"):
            if report.get("evaluator", {}).get(key) != first.get("evaluator", {}).get(key):
                raise ValueError(f"shards differ in evaluator {key}")
        for key in _SAME:
            if report.get(key) != first.get(key):
                raise ValueError(f"shards differ in {key}: {report.get(key)!r} vs {first.get(key)!r}")
        if report.get("deal_offset", 0) != expected:
            raise ValueError(f"shards do not tile the deals: expected offset {expected}, "
                             f"found {report.get('deal_offset', 0)}")
        if not first.get("policy_id") and report["checkpoint_name"] != first["checkpoint_name"]:
            raise ValueError("shards differ in checkpoint_name")
        shard = deal_specs[expected:expected + report["deals"]]
        if report["deal_set_sha256"] != deal_set_sha256(shard):
            raise ValueError(f"wrong deal set for shard at offset {expected}")
        if any(("finish_order" in leg) != has_order for row in rows for leg in row["legs"]):
            raise ValueError("mixed duplicate finishing order records across shards")
        counts = [leg["danlm_declared_wild"] for row in rows for leg in row["legs"]
                  if "danlm_declared_wild" in leg]
        if len(counts) != (2 * len(rows) if has_counts else 0):
            raise ValueError("missing or mixed per-leg DanLM declaration counts")
        if has_counts and (any(type(n) is not int or n < 0 for n in counts)
                           or sum(counts) != report.get("danlm_declared_wild_choices")):
            raise ValueError("invalid DanLM declaration count for shard")
        for entry in rows:
            per_deal.append(dict(entry, deal=expected + entry["deal"]))
        expected += report["deals"]
    out = {k: v for k, v in first.items() if k not in ("deal_set_note", "per_deal")}
    # Shards may run on different CPUs. A setting is global only if all shards
    # recorded the same value. Keep the original details even after a second merge.
    if "evaluator" in first:
        out["evaluator"] = {k: v for k, v in first["evaluator"].items()
                            if all(k in r.get("evaluator", {}) and r["evaluator"][k] == v
                                   for r in reports)}
    out.update({
        "deals": total, "deal_offset": 0, "deal_set_sha256": deal_set_sha256(deal_specs),
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in reports),
        "shards": [dict(deal_offset=r.get("deal_offset", 0), deals=r["deals"],
                        elapsed_seconds=r["elapsed_seconds"],
                        **{k: r[k] for k in ("evaluator", "shards") if k in r}) for r in reports],
        **summarize(per_deal, first["seed"], bootstrap_samples),
        "decisions": sum(r.get("decisions", 0) for r in reports),
        "danlm_declared_wild_choices": sum(r.get("danlm_declared_wild_choices", 0) for r in reports)})
    return out


def replay(report: dict, deal: int | None = None) -> dict:
    """Verify recorded choices and settlements without either model. Deal IDs are shard-local."""
    import gd
    from eval.danlm.plays import action_vector, is_wild_declaration
    from infra.history_artifacts import engine_digest

    rows = checked_rows(report)
    if (report.get("referee") != "gd (house rules)" or report.get("mode") != "duplicate"
            or "action_indices" not in rows[0]["legs"][0]):
        raise ValueError("replay requires a pure duplicate report with --record-actions")
    if report.get("engine_digest") != engine_digest():
        raise ValueError("action indices require the recorded engine")
    offset = report.get("deal_offset", 0)
    if type(offset) is not int or offset < 0 or (deal is not None and not 0 <= deal < len(rows)):
        raise ValueError("invalid deal offset or local deal index")
    deals = generate_deals(offset + len(rows), report["seed"], report["tribute_fraction"])[offset:]
    if deal_set_sha256(deals) != report["deal_set_sha256"]:
        raise ValueError("replay deal set mismatch")
    turns, total, declarations = [], 0, 0
    for row in rows if deal is None else [rows[deal]]:
        i = row["deal"]
        for side, leg in enumerate(row["legs"]):
            name = f"deal {i} leg {side}"
            full, canonical, state = start_round(deals[i])
            if not row["scored"] or row["tribute"] != tribute_kind(deals[i], state):
                raise ValueError(f"{name}: invalid score status or tribute")
            declared = 0
            for step, choice in enumerate(leg["action_indices"]):
                if state.phase == gd.Phase.RoundEnd:
                    raise ValueError(f"{name}: extra action at step {step}")
                seat = int(state.to_move)
                ours = seat % 2 == side
                actions = (canonical if ours else full).legal_actions(state)
                if choice >= len(actions):
                    raise ValueError(f"{name}: invalid action at step {step}")
                action = actions[choice]
                if not ours and state.phase == gd.Phase.Play and len(actions) > 1:
                    declared += int(is_wild_declaration(action_vector(action, state.level), state.level))
                if deal is not None:
                    turns.append(dict(leg=side, step=step, seat=seat, phase=state.phase.name,
                                      index=choice, action=repr(action)))
                full.apply(state, action)
                total += 1
            if state.phase != gd.Phase.RoundEnd:
                raise ValueError(f"{name}: incomplete action record")
            result = full.end_round(state)
            if (list(result.order) != leg.get("finish_order") or result.seat_return[side] != leg["reward"]
                    or declared != leg.get("danlm_declared_wild")):
                raise ValueError(f"{name}: replay disagrees with settlement or declarations")
            declarations += declared
    if deal is not None:
        return dict(deal=deal, deal_offset=offset, actions=turns)
    if total != report["decisions"] or declarations != report["danlm_declared_wild_choices"]:
        raise ValueError("replay disagrees with total decisions or declarations")
    return dict(deals=len(rows), legs=2 * len(rows), decisions=total)


def compare(a: dict, b: dict, seed: int = 0, bootstrap_samples: int = 2000) -> dict:
    """Leg-by-leg difference of two reports of the same deals (``b`` minus ``a``)."""
    if (not a.get("deal_set_sha256") or a["deal_set_sha256"] != b["deal_set_sha256"]
            or a["deals"] != b["deals"]):
        raise ValueError("the two reports are of different deal sets")
    scores_a, scores_b, legs_differ, deals_differ, examples = [], [], 0, 0, []
    any_leg_differ = 0
    trace = {"legs_compared": 0, "legs_different": 0, "examples": []}
    same_engine = a.get("engine_digest") and a["engine_digest"] == b.get("engine_digest")
    for da, db in zip(checked_rows(a), checked_rows(b), strict=True):
        if not (da["scored"] and db["scored"]):
            continue
        scores_a.append(da["score"])
        scores_b.append(db["score"])
        if same_engine:
            for side, (left, right) in enumerate(zip(da["legs"], db["legs"], strict=True)):
                if "action_indices" not in left or "action_indices" not in right:
                    continue
                trace["legs_compared"] += 1
                if left["action_indices"] != right["action_indices"]:
                    trace["legs_different"] += 1
                    if len(trace["examples"]) < 20:
                        pairs = zip_longest(left["action_indices"], right["action_indices"])
                        step = next(j for j, (x, y) in enumerate(pairs) if x != y)
                        trace["examples"].append(dict(deal=da["deal"], leg=side, step=step))
        changed = [i for i in (0, 1) if da["legs"][i]["reward"] != db["legs"][i]["reward"]]
        legs_differ += len(changed)
        any_leg_differ += bool(changed)
        deals_differ += da["score"] != db["score"]
        if changed and len(examples) < 20:
            examples.append({"deal": da["deal"], "legs": changed,
                             "a": [leg["reward"] for leg in da["legs"]],
                             "b": [leg["reward"] for leg in db["legs"]]})
    if not scores_a:
        raise ValueError("no deals scored by both reports")
    diffs = np.subtract(scores_b, scores_a)
    return {"deals_compared": len(diffs), "legs_compared": 2 * len(diffs),
            "legs_with_a_different_reward": legs_differ, "deals_with_a_different_score": deals_differ,
            "deals_with_a_different_leg_reward": any_leg_differ,
            "a_levels_per_round": float(np.mean(scores_a)), "b_levels_per_round": float(np.mean(scores_b)),
            "mean_difference_b_minus_a": float(np.mean(diffs)),
            "difference_ci95": list(bootstrap_interval(diffs, seed, bootstrap_samples))
            if len(diffs) > 1 else None,
            "examples": examples, "action_indices": trace}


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
    p.add_argument("--danlm-cache", action="store_true",
                   help="incrementally encode public play history separately for each DanLM seat")
    p.add_argument("--record-actions", action="store_true",
                   help="store each local legal-action index for model-free replay")
    p.add_argument("--batch-size", type=int,
                   help="group this many duplicate deals per worker for greedy Borel play")
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--deal-offset", type=int, default=0,
                   help="first deal of the seed's sequence to play (for shards)")
    p.add_argument("--weights", default=None,
                   help="DanLM v1 weight file (default: DANLM_V1_WEIGHTS, else the DanLM checkout)")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("merge", help="combine shard reports")
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--expected-deals", type=int, help="reject incomplete evaluations")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("compare", help="leg-by-leg difference of two reports of the same deals")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--output", type=Path, default=None)
    p = sub.add_parser("replay", help="verify recorded actions and settlements without weights")
    p.add_argument("report", type=Path)
    p.add_argument("--deal", type=int, help="show both legs for one zero-based local deal")
    args = parser.parse_args(argv)
    if args.mode == "replay":
        print(json.dumps(replay(json.loads(args.report.read_text()), args.deal), indent=2))
        return 0
    if args.mode == "compare":
        report = compare(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0
    if args.output.exists():
        raise SystemExit(f"Refusing to replace {args.output}")
    if args.mode == "merge":
        report = merge([json.loads(path.read_text()) for path in args.reports],
                       expected_deals=args.expected_deals)
    else:
        report = run_duplicate(args.checkpoint, args.deals, args.seed, args.workers,
                               args.tribute_fraction, weights=args.weights,
                               deal_offset=args.deal_offset, torch_threads=args.threads,
                               batch_size=args.batch_size, danlm_cache=args.danlm_cache,
                               record_actions=args.record_actions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    ci = report["levels_per_round_ci95"] or [float("nan")] * 2
    print(f"{report['checkpoint_name']} vs DanLM v1 (gd referee): {report['levels_per_round']:+.4f} "
          f"[{ci[0]:+.4f}, {ci[1]:+.4f}] over {report['scored_deals']} deals, "
          f"win rate {report['round_win_rate']:.4f}, {report['elapsed_seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
