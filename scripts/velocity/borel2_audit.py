"""Offline replay of the formal run's handoffs, curve and retention rules.

Run with python -m scripts.velocity.borel2_audit RUN_DIRECTORY. Reads local
receipts only. It never contacts Slurm, loads checkpoints or changes state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

from scripts.borel2_live import DEALS, point

PERIOD = 124
# Job 27769 recorded global steps. Both the earlier runs and the December 27
# kit give each rank a copy of the writer's population counters on resume.
GLOBAL_SOURCE = "b2c3a13e35710742ea2e7a3c0042343edbda3e1c0f3be09dc3a02f264b944ee5"
SNAPSHOT_COUNTS = ("snapshot_decisions", "snapshot_seat_matches")

# Independent receipt for the approved two-card, eight-rank continuation.
# Keep the offline audit usable without torch, gd or the launcher's defaults.
FORMAL_TF32 = frozenset({
    "checkpoint_copy", "checkpoint_overlap", "ddp_fused_local_sum",
    "grid_review_shared", "learner_grid_init_partials", "learner_prefetch",
    "learner_reuse_labels", "learner_review_partials", "rollout_adaptive_trim",
    "rollout_compact_context", "rollout_host_bytes",
})
# Frozen December 27 preflight. The same preset name also supports other
# combinations, so pin this release and every switch, including disabled ones.
FAST_SOURCE = "f81adbe56e490d7e80cc874f3cec80efa15a0ebaff2b2374372510ab36d35d7e"
FAST_RUNTIME = {
    **dict.fromkeys(FORMAL_TF32 | {
        "candidate_split_report", "candidate_tiled_feedback", "compile_learner",
        "ddp_overlap_router", "ddp_shared_snapshots", "learner_adam_graph",
        "learner_candidate_partials", "learner_clip_graph", "microbatch_adaptive",
        "rollout_append_graph", "rollout_decoder_graph", "rollout_fused_readout",
        "rollout_grouped_graph", "rollout_rank_graph", "rollout_reserve_slots",
        "rollout_router_columns", "rollout_short_graph", "rollout_summary_graph",
        "rollout_summary_pages",
    }, True),
    **dict.fromkeys({
        "amp_bf16", "ddp_coordinated_trim", "ddp_shared_adam", "ddp_shared_router",
        "fast_masked_attention", "fp8_ffn", "fused_layer_norm", "grid_review_four_warps",
        "learner_candidate_gate", "learner_cuda_graphs", "learner_head_grad",
        "learner_head_stats", "learner_hidden_forward", "learner_hidden_grad",
        "learner_parallel_norm", "learner_small_attention", "rollout_early_ranks",
        "rollout_fused_residual", "rollout_grouped_tiles", "rollout_live_norm",
    }, False),
    "rollout_trim_cuda_cache": None,
}
HEALTH = ("entropy", "approx_kl", "value_loss", "policy_loss", "actor_grad_norm",
          "critic_grad_norm", "encoder_grad_norm")


def _read(path: Path):
    return json.loads(path.read_bytes())


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _check_health(row: dict, path: Path) -> None:
    bad = []
    for key in HEALTH:
        value = row.get(key)
        if (type(value) not in (float, int) or not math.isfinite(value)
                or (key.endswith("_grad_norm") and value <= 0)):
            bad.append(key)
    _require(not bad, f"invalid metrics {bad} in {path} at {row['update']}")


def _graph_counts(row: dict, counts: dict, path: Path) -> None:
    """Optimizer counters reset each update. Rollout counters span the segment."""
    at = f"{path} at {row['update']}"
    _require(type(row.get("critic_only_steps")) is int and row["critic_only_steps"] == row["minibatches"],
             f"wrong critic pass in {at}")
    # Both graph objects start cold on each update and take their first step eagerly.
    for key in ("adam_graph_counts", "clip_graph_counts"):
        steps = row.get(key)
        _require(isinstance(steps, dict) and steps.keys() == {"eager", "replay"}
                 and all(type(n) is int and n >= 0 for n in steps.values())
                 and steps["eager"] >= 1 and sum(steps.values()) == row["minibatches"],
                 f"invalid {key} in {at}")
        counts[key].update(steps)

    heads = row.get("snapshot_heads")
    _require(isinstance(heads, dict), f"missing snapshot_heads in {at}")
    current = {k: v for k, v in heads.items()
               if "graph_" in k or k.startswith(("summary_page_", "readout_"))}
    previous = counts["snapshot_heads"]
    _require(previous.keys() <= current.keys()
             and all(type(v) is int and v >= previous.get(k, 0) for k, v in current.items()),
             f"invalid cumulative rollout counters in {at}")
    delta = Counter(current)
    delta.subtract(previous)
    for name in ("graph", "rank_graph", "decoder_graph", "append_graph", "summary_graph"):
        attempts, replays = f"{name}_attempts", f"{name}_replays"
        _require((attempts in heads) == (replays in heads) and delta[replays] <= delta[attempts],
                 f"invalid {name} counters in {at}")
    _require(delta["short_graph_replays"] <= delta["graph_replays"]
             and delta["summary_graph_rejected"] <= delta["summary_graph_checks"] <= delta["summary_graph_replays"]
             and delta["summary_page_checks"] + delta["summary_page_writes"] <= delta["summary_page_attempts"],
             f"invalid short, summary or paged graph counters in {at}")
    counts["snapshot_heads"] = current


class _Population(NamedTuple):
    learner_rows: int
    learner_seats: int
    snapshot_decisions: int
    snapshot_seats: int


def _population(row: dict, path: Path) -> _Population:
    pop = row.get("population", {})
    counts = _Population(pop.get("decisions", {}).get("0"), pop.get("seat_matches", {}).get("0"),
                         pop.get("snapshot_decisions"), pop.get("snapshot_seat_matches"))
    _require(all(type(v) is int and v >= 0 for v in counts),
             f"invalid population counters in {path} at {row['update']}")
    return counts


def _participation(row: dict, path: Path, first: bool, carried: int,
                   previous: _Population | None, totals: Counter) -> _Population:
    """A partial hand crosses updates but is dropped at each restart."""
    at = f"{path} at {row['update']}"
    _require(all(type(row.get(k)) is int and 0 <= row[k] <= row["step_decisions"]
                 for k in ("step_learner_rows", "step_matches"))
             and type(row.get("carried_rows")) is int and row["carried_rows"] >= 0,
             f"missing or invalid participation counters in {at}")
    learner = row["step_learner_rows"]
    _require(learner + carried == row["update_samples"] + row["carried_rows"],
             f"unbalanced learner rows in {at}")
    tables = row["step_matches"] + (128 if first else 0)
    totals["assigned_tables"] += tables
    totals["decisions"] += row["step_decisions"]
    totals["learner_rows"] += learner
    totals["update_samples"] += row["update_samples"]
    current = _population(row, path)
    if previous is not None:
        decisions = current.snapshot_decisions - previous.snapshot_decisions
        seats = current.snapshot_seats - previous.snapshot_seats
        _require(0 <= decisions <= row["step_decisions"] - learner
                 and current.learner_rows - previous.learner_rows == learner,
                 f"inconsistent population decisions in {at}")
        _require(0 <= seats <= 3 * tables and current.learner_seats - previous.learner_seats + seats == 4 * tables,
                 f"inconsistent population seats in {at}")
        totals["snapshot_decisions"] += decisions
        totals["snapshot_seat_matches"] += seats
        if "counts_since_update" in row["population"]:
            _require(all(type(row.get(f"step_{name}")) is int for name in SNAPSHOT_COUNTS)
                     and row.get("step_snapshot_decisions") == decisions
                     and row.get("step_snapshot_seat_matches") == seats,
                     f"wrong local snapshot counts in {at}")
    return current


def _check_global(rows: list[dict], paths: list[Path], totals: Counter) -> None:
    """Compare the independent per-rank deltas with the trainer's reductions."""
    for rank, (row, path) in enumerate(zip(rows, paths)):
        at = f"{path} at {row['update']}"
        _require(row["population"].get("counts_since_update") == (12506 if rank else 0)
                 and row.get("global_snapshot_counts_since_update") == 12506,
                 f"wrong snapshot count boundary in {at}")
    for name in SNAPSHOT_COUNTS:
        step = sum(r[f"step_{name}"] for r in rows)
        for row, path in zip(rows, paths):
            for field, expected in ((f"global_step_{name}", step), (f"global_{name}", totals[name])):
                _require(type(row.get(field)) is int and row[field] == expected,
                         f"wrong {field} in {path} at {row['update']}")


def _logs(train: Path, start: int, end: int, identity: dict, *,
          writer: _Population | None = None) -> tuple[dict, list[dict], _Population]:
    # The recovered segment has extra metrics after the last durable update.
    segment = _read(train / "segment.json")
    flags = segment["runtime"]
    fast = identity.get("source") == FAST_SOURCE
    if fast:
        changed = FAST_RUNTIME.keys() ^ flags.keys()
        changed.update(k for k, v in FAST_RUNTIME.items() if flags.get(k) is not v)
        _require(start >= 16824 and segment["preset"] == "l40s-tf32-fast" and not changed,
                 f"unexpected fast runtime preset in {train}, changed flags {sorted(changed)}")
    else:
        enabled = {k for k, v in flags.items() if v}
        _require(segment["preset"] == "l40s-tf32" and enabled == FORMAL_TF32,
                 f"unexpected runtime preset in {train}, changed flags {sorted(enabled ^ FORMAL_TF32)}")
    _require(_read(train / "start.json")["mps"] is True, f"expected MPS in {train}")
    baseline = _read(train / "manifest.json")
    config = baseline["config"]
    _require(config["num_envs"] == 128 and config["steps_per_update"] == 64
             and config["tf32"] is True and baseline["float32_precision"]["effective"] == "tf32",
             f"unexpected table count, rollout or precision in {train}")
    _require(config.get("tribute_policy") == "heuristic", f"unexpected tribute_policy in {train}")
    mismatch = [k for k, v in flags.items() if config.get(k, False) is not v]
    _require(not mismatch, f"runtime settings differ from manifest in {train}: {mismatch}")
    if fast:
        expected = dict(snapshot_probability=.25, actor_epochs=1, critic_epochs=2,
                        minibatch_matches=8, microbatch_matches=4, microbatch_candidates=22000,
                        balance_candidates=False)
        for key, value in expected.items():
            _require(type(config.get(key)) is type(value) and config[key] == value,
                     f"unexpected {key} in {train}")
        # The frozen release omits these options from manifests at their defaults.
        _require(config.get("solo_learner_share", 0.) == 0. and config.get("critic_replay_updates", 0) == 0,
                 f"unexpected solo tables or critic replay in {train}")
    graphs = []
    paths = [(train if not rank else train / f"rank-{rank}") / "metrics.jsonl" for rank in range(8)]
    for rank, path in enumerate(paths):
        manifest = _read(path.with_name("manifest.json"))
        _require(manifest["distributed"]["rank"] == rank, f"wrong rank in {path}")
        _require(manifest["source"]["source_sha256"] == identity["source"]
                 and manifest["engine_digest"] == identity["engine"]
                 and manifest["lineage"] == identity["lineage"], f"identity mismatch in {path}")
        _require(manifest["config"] == config
                 and manifest["float32_precision"] == baseline["float32_precision"]
                 and manifest["distributed"]["world_size"] == 8, f"rank settings differ in {path}")
        if fast:
            counts = dict(rank=rank, adam_graph_counts=Counter(), clip_graph_counts=Counter(),
                          snapshot_heads={})
            graphs.append(counts)
    totals = Counter()
    carried = [0] * len(paths)
    population = [writer] * len(paths)
    global_counts = identity["source"] == GLOBAL_SOURCE
    if global_counts:
        _require(start == 12506 and writer is not None, f"missing population baseline in {train}")
        population[1:] = [_Population(0, 0, 0, 0)] * (len(paths) - 1)
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in paths]
        for update in range(start + 1, end + 1):
            rows = [json.loads(next(stream, b"null")) for stream in streams]
            for rank, (path, row) in enumerate(zip(paths, rows)):
                _require(row is not None and row["update"] == update
                         and all(type(row.get(k)) is int and row[k] > 0
                                 for k in ("minibatches", "update_samples", "global_update_samples")),
                         f"missing learning step in {path} at {update}")
                _check_health(row, path)
                if fast:
                    _graph_counts(row, graphs[rank], path)
                _require(row["float32_precision"] == "tf32" and type(row["step_decisions"]) is int
                         and row["step_decisions"] == 8192 and row["global_step_decisions"] == 65536
                         and row["global_decisions"] == row["update"] * 65536
                         and row["critic_seat_lookup_misses"] == 0,
                         f"unexpected training layout or seat lookup in {path} at {row['update']}")
                _require(row["minibatches"] == rows[0]["minibatches"],
                         f"optimizer step count differs across ranks in {path} at {update}")
                _require(row["global_update_samples"] == rows[0]["global_update_samples"],
                         f"wrong global sample count in {path} at {update}")
                population[rank] = _participation(
                    row, path, update == start + 1, carried[rank], population[rank], totals)
                carried[rank] = row["carried_rows"]
            _require(sum(row["update_samples"] for row in rows) == rows[0]["global_update_samples"],
                     f"rank totals differ in {train} at {update}")
            if global_counts:
                _check_global(rows, paths, totals)
    totals["carried_rows"] = sum(carried)
    if writer is None:
        # Older copies of the local journal can lack the initial u13 metrics.
        for name in SNAPSHOT_COUNTS:
            totals.pop(name, None)
    else:
        totals["rule_decisions"] = totals["decisions"] - totals["learner_rows"] - totals["snapshot_decisions"]
    return dict(totals), graphs, population[0]


def _chain(root: Path, state: dict, *,
           sync_reviews: Sequence[str] = ()) -> tuple[dict, dict[int, set[str]], set[int], dict, dict]:
    unused = list(sync_reviews)
    _require(all(re.fullmatch("[0-9a-f]{64}", pin) for pin in unused), "invalid sync review SHA-256")
    chain = root / "chain"
    initial = _read(root / "verified26377.json")
    start, digest = initial["actual"], initial["expected_latest_sha256"]
    identity = {}
    copies: dict[int, set[str]] = {}
    recovered = set()
    runtime = {}
    participation = {}
    parent = initial["job"]
    writer = None
    seed_log = root / "snapshots" / f"borel2-{parent}" / "train/metrics.jsonl"
    if seed_log.is_file():
        row = json.loads(seed_log.read_bytes().splitlines()[-1])
        _require(row["update"] == start, f"wrong population baseline in {seed_log}")
        writer = _population(row, seed_log)
    reviews = sorted(chain.glob("borel2-*/review.json"), key=lambda p: _read(p)["done"])
    for path in reviews:
        folder = path.parent
        job = int(folder.name.removeprefix("borel2-"))
        if job >= state["job"]:
            continue
        raw_review = path.read_bytes()
        review = json.loads(raw_review)
        verified = (folder / "verified.sha256").read_bytes()
        end = review["done"]
        train = folder / "train"
        resume = _read(train / "start.json")
        segment = _read(train / "segment.json")
        manifest = _read(train / "manifest.json")
        _require(resume["checkpoint_sha256"] == digest and resume["seed"] == initial["seed"]
                 and start == segment["started_update"] == resume["update"] < end,
                 f"broken resume at {job}")
        current = dict(lineage=manifest["lineage"], engine=manifest["engine_digest"],
                       source=manifest["source"]["source_sha256"])
        transition = chain / f"source-after-{parent}.json"
        if identity and transition.exists():
            # The operator pins the handoff in advance. The trainer must independently
            # record the same transition at the actual checkpoint boundary.
            expected = dict(previous_source_sha256=identity["source"], source_sha256=current["source"])
            changes = manifest.get("source_changes", [])
            _require(_read(transition) == expected and changes and
                     all(changes[-1].get(k) == v for k, v in expected.items())
                     and changes[-1].get("at_update") == start
                     and changes[-1].get("engine_changed") is False,
                     f"unverified source transition at {job}")
            identity = dict(identity, source=current["source"])
        _require((not identity or identity == current) and segment["source"] == current["source"]
                 and manifest["distributed"]["world_size"] == 8, f"identity mismatch at {job}")
        identity = current
        timed = segment["stop"] == start + 10**9
        failure = review.get("recovered", False)
        if failure:
            _require((job, end) == (26769, 3720) and review == _read(folder / "recovered.json")
                     and review["account"].startswith(f"{job}|FAILED|1:0|"), "unverified recovery")
        else:
            if timed:
                _require((folder / "time-stop.log").read_text().strip() == str(job),
                         f"missing scheduled stop at {job}")
            if "sync_recovery" in review:
                # Pin the independently reviewed bytes, including the digest of the
                # exact checkpoint list parsed below. Never follow the recorded path.
                pin = hashlib.sha256(raw_review).hexdigest()
                _require(pin in unused, f"incomplete job {job} (missing or incorrect --sync-review-sha256)")
                copy = review["sync_recovery"]
                _require(timed and review.get("start") == start
                         and review["account"].startswith(f"{job}|FAILED|4:0|")
                         and isinstance(copy, str) and not copy.startswith("runs/")
                         and re.fullmatch(r"(?:[\w-][\w.-]*/)+train/latest\.pt", copy)
                         and review.get("verified_sha256") == hashlib.sha256(verified).hexdigest(),
                         f"unverified sync recovery at {job}")
                unused.remove(pin)
            else:
                _require(review["account"].startswith(f"{job}|COMPLETED|0:0|"), f"incomplete job {job}")
            _require(segment["complete"] is not timed and segment["interrupted"] is timed
                     and segment["returncode"] == 0
                     and segment["marks"][-1][0] == end, f"incomplete job {job}")
        totals, graphs, writer = _logs(train, start, end, current, writer=writer)
        _require(totals["update_samples"] == review["samples"], f"sample total at {job}")
        participation[job] = dict(start=start, reviewed_through=end, **totals)
        if graphs:
            runtime[job] = dict(start=start, reviewed_through=end, ranks=graphs,
                                float32_precision=manifest["float32_precision"]["effective"],
                                snapshot_probability=manifest["config"]["snapshot_probability"],
                                compile_learner_requested=manifest["config"]["compile_learner"],
                                compiled_calls=None)
        expected = {f"train/update-{u:06d}.pt": u
                    for u in range(start + 1, end + 1) if u % PERIOD == 0}
        rows = [line.split() for line in verified.decode().splitlines()]
        if not failure and timed:
            journal = _read(folder / "paired.json")
            _require({f"train/{k}": v["sha"] for k, v in journal.items()} ==
                     {f: sha for sha, f in rows if f in expected}, f"paired copy at {job}")
        expected["train/latest.pt"] = end
        _require(len(rows) == review["files"] == len(expected)
                 and {name for _, name in rows} == expected.keys(), f"checkpoint list at {job}")
        for sha, name in rows:
            u = expected[name]
            _require(bool(re.fullmatch("[0-9a-f]{64}", sha)), f"invalid digest at {job}")
            if name == "train/latest.pt" or (failure and u == end):
                _require(sha == review["digest"], f"resume digest at {job}")
            copies.setdefault(u, set()).add(sha)
            if failure:
                recovered.add(u)
        parent, start, digest = job, end, review["digest"]
    _require(not unused, "unused sync review SHA-256")
    _require(bool(identity) and (parent, start, digest) ==
             (state["parent"], state["start"], state["digest"]), "unverified handoff")
    return identity, copies, recovered, runtime, participation


def _score(folder: Path, identity: dict, deal_set: str, copies: dict[int, set[str]]) -> float:
    u = int(folder.name[1:])
    slim, result = _read(folder / "policy.slim.json"), _read(folder / "merged.json")
    _require(slim["updates"] == u and slim["lineage"] == identity["lineage"]
             and slim["dropped"] == ["population"] and slim["checkpoint_id"] == result["checkpoint_id"]
             and (u not in copies or slim["full_sha256"] in copies[u]), f"policy at u{u}")
    shards = [(s["deal_offset"], s["deals"]) for s in result["shards"]]
    _require(any(shards == [(i, size) for i in range(0, DEALS, size)] for size in (200, 500)),
             f"mixed or incomplete shards at u{u}")
    deals = result["per_deal"]
    _require(result["deal_set_sha256"] == deal_set and result["round_legs"] == 2 * DEALS
             and len(deals) == DEALS and all(d["deal"] == i and d["scored"] and len(d["legs"]) == 2
                                              for i, d in enumerate(deals)), f"deals at u{u}")
    score = point(result, slim, identity["engine"])
    _require(score == _read(folder / "point.json"), f"curve at u{u}")
    return score[1]


def protected_updates(reviewed: set[int], recovered: set[int], scores: dict[int, float],
                      pending: set[int]) -> dict[str, list[int]]:
    """Distinct update numbers only. A latest file can share a periodic update."""
    def milestones(interval: int) -> set[int]:
        return {((u + PERIOD // 2) // PERIOD) * PERIOD
                for u in range(interval, max(reviewed) + 1, interval)} & reviewed

    keep = set(sorted(reviewed)[-5:]) | recovered | pending | milestones(10000)
    if scores:
        keep.add(max(scores, key=scores.get))
    return {"protected_full": sorted(keep), "slim_milestones": sorted(milestones(1000))}


def audit(root: Path, *, sync_reviews: Sequence[str] = ()) -> dict:
    """Accept a timed final-sync failure only with its independently approved review digest."""
    chain, live = root / "chain", root / "live"
    state = _read(chain / "state.json")
    identity, copies, recovered, runtime, participation = _chain(root, state, sync_reviews=sync_reviews)
    public = _read(live / "public.json")
    pending = {public["evaluating"]} - {None}
    scores = {}
    deal_set = _read(live / "u1488/merged.json")["deal_set_sha256"]
    for folder in sorted(live.glob("u[0-9]*")):
        if not folder.is_dir():
            continue
        u = int(folder.name[1:])
        if (folder / "point.json").exists():
            scores[u] = _score(folder, identity, deal_set, copies)
        else:
            pending.add(u)
    _require(_read(chain / "state.json") == state, "handoff changed during audit")
    markers = ["chain/STOP", f"chain/intent-{state['job']}", "retention/STOP",
               "retention/PAUSED", "live/STOP", "live/PAUSE_EVAL", "live/LOCAL_ONLY"]
    summary = dict(job=state["job"], reviewed_through=state["start"], identity=identity,
                   observed_markers=[m for m in markers if (root / m).exists()],
                   scored=sorted(scores), pending=sorted(pending), participation=participation,
                   **protected_updates(set(copies), recovered, scores, pending))
    if sync_reviews:
        summary["sync_review_sha256"] = list(sync_reviews)
    if runtime:
        summary["fast_runtime"] = runtime
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sync-review-sha256", action="append", default=[], metavar="SHA256",
                        help="SHA-256 of an independently approved final-sync review.json (repeat per recovery)")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, sync_reviews=args.sync_review_sha256), indent=2))
