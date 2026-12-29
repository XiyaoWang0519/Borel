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
from collections.abc import Sequence
from pathlib import Path

from scripts.borel2_live import DEALS, point

PERIOD = 124

# Independent receipt for the approved two-card, eight-rank continuation.
# Keep the offline audit usable without torch, gd or the launcher's defaults.
FORMAL_TF32 = frozenset({
    "checkpoint_copy", "checkpoint_overlap", "ddp_fused_local_sum",
    "grid_review_shared", "learner_grid_init_partials", "learner_prefetch",
    "learner_reuse_labels", "learner_review_partials", "rollout_adaptive_trim",
    "rollout_compact_context", "rollout_host_bytes",
})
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


def _logs(train: Path, start: int, end: int, identity: dict) -> int:
    # The recovered segment has extra metrics after the last durable update.
    segment = _read(train / "segment.json")
    flags = segment["runtime"]
    enabled = {k for k, v in flags.items() if v}
    _require(segment["preset"] == "l40s-tf32" and enabled == FORMAL_TF32
             and _read(train / "start.json")["mps"] is True,
             f"unexpected MPS or runtime preset in {train}, changed flags {sorted(enabled ^ FORMAL_TF32)}")
    baseline = _read(train / "manifest.json")
    config = baseline["config"]
    _require(config["num_envs"] == 128 and config["steps_per_update"] == 64
             and config["tf32"] is True and baseline["float32_precision"]["effective"] == "tf32",
             f"unexpected table count, rollout or precision in {train}")
    mismatch = [k for k, v in flags.items() if config.get(k, False) is not v]
    _require(not mismatch, f"runtime settings differ from manifest in {train}: {mismatch}")
    totals = [0] * (end - start)
    global_samples = []
    for rank in range(8):
        path = (train if not rank else train / f"rank-{rank}") / "metrics.jsonl"
        manifest = _read(path.with_name("manifest.json"))
        _require(manifest["distributed"]["rank"] == rank, f"wrong rank in {path}")
        _require(manifest["source"]["source_sha256"] == identity["source"]
                 and manifest["engine_digest"] == identity["engine"]
                 and manifest["lineage"] == identity["lineage"], f"identity mismatch in {path}")
        _require(manifest["config"] == config
                 and manifest["float32_precision"] == baseline["float32_precision"]
                 and manifest["distributed"]["world_size"] == 8, f"rank settings differ in {path}")
        with path.open("rb") as stream:
            for i in range(len(totals)):
                row = json.loads(next(stream, b"null"))
                _require(row is not None and row["update"] == start + i + 1
                         and row["minibatches"] > 0 and row["update_samples"] > 0,
                         f"missing learning step in {path} at {start + i + 1}")
                _check_health(row, path)
                _require(row["float32_precision"] == "tf32" and row["step_decisions"] == 8192
                         and row["global_decisions"] == row["update"] * 65536
                         and row["critic_seat_lookup_misses"] == 0,
                         f"unexpected training layout or seat lookup in {path} at {row['update']}")
                if not rank:
                    global_samples.append(row["global_update_samples"])
                else:
                    _require(row["global_update_samples"] == global_samples[i],
                             f"wrong global sample count in {path} at {row['update']}")
                totals[i] += row["update_samples"]
    _require(totals == global_samples, f"rank totals differ in {train}")
    return sum(totals)


def _chain(root: Path, state: dict, *,
           sync_reviews: Sequence[str] = ()) -> tuple[dict, dict[int, set[str]], set[int]]:
    unused = list(sync_reviews)
    _require(all(re.fullmatch("[0-9a-f]{64}", pin) for pin in unused), "invalid sync review SHA-256")
    chain = root / "chain"
    initial = _read(root / "verified26377.json")
    start, digest = initial["actual"], initial["expected_latest_sha256"]
    identity = {}
    copies: dict[int, set[str]] = {}
    recovered = set()
    parent = initial["job"]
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
        _require(_logs(train, start, end, current) == review["samples"], f"sample total at {job}")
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
    return identity, copies, recovered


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
    identity, copies, recovered = _chain(root, state, sync_reviews=sync_reviews)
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
                   scored=sorted(scores), pending=sorted(pending),
                   **protected_updates(set(copies), recovered, scores, pending))
    if sync_reviews:
        summary["sync_review_sha256"] = list(sync_reviews)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sync-review-sha256", action="append", default=[], metavar="SHA256",
                        help="SHA-256 of an independently approved final-sync review.json (repeat per recovery)")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, sync_reviews=args.sync_review_sha256), indent=2))
