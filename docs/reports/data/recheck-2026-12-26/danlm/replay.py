"""From the repo root with gd on PYTHONPATH, run with --work PATH_TO_LOCAL_ARCHIVES.

No old code or model is fetched. The two archive switches are local to these
replays. Never use historical exchange visibility for production evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from unittest.mock import patch

import gd
import numpy as np
import torch

from eval.danlm import rounds
from eval.danlm.bridge import card_ours_to_theirs
from eval.danlm.plays import action_identity
from eval.danlm.pure import DanLMPlayer, PureDanLM
from eval.danlm.pure_arena import SEATINGS
from eval.danlm.results import checked_rows
from eval.duplicate import bootstrap_interval, deal_set_sha256
from eval.policies import load_policy

DATA = Path("docs/reports/data")
SEED = 2026111001


def read(name: str) -> dict:
    with gzip.open(DATA / name) as stream:
        return json.load(stream)


def models(work: Path, update: int, ref: dict):
    checkpoint, = work.glob(f"*-greedy-fresh-2026-11-30/eval/u{update}.slim.pt")
    policy = load_policy(str(checkpoint))
    assert policy.checkpoint_id == ref["checkpoint_id"] and policy.heuristic_tribute
    if "policy_id" in ref:
        assert policy.policy_id == ref["policy_id"]
    weights = work / "borel2-formal-20261221/live/danlm.pt"
    assert sha256(weights.read_bytes()).hexdigest() == ref["danlm_weights_sha256"]
    return policy, DanLMPlayer(PureDanLM(weights))


def play(deal, i, j, policy, dan, old_back=False, old_count=False):
    """Reproduce the two pre-0e8ba89 inputs independently, keeping gd's actual actions."""
    trace, backs = [], []
    apply, emit, prefix = rounds.apply_and_observe, policy.observe, dan.back_prefix

    def record(engine, state, action, listeners):
        seat = int(state.to_move)
        trace.append((seat, *action_identity(action)))
        if state.phase == gd.Phase.BackTribute:
            backs.append((seat, dan.round.back_to(seat), card_ours_to_theirs(action.cards[0])))
        return apply(engine, state, action, listeners)

    def back_prefix(history):
        if old_back and backs:
            # Only DanLM's second return decision could see its partner's return.
            assert len(backs) == 1 and history.is_double and len(history.records) == 2
            with patch.object(history, "records", history.records + backs):
                return prefix(history)
        return prefix(history)

    def observe(event):
        if (old_count and event.phase == int(gd.Phase.Tribute)
                and dan.round.is_double and policy.events_seen == 0):
            assert event.cards_left == 26
            event = replace(event, cards_left=27)
        emit(event)

    with (patch.object(rounds, "apply_and_observe", record),
          patch.object(policy, "observe", observe), patch.object(dan, "back_prefix", back_prefix)):
        result = rounds.play_round(deal, SEATINGS[j][1], policy, dan, random.Random(SEED + i))
    return (result["returns"][j], result["decisions"]), trace, backs, result["declared_wild"]


def archives():
    old = read("sketch-u33728-2026-12-05/danlm-u36000-20000.json.gz")
    new = read("borel1-head-to-head-2026-12-19.json.gz")["danlm"]["Sketch"]
    deals = rounds.generate_deals(old["deals"], SEED)
    for report in (old, new):
        assert report["seed"] == SEED and report["tribute_fraction"] == 0.5
        assert deal_set_sha256(deals[:report["deals"]]) == report["deal_set_sha256"]
    for key in ("checkpoint_id", "checkpoint_sha256"):
        assert old[key] == new[key]
    changed, delta = [], []
    counts = Counter()
    for a, b in zip(checked_rows(old)[:new["deals"]], checked_rows(new), strict=True):
        assert a["scored"] and b["scored"] and a["tribute"] == b["tribute"]
        delta.append(b["score"] - a["score"])
        for j, (x, y) in enumerate(zip(a["legs"], b["legs"])):
            before = (x["reward"], x["decisions"])
            after = (y["reward"], y["decisions"])
            if before != after:
                changed.append((a["deal"], j, a["tribute"], before, after))
                counts["score"] += before[0] != after[0]
                counts["length"] += before[1] != after[1]
                counts["winner"] += x["round_win"] != y["round_win"]
    ci = np.mean(delta) + np.array([-1.96, 1.96]) * np.std(delta, ddof=1) / np.sqrt(len(delta))
    summary = dict(deals=len(delta), changes=counts, legs_changed=len(changed),
                   new_minus_old=float(np.mean(delta)), paired_normal95=ci.tolist(),
                   paired_bootstrap95=bootstrap_interval(delta, SEED, 10000),
                   policy_id=new["policy_id"], danlm_sha256=new["danlm_weights_sha256"],
                   old_danlm_sha256=old.get("danlm_weights_sha256"),
                   sources=[r["source_sha256"] for r in (old, new)])
    return deals, changed, new, summary


def exchange(work: Path) -> dict:
    deals, changed, new, summary = archives()
    policy, dan = models(work, 36000, new)
    groups = {"score_changed": Counter(), "length_only": Counter()}
    for i, j, kind, before, after in changed:
        if kind != "double":
            continue
        group = groups["score_changed" if before[0] != after[0] else "length_only"]
        group["legs"] += 1
        current, trace, backs, _ = play(deals[i], i, j, policy, dan)
        group["current_matches_new"] += current == after
        for label, back, count in (("old_back", True, False), ("old_count", False, True),
                                   ("both", True, True)):
            pair, moves, returns, _ = play(deals[i], i, j, policy, dan, back, count)
            group[label + "_matches_old"] += pair == before
            group[label + "_changes_return"] += returns != backs
            group[label + "_changes_play"] += moves[4:] != trace[4:]
    return dict(summary, match="signed reward and decision count", double=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(exchange(args.work), indent=2))
