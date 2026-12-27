"""Diagnose the one known leg-length difference in the two Theorem reports.

Run with PYTHONPATH=python:oracle:. from the repository root. Pass --work
pointing to the trusted local archive. Use a single CPU thread for each run.
A one-action substitution tests sufficiency. Both saved reports lack action traces.
"""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

import gd
import numpy as np
import torch

from eval.danlm import rounds
from eval.danlm.bridge import decode_play, normalize_action
from eval.danlm.plays import action_identity
from eval.danlm.pure import DanLMPlayer, PureDanLM
from eval.danlm.pure_arena import SEATINGS
from eval.duplicate import deal_set_sha256
from eval.policies import load_policy

DATA = Path("docs/reports/data")
INDEX = 3520
LEG = 1


def archive(work: Path) -> tuple:
    with gzip.open(DATA / "theorem-reruns-2026-12-17.json.gz") as stream:
        before = json.load(stream)["standard"]
    with gzip.open(DATA / "borel1-head-to-head-2026-12-19.json.gz") as stream:
        after = json.load(stream)["danlm"]["Theorem"]
    keys = ("checkpoint_id", "policy_id", "checkpoint_sha256", "danlm_weights_sha256",
            "deal_set_sha256", "seed", "tribute_fraction", "deals")
    assert all(before[k] == after[k] for k in keys)
    deals = rounds.generate_deals(before["deals"], before["seed"], before["tribute_fraction"])
    assert len(before["per_deal"]) == len(deals) == 4000
    assert deal_set_sha256(deals) == before["deal_set_sha256"]
    changed = []
    for i, (x, y) in enumerate(zip(before["per_deal"], after["per_deal"], strict=True)):
        assert x["deal"] == y["deal"] == i and x["scored"] and y["scored"]
        assert x["tribute"] == y["tribute"] and len(x["legs"]) == 2
        for j, (a, b) in enumerate(zip(x["legs"], y["legs"], strict=True)):
            assert a["reward"] == b["reward"]
            if a["decisions"] != b["decisions"]:
                changed.append([i, j, a["reward"], a["decisions"], b["decisions"]])
    assert changed == [[INDEX, LEG, 1, 76, 81]]
    shards = []
    for path, merged in ((work / "finish17/shard3200.json", before),
                         (work / "lemma-close1219/raw/Theorem-DanLM-5.json", after)):
        raw = path.read_bytes()
        shard = json.loads(raw)
        offset = shard["deal_offset"]
        assert offset <= INDEX < offset + shard["deals"]
        subset = deals[offset:offset + shard["deals"]]
        assert deal_set_sha256(subset) == shard["deal_set_sha256"]
        assert all(shard[k] == merged[k] for k in (*keys[:4], "source_sha256", "engine_digest",
                                                    "seed", "tribute_fraction"))
        assert shard["per_deal"][INDEX-offset]["legs"] == merged["per_deal"][INDEX]["legs"]
        shards.append(dict(sha256=sha256(raw).hexdigest(), offset=offset, deals=len(subset),
                           local_index=INDEX-offset, engine=shard["engine_digest"]))
    return deals[INDEX], dict({k: before[k] for k in keys}, raw_shards=shards,
                              different_length_fields=["deal", "leg", "reward", "dec17", "dec19"],
                              different_lengths=changed,
                              source_sha256=[d["source_sha256"] for d in (before, after)])


def digest(trace: list) -> str:
    return sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()


def play(deal: gd.DealSpec, policy, dan: DanLMPlayer, seed: int, switch: int | None) -> tuple:
    trace, margins = [], []
    apply, score, decide = rounds.apply_and_observe, policy.actor.score_candidates, dan.decide_from_actions

    def record(engine, state, action, listeners):
        trace.append((int(state.to_move), *action_identity(action)))
        return apply(engine, state, action, listeners)

    def theorem(*args, **kwargs):
        logits, rows = score(*args, **kwargs)
        values = logits.numpy()
        if len(values) > 1:
            first, second = np.sort(values)[-2:][::-1]
            margins.append(dict(step=len(trace) + 1, player="Theorem", gap=float(first) - float(second)))
        return logits, rows

    def opponent(state, actions):
        d = decide(state, actions)
        if len(d.q) < 2:
            return d
        nxt = next(int(i) for i in np.argsort(-d.q, kind="stable") if i != d.choice)
        step = len(trace) + 1
        info = dict(step=step, player="DanLM", gap=float(d.q[d.choice]) - float(d.q[nxt]))
        if d.phase == "play":
            other = decode_play(d.legal[nxt], dan.round.level)
            info.update(seat=int(state.to_move), action=action_identity(d.action),
                        other=[other.type, other.cards, other.key],
                        scores=[float(d.q[d.choice]), float(d.q[nxt])])
            if step == switch:
                d.action = next(a for a in actions if normalize_action(a) == other)
        margins.append(info)
        return d

    with (patch.object(rounds, "apply_and_observe", record),
          patch.object(policy.actor, "score_candidates", theorem),
          patch.object(dan, "decide_from_actions", opponent)):
        r = rounds.play_round(deal, SEATINGS[LEG][1], policy, dan, random.Random(seed + INDEX))
    assert any(m["player"] == "Theorem" for m in margins)
    assert len(trace) == r["decisions"] and r["tribute"] == "single"
    margins.sort(key=lambda z: z["gap"])
    return dict(reward=r["returns"][LEG], decisions=r["decisions"], trace_sha256=digest(trace),
                closest=margins[0], next_gap=margins[1]["gap"]), trace


def probe(work: Path) -> dict:
    deal, archive_info = archive(work)
    ckpt = work / "close1217/u068722.slim.pt"
    weights = work / "borel2-formal-20261221/live/danlm.pt"
    policy = load_policy(str(ckpt))
    assert policy.checkpoint_id == archive_info["checkpoint_id"] and not policy.sample
    assert policy.policy_id == archive_info["policy_id"] and policy.heuristic_tribute
    assert sha256(weights.read_bytes()).hexdigest() == archive_info["danlm_weights_sha256"]
    dan = DanLMPlayer(PureDanLM(weights))
    seed = archive_info["seed"]
    current, trace = play(deal, policy, dan, seed, None)
    assert current["closest"]["player"] == "DanLM"
    step = current["closest"]["step"]
    other, moves = play(deal, policy, dan, seed, step)
    assert moves[:step-1] == trace[:step-1] and moves[step-1] != trace[step-1]
    return dict(archive=archive_info, replay_checkpoint_sha256=sha256(ckpt.read_bytes()).hexdigest(),
                note="Same policy and model digests, repackaged checkpoint. No historical traces in the reports.",
                step_unit="One-based, including exchanges and forced actions. gd card IDs, seats from zero.",
                torch=torch.__version__, mkl_cbwr=os.getenv("MKL_CBWR"), greedy=current,
                first_changed_step=step, shared_prefix_sha256=digest(trace[:step-1]),
                runner_up_then_greedy={k: other[k] for k in ("reward", "decisions", "trace_sha256")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(probe(parser.parse_args().work), indent=2, allow_nan=False))
