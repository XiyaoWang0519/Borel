"""Probe the closest top-two decisions on the non-double mismatches.

Run as replay.py. Also run in a fresh process with MKL_CBWR=COMPATIBLE
or ATEN_CPU_CAPABILITY=default to test CPU sensitivity. Neither environment recreates the old Mac binary.
"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import gd
import numpy as np
import torch

from eval.danlm.bridge import decode_play, normalize_action
from replay import archives, models, play


def probe(work: Path) -> dict:
    deals, changed, new, _ = archives()
    policy, dan = models(work, 36000, new)
    select, decide = policy.select, dan.decide_from_actions
    results = []

    def alternative(scores, chosen, actions, who):
        if len(scores) < 2:
            return chosen
        step = policy.events_seen + 1
        other = next(int(k) for k in np.argsort(-scores, kind="stable") if k != chosen)
        gap = float(scores[chosen]) - float(scores[other])
        positions.append((gap, step, who, actions[chosen].type, actions[other].type))
        return other if step == switch else chosen

    def sketch(engine, state, actions, rng):
        chosen = select(engine, state, actions, rng)
        if state.phase != gd.Phase.Play:
            return chosen
        with torch.inference_mode():
            inputs = policy.decision_inputs(engine, state, actions)
            scores = policy.actor.score_candidates(inputs)[0].numpy()
        return alternative(scores, chosen, actions, "Sketch")

    def opponent(state, actions):
        result = decide(state, actions)
        if result.phase == "play":
            rows = [decode_play(row, dan.round.level) for row in result.legal]
            idx = alternative(result.q, result.choice, rows, "DanLM")
            if idx != result.choice:
                result.action = next(a for a in actions if normalize_action(a) == rows[idx])
        return result

    with (patch.object(policy, "select", sketch), patch.object(dan, "decide_from_actions", opponent)):
        for i, j, kind, old, current in changed:
            if kind == "double":
                continue
            switch, positions = None, []
            actual, trace, _, _ = play(deals[i], i, j, policy, dan)
            positions.sort()
            gap, switch, who, first, second = positions[0]
            result = dict(deal=i, leg="ab"[j], tribute=kind, old=old, new=current, cpu=actual,
                          step=switch, mover=who, seat=trace[switch - 1][0],
                          chosen=first, runner_up=second, gap=gap,
                          next_smallest_gap=positions[1][0])
            other, moves, _, _ = play(deals[i], i, j, policy, dan)
            assert moves[:switch - 1] == trace[:switch - 1] and moves[switch - 1] != trace[switch - 1]
            results.append(dict(result, runner_up_then_greedy=other))
    result = dict(torch=torch.__version__, mkl_cbwr=os.getenv("MKL_CBWR"), legs=results)
    if "ATEN_CPU_CAPABILITY" in os.environ:
        result["aten_cpu_capability"] = os.environ["ATEN_CPU_CAPABILITY"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(probe(parser.parse_args().work), indent=2))
