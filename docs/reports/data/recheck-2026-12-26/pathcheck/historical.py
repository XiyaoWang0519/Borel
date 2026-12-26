"""Repeat the source comparison, keeping the CPU, PyTorch and gd fixed.

Run with WORK pointing at the archive used by replay.py.

    P=docs/reports/data/recheck-2026-12-26/pathcheck
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    for rev in 0cb9860775bd bcc0c5b2d35f; do
        dest=$(mktemp -d)
        git archive "$rev" eval train infra | tar x -C "$dest"
        PYTHONPATH="$dest:python:oracle:." python -B "$P/historical.py" --work "$WORK"
    done

The two historical revisions both gave the result in historical.json.
The current gd build suffices for this source-only diagnostic.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch

from eval.danlm.pure import DanLMPlayer, PureDanLM
from eval.danlm.pure_arena import SEATINGS
from eval.policies import load_policy
from eval.v1t import arena

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(1)
policy = load_policy(str(args.work / "close1217/u068722.slim.pt"))
dan = DanLMPlayer(PureDanLM(args.work / "borel2-formal-20261221/live/danlm.pt"))
deal = arena.generate_deals(3521, 2026111001)[3520]
apply = arena.apply_and_observe
trace = []


def record(engine, state, action, listeners):
    key = None if action.type in ("Pass", "JokerBomb") else int(action.key)
    trace.append((int(state.to_move), action.type, tuple(sorted(map(int, action.cards))), key))
    return apply(engine, state, action, listeners)


with patch.object(arena, "apply_and_observe", record):
    output = arena.play_leg(deal, SEATINGS[1][1], policy, dan, random.Random(2026111001 + 3520))
print(json.dumps(dict(policy_id=policy.policy_id, checkpoint_id=policy.checkpoint_id,
                      torch=torch.__version__, reward=output["returns"][1],
                      decisions=output["decisions"],
                      trace_sha256=sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()),
                 indent=2))
