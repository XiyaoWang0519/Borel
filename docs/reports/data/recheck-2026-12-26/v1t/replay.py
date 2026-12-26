"""Replay the unmodified V1T fixtures and count all differences after a failure.

Run from the repository root with PYTHONPATH=python:oracle:. and V1T_ONNX set.
Use tests/test_v1t.py for the strict pass/fail test. This diagnostic collects
all four rounds and never uses model choices to advance the game.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import onnxruntime as ort

from eval.v1t import encoder as enc
from eval.v1t.player import V1TModel, V1TPlayer, default_model_path
from tests.helpers import dense, recorded_rounds, replay


def evaluate(player: V1TPlayer, rnd: dict) -> dict:
    worst = 0.0
    bad = changed = decisions = rows = 0
    digest = hashlib.sha256()
    for mine, ref in replay(rnd, player):
        state = dense(ref["state"], enc.DIM_STATE)
        values = {dense(a, enc.DIM_PLAY).tobytes(): v
                  for a, v in zip(ref["actions"], ref["q"], strict=True)}
        actions = [r.tobytes() for r in mine.rows[:, enc.DIM_STATE:]]
        if set(actions) != values.keys() or not np.all(mine.rows[:, :enc.DIM_STATE] == state):
            raise ValueError("state or legal plays differ from the recording")
        expected = np.array([values[key] for key in actions])
        if expected.shape != mine.q.shape or not np.isfinite(mine.q).all():
            raise ValueError("incomplete or non-finite scores")
        digest.update(np.asarray(mine.q, dtype="<f4").tobytes())
        worst = max(worst, float(np.max(np.abs(expected - mine.q))))
        bad += int(np.sum(~np.isclose(mine.q, expected, rtol=1e-4, atol=1e-4)))
        changed += int(not np.array_equal(mine.vector, dense(ref["chosen"], enc.DIM_PLAY)))
        decisions += 1
        rows += len(expected)
    return dict(tribute=rnd["tribute"], decisions=decisions, scored_rows=rows,
                wrong_choice=changed, outside_tolerance=bad, max_abs_error=worst,
                scores_f32le_sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    model = V1TModel(portable=args.portable)
    player = V1TPlayer(model)
    filename = "v1t_reference.json.gz"
    print(json.dumps(dict(
        system=platform.system(), machine=platform.machine(), onnxruntime=ort.__version__,
        python=platform.python_version(), numpy=np.__version__, runtime=model.runtime,
        model_sha256=hashlib.sha256(default_model_path().read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256((Path("tests/fixtures") / filename).read_bytes()).hexdigest(),
        rounds=[evaluate(player, rnd) for rnd in recorded_rounds(filename)],
    ), indent=2, allow_nan=False))
