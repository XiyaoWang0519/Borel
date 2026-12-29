"""Measure the top-two gap and all three exit choices on every actual training decision without modifying the chosen actions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import gd
import numpy as np
import torch

from bench import borel3_speed as speed
from infra.history_artifacts import engine_digest, source_identity
from train.borel3 import rollout

SOURCE = "e7988135dab4fcf334695e1cc51eae40a972e64eafaed8d296c030a863833034"
DEPTHS = (1, 2, 4)


class Census(speed.Trainer):
    def collect(self):
        original = self.actor._score
        screen = rollout.depth_choices
        calls = []
        inspected = []

        def census(obs, cand, rows, layout, history, visible, depths, **kw):
            args = (obs, cand, rows, layout, history, visible)
            real = original(*args, depths, **kw)
            if kw.get("sampled") is None:
                return real
            assert not torch.is_grad_enabled()
            extra = original(*args, DEPTHS)
            data = (
                torch.stack(
                    [real[0].logits]
                    + [extra[k].logits for k in DEPTHS]
                    + [extra[k].log_probs for k in (1, 4)]
                )
                .cpu()
                .numpy()
            )
            which = kw["sampled"].cpu().numpy()
            sizes = np.bincount(rows.cpu().numpy())
            assert np.all(sizes >= 2) and len(sizes) == len(which)
            for d, values in zip(which, np.split(data, np.cumsum(sizes)[:-1], axis=1), strict=True):
                assert np.isfinite(values).all()
                real_values, one, two, four, logp, logq = values
                err = np.max(np.abs(real_values - values[1 + DEPTHS.index(d)]))
                tv = 0.5 * np.abs(np.exp(logp.astype(float)) - np.exp(logq.astype(float))).sum()
                assert -0.00001 <= tv <= 1.00001
                winner, runner_up = np.partition(real_values, -2)[-2:][::-1]
                calls.append(
                    [
                        len(one),
                        int(d),
                        int(one.argmax()),
                        int(two.argmax()),
                        int(four.argmax()),
                        float(tv),
                        float(err),
                        int(real_values.argmax()),
                        float(winner) - float(runner_up),
                    ]
                )
            return real

        def record(*args, **kwargs):
            moves, one, four = screen(*args, **kwargs)
            inspected.append([len(moves), int(one), int(four)])
            return moves, one, four

        with patch.object(self.actor, "_score", census), patch.object(rollout, "depth_choices", record):
            data = super().collect()
        compact = data.buffer.compact()
        assert len(calls) == len(data.buffer) == data.eligible
        assert [row[1] for row in calls] == data.depths
        np.testing.assert_array_equal(np.array(calls)[:, 0], compact["cand_count"])
        assert max(x[6] for x in calls) < 1e-3
        summary = speed.sample_summary(data, planning=True)
        assert summary["disagreement_pairs"] == sum(s != d for _, s, d in inspected)
        moves = compact["cand"]
        offsets = np.cumsum(compact["cand_count"]) - compact["cand_count"]
        for call, start in zip(calls, offsets, strict=True):
            for index in (call[2], call[4]):
                action = moves[start + index, gd.ACT_TYPE : gd.ACT_KEY]
                assert action.sum() == 1
                call.append(int(action.argmax()))
        self.measurement = dict(
            summary=summary, probes=inspected, rows=calls, table=compact["env"].tolist()
        )
        return data


def run(path, smoke):
    mark = time.perf_counter()
    torch.set_num_threads(1)
    dev = "cpu" if smoke else "cuda"
    if not smoke:
        assert torch.cuda.device_count() == 1
        assert speed.configure_float32_precision(False)["effective"] == "ieee"
    _, model, cases = speed.options(
        [
            "--output",
            "unused",
            "--tables",
            "1" if smoke else "8",
            "--arms",
            "fast64",
            "learner",
            "early",
            "--feedback",
            "--plan-branches",
            "--branch-points",
            "2",
            "--finish-share",
            "1",
        ]
    )
    if smoke:
        model = replace(model, width=32, head_dim=16, move_width=16)
    identity = source_identity()["source_sha256"]
    assert identity == SOURCE
    result = dict(
        source=identity,
        engine=engine_digest(),
        model=asdict(model),
        torch=str(torch.__version__),
        gpu="cpu" if smoke else torch.cuda.get_device_name(),
        config=asdict(cases["early"]),
        steps=[],
        initial=[],
    )
    player = Census(model, cases["reference"], dev)
    for name in ["early"] if smoke else ["early", "fast64", "learner", "early"]:
        player.config = cases[name]
        player.set_precision()
        player.optimizer.zero_grad(set_to_none=True)
        stats = player.update()
        result["steps"].append(dict(arm=name, update=stats["update"], **player.measurement))
        print("checked update", stats["update"], stats["rows"], flush=True)
    del player
    for seed in range(41, 42 if smoke else 57):
        player = Census(model, replace(cases["early"], seed=seed, branch_points=0), dev)
        player.collect()
        result["initial"].append(dict(seed=seed, **player.measurement))
        print("checked initialization", seed, flush=True)
        del player
    result["elapsed"] = time.perf_counter() - mark
    assert source_identity()["source_sha256"] == SOURCE
    with gzip.open(path, "xt") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.path, args.smoke)
