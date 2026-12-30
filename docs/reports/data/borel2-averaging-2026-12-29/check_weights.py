"""Independently verify the two rolling averages, including the inference exports.

Needs the three trusted training files, both averaged files and both exported actors.
No file is written or changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.history_policy import load_history_policy, read_policy_payload
from infra.model_identity import model_digest
from train.ckpt import load_checkpoint


def equal(x, y):
    assert x.dtype == y.dtype and x.shape == y.shape
    assert x.contiguous().numpy().tobytes() == y.contiguous().numpy().tobytes()


@torch.no_grad()
def check(left, right, merged, actor, updates):
    p, q, avg = map(load_checkpoint, (left, right, merged))
    out = read_policy_payload(actor)
    assert "critic" not in avg and not avg["optimizer"] and not avg["rng"]
    assert not any(x in out for x in ("critic", "optimizer", "rng", "population"))
    assert p["lineage"] == q["lineage"] == avg["lineage"] == out["lineage"]
    assert [i["updates"] for i in avg["averaged_from"]] == list(updates)
    assert (
        avg["averaging_method"] == "uniform" and [i["weight"] for i in avg["averaged_from"]] == [0.5] * 2
    )
    assert [p["progress"]["updates"], q["progress"]["updates"]] == list(updates)
    assert all(
        model_digest(c["model"]) == i["model_digest"]
        for c, i in zip((p, q), avg["averaged_from"], strict=True)
    )
    assert p["model"].keys() == q["model"].keys() == avg["model"].keys()
    for k, x in p["model"].items():
        y = q["model"][k]
        if x.is_floating_point():
            expected = ((x.double() + y.double()) / 2).to(x.dtype)
        else:
            equal(x, y)
            expected = x
        equal(expected, avg["model"][k])
    dropped = sorted(set(avg["model"]) - set(out["model"]))
    assert all(k.startswith("teaching_head.") for k in dropped)
    assert avg["model_config"].get("critic_teaching", False) == bool(dropped)
    assert not out["model_config"].get("critic_teaching", False)
    for k, v in out["model"].items():
        equal(avg["model"][k], v)
    agent = load_history_policy(actor)
    assert agent.policy_id == load_history_policy(merged).policy_id
    return dict(
        steps=updates,
        training_tensors=len(p["model"]),
        inference_tensors=len(out["model"]),
        removed=dropped,
        training_digest=model_digest(avg["model"]),
        inference_digest=model_digest(out["model"]),
        policy=agent.policy_id,
        tribute=agent.tribute_policy,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("u14632", "u16120", "u16824", "average", "average_actor", "roll", "roll_actor"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert __debug__
    results = dict(
        average=check(args.u14632, args.u16120, args.average, args.average_actor, (14632, 16120)),
        roll=check(args.u16120, args.u16824, args.roll, args.roll_actor, (16120, 16824)),
    )
    print(json.dumps(results, indent=2))
