"""Compare the learned state from the same handoff, ignoring runtime receipts."""
import collections
import json
from pathlib import Path
import sys

import numpy as np
import torch
from train.ckpt import load_checkpoint


def compare(before, after, name, counts):
    assert type(before) is type(after), name
    if isinstance(before, torch.Tensor):
        assert before.dtype == after.dtype and before.shape == after.shape, name
        assert torch.equal(before.contiguous().reshape(-1).view(torch.uint8),
                           after.contiguous().reshape(-1).view(torch.uint8)), name
        counts[name.split("/")[0]] += 1
    elif isinstance(before, np.ndarray):
        assert before.dtype == after.dtype and before.shape == after.shape, name
        assert before.tobytes() == after.tobytes(), name
    elif isinstance(before, dict):
        assert before.keys() == after.keys(), name
        for key in before:
            compare(before[key], after[key], f"{name}/{key}", counts)
    elif isinstance(before, (tuple, list)):
        for i, (b, a) in enumerate(zip(before, after, strict=True)):
            compare(b, a, f"{name}/{i}", counts)
    else:
        assert before == after, name


def compare_run(root: Path) -> dict:
    if not __debug__:
        raise RuntimeError("assertions required")
    observations = {tag: json.loads((root / tag / "result.json").read_bytes())
                    for tag in ("first", "middle", "origin", "fixed", "direct", "old_again", "fixed_again")}
    older, middle, original, fixed, direct, gap, again = observations.values()
    assert gap["progress"]["global_snapshot_counts_through_update"] == 3 and gap["update"] == 4
    assert again["progress"]["global_snapshot_counts_since_update"] == 4
    assert again["progress"]["global_snapshot_counts_through_update"] == 5
    assert again["written_global"] == again["step"] and again["local"] == gap["local"] + again["step"]
    assert older["written_global"] == middle["progress"]["global_snapshot_decisions"]
    assert middle["written_global"] is None and middle["step"] > 0
    assert original["written_global"] == older["written_global"] + original["step"]
    assert original["written_global"] + middle["step"] == original["local"] == fixed["local"]
    assert fixed["written_global"] == fixed["step"] == original["step"]
    assert fixed["progress"]["global_snapshot_counts_since_update"] == 2
    assert fixed["progress"]["global_snapshot_counts_through_update"] == 3
    assert direct["written_global"] == older["written_global"] + direct["step"]
    before, after = [load_checkpoint(root / tag / "latest.pt") for tag in ("origin", "fixed")]
    tensors = collections.Counter()
    for name in ("model", "critic", "optimizer", "population", "rng", "config", "model_config",
                 "seed", "lineage", "resume_count", "config_changes"):
        compare(before[name], after[name], name, tensors)
    def kept(state):
        return {k: v for k, v in state["progress"].items()
                if k != "elapsed_seconds" and not k.startswith("global_snapshot_")}
    compare(kept(before), kept(after), "progress", tensors)
    if "minibatches" in fixed:
        assert all(row["minibatches"] > 0 and row["samples"] > 0 for row in observations.values())
        assert tensors["optimizer"] > 0
    return dict(runs=observations, equal_tensors=dict(tensors), common_progress=kept(before))


if __name__ == "__main__":
    print(json.dumps(compare_run(Path(sys.argv[1])), indent=2))
