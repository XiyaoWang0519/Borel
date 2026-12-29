"""Exercise old and new buffer implementations under identical small CPU updates."""

from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np
import torch

from comparison import init
from tests.support.comparison import EXCLUDED_KEYS, record
from tests.support.grid import config
from tests.test_history_vrpo import _vrpo_cfg
from tests.test_learned_tribute_train import learned_config
from train import history_ppo


def compare(a, b, out, path=""):
    if isinstance(a, (torch.Tensor, np.ndarray)):
        if isinstance(a, torch.Tensor):
            a, b = a.numpy(), b.numpy()
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), path
        out["arrays"] += 1
        out["bytes"] += a.nbytes
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k, v in a.items():
            compare(v, b[k], out, path + "/" + str(k))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, out, path + "/" + str(j))
    else:
        assert a == b, (path, a, b)


def simulate(cfg, path, buffer):
    with patch.object(history_ppo, "SequenceRolloutBuffer", buffer):
        trainer = history_ppo.HistoryTrainer(cfg, path)
        assert type(trainer.buffer) is buffer
        trainer.collector.choice_log = []
        lines = [trainer.update() for _ in range(2)]
        result = record(trainer, lines)
        result["progress"].pop("elapsed_seconds")
        result["lines"] = [{k: v for k, v in row.items() if k not in EXCLUDED_KEYS} for row in lines]
        return result


root = Path(sys.argv[1])
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
old, new = (type(init(root / k / "buffer.py")) for k in ("old", "new"))
for key, cfg in [
    ("grid", config(rollout_kv_cache=True, steps_per_update=112)),
    ("exchange", learned_config()),
    ("vrpo", _vrpo_cfg(steps_per_update=96)),
]:
    results = [
        simulate(cfg, root / "training" / (key + str(n)), implementation)
        for n, implementation in enumerate((old, new))
    ]
    info = dict(
        name=key, arrays=0, bytes=0, samples=[row["update_samples"] for row in results[0]["lines"]]
    )
    compare(*results, info)
    assert min(info["samples"]) > 0
    print(json.dumps(info), flush=True)
