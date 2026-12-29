"""Drive two versions of SequenceRolloutBuffer from identical live decisions."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import gd
import numpy as np
import torch

from eval.policies import load_policy
from train.history_rollout import HistoryCollector, MatchEventStore
from train.history_response import opponent_response_labels, next_leader_labels

SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"


def init(path):
    name = "buffer_" + path.parent.name
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.SequenceRolloutBuffer()


class Both:
    def __init__(self, files, seed):
        self.buffers = [init(f) for f in files]
        self.calls = seed % 2
        self.times = np.zeros(2)

    def pair(self, fn, *args, **kw):
        out = [None, None]
        self.calls += 1
        for i in [self.calls % 2, 1 - self.calls % 2]:
            start = time.process_time()
            out[i] = getattr(self.buffers[i], fn)(*args, **kw)
            self.times[i] += time.process_time() - start
        return out

    def add_step(self, **kw):
        a, b = self.pair("add_step", **kw)
        assert a == b
        return a

    def finish_rounds(self, results):
        self.pair("finish_rounds", results)

    def __len__(self):
        a, b = self.buffers
        assert len(a) == len(b)
        return len(a)

    def inspect(self, store):
        a, b = self.buffers
        assert a.open == b.open
        assert [vars(r) for r in a.trajectories] == [vars(r) for r in b.trajectories]
        first, second = self.pair("compact")
        assert first.keys() == second.keys()
        dig = hashlib.sha256()
        for name, x in sorted(first.items()):
            y = second[name]
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name
            dig.update(name.encode())
            dig.update(x.tobytes())
        for name in ("samples", "value", "returns", "advantage", "reward", "done"):
            x, y = getattr(a, name), getattr(b, name)
            assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), name
            dig.update(x.tobytes())
        for label in (opponent_response_labels, next_leader_labels):
            if len(a.samples):
                x, y = [label(buffer, store, buffer.samples) for buffer in (a, b)]
                assert x.tobytes() == y.tobytes()
                dig.update(x.tobytes())
        # Count backing array storage once per underlying allocation.
        size = []
        for buf in self.buffers:
            allocations = {}
            for block in [buf.compact(), *buf.chunks]:
                for arr in block.values():
                    while isinstance(arr.base, np.ndarray):
                        arr = arr.base
                    allocations[id(arr)] = arr.nbytes
            size.append(sum(allocations.values()))
        assert size[1] <= size[0] and size[1] == sum(x.nbytes for x in second.values())
        return dict(
            rows=len(a),
            candidates=len(first["cand"]),
            samples=len(a.samples),
            arrays=size,
            sha256=dig.hexdigest(),
        )


def run(actor, paths, tables, updates, steps, seed):
    env = gd.VecEnv(
        num_envs=tables, num_threads=1, seed=seed, log_public_actions=True, log_env_limit=tables
    )
    store = MatchEventStore()
    buffers = Both(paths, seed)
    collector = HistoryCollector(
        env, actor, store, buffers, torch.Generator().manual_seed(seed), kv_cache=True, host_bytes=True
    )
    rng = np.random.default_rng(seed)
    for update in range(updates):
        buffers.times[:] = 0
        stats = collector.collect(steps, version=update)
        v = rng.normal(size=len(buffers)).astype(np.float32)
        x, y = buffers.pair("finalize", v)
        assert x == y
        data = buffers.inspect(store)
        a, b = buffers.pair("next_iteration")
        assert a == b
        carried = buffers.inspect(store)
        store.prune(a)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    update=update,
                    decisions=stats.decisions,
                    rounds=stats.rounds,
                    fresh=stats.learner_rows,
                    final=data,
                    carried=carried,
                    buffer_cpu=buffers.times.tolist(),
                ),
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy")
    p.add_argument("files", type=Path, nargs=2)
    p.add_argument("--tables", default=128, type=int)
    p.add_argument("--steps", default=64, type=int)
    p.add_argument("--updates", default=4, type=int)
    p.add_argument("--seeds", default=2, type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = load_policy(args.policy)
    assert policy.policy_id == SKETCH and __debug__
    for i in range(args.seeds):
        run(policy.actor, args.files, args.tables, args.updates, args.steps, 3294800000 + i)
