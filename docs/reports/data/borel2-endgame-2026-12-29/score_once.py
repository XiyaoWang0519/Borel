"""Interleave two eval modules at the same four sampled worlds in each late position."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import gd
import numpy as np
import torch

from eval.history_policy import apply_and_observe, resolve_forced_passes
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, sha256, source_identity
from train.public_history import PublicStream

POLICY = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"
ACTOR = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
CONFIG = dict(
    sampler="conditional",
    top_actions=3,
    max_worlds=4,
    min_worlds=4,
    max_rollout_steps=0,
    selection="mean",
    value_margin=0,
    rollout_batch_size=12,
    rollout_kv_cache=True,
    time_ms=600000,
)


def package(root, label):
    folder = root / "eval"
    name = "isolated_" + label
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return (importlib.import_module(name + ".search"), importlib.import_module(name + ".search_rollout"))


class Log:
    def __init__(self, seed):
        self.stream = PublicStream(seed)

    def observe(self, event):
        self.stream.append(event)


def position(i):
    target = 4 * (i % 4)
    for skip in range(1000):
        seed = 3510300000 + i + (32 * skip if i >= 0 else -32 * skip)
        engine, s, record = gd.Engine(), gd.MatchState(), Log(seed)
        engine.auto_pass = False
        engine.new_match(s, seed)
        while True:
            if s.phase == gd.Phase.RoundEnd:
                engine.end_round(s)
                if s.winner >= 0 or s.round_index > target:
                    break
                engine.begin_round(s)
            resolve_forced_passes(engine, s, [record])
            if s.phase == gd.Phase.RoundEnd:
                continue
            moves = engine.legal_actions(s)
            if s.round_index == target and s.phase == gd.Phase.Play and len(moves) >= 3:
                counts = [s.hand_size(j) for j in range(4) if j != s.to_move]
                if sum(counts) <= 12 and counts.count(0) <= 1:
                    return (engine, s, moves, record.stream), dict(
                        seed=seed, retries=skip, round=target, prefix=record.stream.prefix
                    )
            apply_and_observe(engine, s, moves[engine.greedy(s)], [record])
    raise ValueError(("missing position", i))


def key_bytes(key):
    if type(key) is bytes:
        return len(key)
    return sum(map(key_bytes, key)) if type(key) is tuple else 0


def code(arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.tobytes())
    return digest.hexdigest()


class Trace:
    def __init__(self, player, roll):
        self.score = player.blueprint.actor.candidate_logits
        self.old_move = roll.apply_and_observe
        self.old_sample = player.sample_world
        self.old_roll = roll.rollout_values
        self.moves = []
        self.samples = []
        self.scores = []
        self.entries = 0
        self.size = 0

    def sample(self, *args):
        value = self.old_sample(*args)
        self.samples.append(hashlib.sha256(value.serialize()).hexdigest())
        return value

    def logits(self, *args, **kw):
        result = self.score(*args, **kw)
        assert torch.isfinite(result).all()
        self.scores.append((result.numel(), code([result.numpy()])))
        return result

    def move(self, engine, state, action, listeners):
        legal = engine.legal_actions(state)

        def key(a):
            return (*a.as_tuple(), a.wilds, a.fh_pair_rank)

        (index,) = (n for n, x in enumerate(legal) if key(x) == key(action))
        self.moves.append((int(state.to_move), len(legal), index))
        return self.old_move(engine, state, action, listeners)

    def simulate(self, *args):
        result = self.old_roll(*args)
        memo = args[-1]
        self.size = sum(map(key_bytes, memo))
        self.entries = len(memo)
        return result

    def evidence(self, before):
        offset = 2 if before else 1
        if before:
            assert self.scores[0] == self.scores[1]
        return dict(
            keys=self.entries,
            worlds=self.samples,
            root=self.scores[0],
            scores=self.scores[offset:],
            moved=len(self.moves),
            trajectory=hashlib.sha256(json.dumps(self.moves).encode()).hexdigest(),
        )


def run(tag, modules, model, root, i, record):
    engine, s, actions, stream = root
    h = code(stream.arrays())
    state = s.serialize()
    decl, roll = modules
    base = decl.HistoryPolicy(model)
    base.start_match(i)
    base.stream = copy.deepcopy(stream)
    cfg = decl.SearchConfig(**CONFIG)
    search = decl.SearchPolicy(base, cfg)
    rng = random.Random(3510400000 + i)
    evidence = {}
    with ExitStack() as stack:
        if record:
            t = Trace(search, roll)
            for obj, attr, method in [
                (model, "candidate_logits", t.logits),
                (roll, "apply_and_observe", t.move),
                (roll, "rollout_values", t.simulate),
                (search, "sample_world", t.sample),
            ]:
                stack.enter_context(patch.object(obj, attr, method))
        start = time.perf_counter()
        cpu = time.process_time()
        k = search.select(engine, s, actions, rng)
        cpu = time.process_time() - cpu
        wall = time.perf_counter() - start
        if record:
            evidence = dict(details=t.evidence(tag == "before"), bytes=t.size)
        else:
            evidence = dict(cpu=cpu, wall=wall)
    (result,) = search.decisions
    assert k == result["choice"] and result["worlds"] == 4 and result["candidates"] == 3
    assert not result.pop("budget_exhausted")
    result.pop("elapsed_ms")
    assert state == s.serialize() and code(base.stream.arrays()) == h and base.decisions == 1
    return dict(
        version=tag,
        result=result,
        belief=code([np.asarray(search._world_weights)]),
        rng=rng.getrandbits(64),
        **evidence,
    )


def measure(modules, actor, i):
    root, fixture = position(i)
    reference = {v: run(v, m, actor, root, i, True) for v, m in modules.items()}
    order = list(modules)
    if i % 2:
        order.reverse()
    timed = [run(v, modules[v], actor, root, i, False) for v in order + order[::-1]]
    return dict(i=i, fixture=fixture, trace=reference, timed=timed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("actor", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    assert __debug__ and sha256(args.actor) == ACTOR
    cfg = {"before": args.before, "after": args.after}
    for folder in cfg.values():
        assert engine_digest(folder) == ENGINE
    ids = {k: source_identity(p) for k, p in cfg.items()}
    left, right = [x["files"] for x in ids.values()]
    assert set(left) == set(right) and {k for k in left if left[k] != right[k]} <= {
        "eval/search.py",
        "eval/history_policy.py",
        "eval/search_rollout.py",
        "tests/test_search.py",
    }
    assert source_identity()["source_sha256"] == ids["after"]["source_sha256"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    packages = {tag: package(folder, tag) for tag, folder in cfg.items()}
    policy = load_policy(str(args.actor))
    assert policy.policy_id == POLICY and not policy.sample and policy.device.type == "cpu"
    meta = dict(
        source={k: v["source_sha256"] for k, v in ids.items()},
        policy=POLICY,
        actor=ACTOR,
        engine=ENGINE,
        torch=str(torch.__version__),
        numpy=np.__version__,
        config=CONFIG,
        threads=torch.get_num_threads(),
        device=str(policy.device),
    )
    print(meta, flush=True)
    args.dest.mkdir(exist_ok=True, parents=True)
    for i in [-1] if args.smoke else range(32):
        file = args.dest / f"position-{i:02}.json.gz"
        if file.exists():
            continue
        start = time.perf_counter()
        out = measure(packages, policy.actor, i)
        out["meta"] = meta
        with file.open("xb") as f:
            f.write(
                gzip.compress(json.dumps(out, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
            )
        a, b = out["trace"].values()
        assert a["details"] == b["details"] and b["bytes"] <= a["bytes"]
        for r in [b, *out["timed"]]:
            assert all(a[k] == r[k] for k in ("result", "rng", "belief"))
        print(
            i,
            out["fixture"],
            a["details"]["moved"],
            a["bytes"],
            b["bytes"],
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    assert all(source_identity(folder) == ids[tag] for tag, folder in cfg.items())


if __name__ == "__main__":
    main()
