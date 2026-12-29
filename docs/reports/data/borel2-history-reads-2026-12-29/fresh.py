"""New uniform hidden hands for the choices that can enter a nonzero contrast."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from recheck import ARCHIVE, TAGS, SITES, LABELS, intervals
from observation import SITES as OBS_SITES

SEED = 32923000000
WORLDS = 64
SOURCE = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"


def tasks(archive: dict, data: dict) -> list[tuple[int, dict, list[int]]]:
    result = []
    for j, row in enumerate(archive["pairs"]):
        union = set()
        for choices in data.values():
            left, right = choices[2*j:2*j+2]
            assert left == right[::-1]
            if len(set(left)) > 1:
                union.update(left)
        if union:
            result.append((j, row, sorted(union)))
    assert len(result) == 131 and sum(len(a) for _, _, a in result)*2*WORLDS == 37248
    return result


class Line:
    def __init__(self, root, state, world, action, engine):
        import gd
        self.state = gd.MatchState.deserialize(state.serialize())
        self.stream = copy.deepcopy(root.stream)
        self.key = (world, action)
        self.moves = root.actions
        self.picks = []
        self.play(engine, action)

    def observe(self, event):
        self.stream.append(event)

    def play(self, engine, action):
        from train.history_events import apply_and_observe
        assert 0 <= action < len(self.moves)
        self.picks.append(int(action))
        apply_and_observe(engine, self.state, self.moves[action], [self],
                          forced=len(self.moves) == 1 and self.moves[action].is_pass)

    def ready(self, engine):
        import gd
        while self.state.phase == gd.Phase.Play:
            self.moves = engine.legal_actions(self.state)
            if len(self.moves) > 1:
                return True
            self.play(engine, 0)
        assert self.state.phase == gd.Phase.RoundEnd
        return False


def finish(engine, policy, root, lines: list) -> None:
    from eval.batched import _greedy_history_choices
    from train.history_inference import BatchedHistoryCache
    cache = BatchedHistoryCache(policy.actor)
    assert not cache._summary_tokens and len(lines) <= 128
    with cache.frozen_weights():
        # Every branch has the same public prefix up to the first choice.
        cache.prefill([(-1, -1)], [root.stream])
        original = cache.entries.pop((-1, -1))
        for line in lines:
            entry = copy.copy(original)
            entry.keys = [x.clone() for x in original.keys]
            entry.values = [x.clone() for x in original.values]
            for name in ("memory", "pos_seat", "pos_round"):
                x = getattr(original, name)
                if x is not None:
                    setattr(entry, name, x.clone())
            entry.stream = line.stream
            assert entry.generation == line.stream.generation
            cache.entries[line.key] = entry
        for _ in range(500):
            lines = [g for g in lines if g.ready(engine)]
            if not lines:
                return
            keys = [g.key for g in lines]
            cache.prune(set(keys))
            streams = [g.stream for g in lines]
            seats = np.array([g.state.to_move for g in lines])
            obs = np.stack([g.state.observation(g.state.to_move) for g in lines])
            cand = np.stack([engine.encode_action(a, g.state, g.state.to_move)
                             for g in lines for a in g.moves])
            offsets = np.cumsum([0] + [len(g.moves) for g in lines])
            sb, enc = cache.encode(keys, streams)
            x = policy.batch_inputs(streams, np.arange(len(lines)), seats, obs, cand, offsets,
                                    stream_batch=sb, round_index=np.zeros(len(lines), dtype=int))
            for g, action in zip(lines, _greedy_history_choices(policy, x, enc, streams), strict=True):
                g.play(engine, int(action))
    raise RuntimeError("unfinished continuation")


def deal(root, i: int, w: int):
    return root.state.determinize_uniform(root.state.to_move, SEED + 1000*i + w)


def replay(engine, root, i: int, rows: list) -> None:
    import gd
    for w, action, reward, order, picks in rows:
        state = deal(root, i, w)
        assert picks[0] == action
        for j in picks:
            assert state.phase == gd.Phase.Play
            moves = engine.legal_actions(state)
            assert 0 <= j < len(moves)
            engine.apply(state, moves[j])
        assert state.phase == gd.Phase.RoundEnd
        end = engine.end_round(state)
        assert list(end.order) == order and end.seat_return[root.state.to_move] == reward


def play(args, todo: list, identity: dict) -> None:
    import gd
    import torch
    from questions import pair, signature
    from eval.duplicate import generate_deals
    from eval.policies import load_policy
    from infra.history_artifacts import engine_digest, source_identity

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert engine_digest() == ENGINE
    if args.actor:
        assert source_identity()["source_sha256"] == SOURCE
    packed = None
    if args.results.is_file():
        if args.actor or not args.replay:
            raise ValueError("generate missing branches in a new directory")
        packed = json.loads(gzip.decompress(args.results.read_bytes()))
        assert len(packed) == len(todo)
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    deals = generate_deals(1024, 2026122598)
    if args.actor:
        policy = load_policy(str(args.actor))
        assert policy.policy_id == SKETCH and not policy.sample
        assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in policy.actor.parameters())
        args.results.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for pos, (_, row, actions) in enumerate(todo[:args.limit]):
        i = row["i"]
        path = args.results / f"{i:04d}.json.gz"
        if packed is not None:
            saved = packed[pos]
        elif path.exists():
            if not args.replay:
                continue
            saved = json.loads(gzip.decompress(path.read_bytes()))
        elif not args.actor:
            raise FileNotFoundError(path)
        else:
            saved = None
        if saved is not None:
            assert saved["i"] == i and saved["identity"] == identity and len(saved["sides"]) == 2
        result = []
        for side, root in enumerate(pair(engine, deals[i], row)):
            if saved is not None:
                replay(engine, root, i, saved["sides"][side])
                continue
            branches = []
            for w in range(WORLDS):
                state = deal(root, i, w)
                assert np.array_equal(state.observation(root.state.to_move), root.obs)
                assert [signature(a) for a in engine.legal_actions(state)] == row["actions"]
                branches.extend(Line(root, state, w, action, engine) for action in actions)
            with torch.inference_mode():
                for k in range(0, len(branches), 128):
                    finish(engine, policy, root, branches[k:k+128])
            here = []
            for g in branches:
                end = engine.end_round(g.state)
                here.append([*g.key, end.seat_return[row["seat"]], list(end.order), g.picks])
            replay(engine, root, i, here)
            result.append(here)
        if saved is None:
            doc = dict(i=i, sides=result, identity=identity)
            with path.open("xb") as stream:
                stream.write(gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0))
        print(pos, i, len(actions), round(time.monotonic()-start, 2), file=sys.stderr, flush=True)


def estimate(todo: list, data: dict, records: list, identity: dict) -> dict:
    import math
    levels = np.full((355, 2, 5), np.nan)
    for (j, row, actions), record in zip(todo, records, strict=True):
        assert record["i"] == row["i"] and record["identity"] == identity and len(record["sides"]) == 2
        for side, runs in enumerate(record["sides"]):
            assert [(r[0], r[1]) for r in runs] == [(w, a) for w in range(WORLDS) for a in actions]
            for _, action, net, order, picks in runs:
                assert picks[0] == action and sorted(order) == [0, 1, 2, 3]
                gain = 4 - order.index((order[0]+2) % 4)
                assert net == (gain if (order[0] - row["seat"]) % 2 == 0 else -gain)
            levels[j, side, actions] = np.asarray([r[2] for r in runs]).reshape(WORLDS, -1).mean(0)
    result = {}
    for name, rows in data.items():
        choices = np.array(rows).reshape(355, 2, -1)
        changed = choices.max(2) != choices.min(2)
        values = np.take_along_axis(levels, choices, axis=2)
        assert np.isfinite(values[changed]).all()
        # Constant choices cancel exactly, even without an absolute value estimate.
        values[~changed] = 0.
        m = values.mean(axis=1)
        sites = OBS_SITES if name == "observation" else SITES
        masks = {**OBS_SITES, 15: "all"} if name == "observation" else LABELS
        differences = {"gain_"+k: m[:, 0] - m[:, bit] for bit, k in masks.items()}
        for bit, label in sites.items():
            differences["shapley_"+label] = sum((m[:, s] - m[:, s|bit]) /
                (len(sites) * math.comb(len(sites)-1, s.bit_count()))
                for s in range(m.shape[1]) if not s & bit)
        assert np.allclose(sum(differences["shapley_"+k] for k in sites.values()), differences["gain_all"])
        result[name] = intervals(differences)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "choices", "observation", "results"):
        p.add_argument(name, type=Path)
    p.add_argument("--actor", type=Path, help="run missing branches using Sketch")
    p.add_argument("--replay", action="store_true", help="also replay the saved moves through gd (directory or archive)")
    p.add_argument("--limit", type=int)
    p.add_argument("--combine", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    paths = (args.archive, args.choices, args.observation)
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    assert hashes[0] == ARCHIVE
    archive, choices, obs = [json.loads(gzip.decompress(path.read_bytes())) for path in paths]
    assert set(choices) == set(TAGS)
    data = {k: v["choices"] for k, v in choices.items()}
    data["observation"] = obs["choices"]
    todo = tasks(archive, data)
    identity = dict(inputs=hashes, policy=SKETCH, source=SOURCE, engine=ENGINE, seed=SEED, worlds=WORLDS)
    if args.actor or args.replay:
        play(args, todo, identity)
        if args.limit is not None:
            return
    if args.results.is_dir():
        records = [json.loads(gzip.decompress((args.results/f"{row['i']:04d}.json.gz").read_bytes()))
                   for _, row, _ in todo]
    else:
        records = json.loads(gzip.decompress(args.results.read_bytes()))
    result = estimate(todo, data, records, identity)
    if args.combine:
        with args.combine.open("xb") as stream:
            stream.write(gzip.compress(json.dumps(records, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
