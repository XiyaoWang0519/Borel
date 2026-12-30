"""Run the ordinary root search once on the first eligible u16824 self-play position."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch
import zipfile

import gd
import numpy as np
import torch

from eval import search_rollout
from eval.duplicate import deal_set_sha256, generate_deals
from eval.policies import load_policy
from eval.search import SearchConfig, SearchPolicy
from infra.history_artifacts import engine_digest, source_identity
from pairs import identity
from select_endings import ENGINE, SOURCE, N, candidate, engine, seed_for
from worlds import ACTOR, CODE, POLICY, Root, digest, hand_key

FIRST = 20000
STOP = 20017
CFG = SearchConfig(
    unseen_threshold=8,
    time_ms=60000,
    max_actions=0,
    max_worlds=4,
    min_worlds=4,
    max_rollout_steps=0,
    value_margin=0,
    rollout_batch_size=12,
    rollout_kv_cache=True,
    sampler="conditional",
    selection="mean",
    top_actions=3,
)


def pick(ref, d, g):
    state = gd.MatchState()
    ref.set_deal(state, d)
    path = []
    explicit = 0
    while state.phase == gd.Phase.Play:
        legal = ref.legal_actions(state)
        if info := candidate(state, legal):
            return dict(info, i=g["i"], step=len(path), path=path, explicit=explicit)
        if len(legal) == 1 and legal[0].is_pass:
            k = 0
        else:
            k = g["picks"][explicit]
            explicit += 1
        assert 0 <= k < len(legal)
        path.append(k)
        ref.apply(state, legal[k])
    assert len(g["picks"]) == explicit
    end = ref.end_round(state)
    assert list(end.order) == g["order"] and end.seat_return[0] == g["net"]
    return None


def source(path, part):
    name = f"draw/part-{part}.json.gz"
    if path.is_dir():
        raw = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            raw = z.read(name)
    g = json.loads(gzip.decompress(raw))
    assert g["part"] == part and g["seed"] == seed_for(part)
    assert g["source"] == SOURCE and g["engine"] == ENGINE and g["policy"] == POLICY
    assert g["file"] == ACTOR and len(g["rows"]) == N and g["kv_cache"]
    deals = generate_deals(N, g["seed"])
    assert deal_set_sha256(deals) == g["hash"]
    ref = engine()
    tasks = []
    for j, (deal, game) in enumerate(zip(deals, g["rows"], strict=True)):
        assert game["i"] == N * part + j
        if q := pick(ref, deal, game):
            tasks.append((deal, game, q))
    return hashlib.sha256(raw).hexdigest(), tasks


class Trace:
    """Record actual worlds and action indices without modifying choices."""

    def __init__(self, search):
        self.old = search_rollout.apply_and_observe
        self.sampler = search.sample_world
        self.scores = search._root_log_probs
        self.samples = []
        self.paths = {}

    def score(self, ref, state, actions):
        out = self.scores(ref, state, actions)
        assert np.isfinite(out).all()
        self.logp = out.tolist()
        return out

    def sample(self, state, seat, rng):
        w = self.sampler(state, seat, rng)
        self.samples.append(w)
        return w

    def apply(self, ref, state, move, listeners):
        legal = ref.legal_actions(state)
        (k,) = (i for i, a in enumerate(legal) if identity(a) == identity(move))
        self.paths.setdefault(id(state), []).append(k)
        self.old(ref, state, move, listeners)


def player(model, root):
    policy = copy.copy(model)
    policy.start_match()
    policy.stream = copy.deepcopy(root.stream)
    return SearchPolicy(policy, CFG)


def match_result(ref, s, path, seat):
    branch = gd.MatchState.deserialize(s.serialize())
    j = 0
    while branch.phase == gd.Phase.Play:
        legal = ref.legal_actions(branch)
        if len(legal) == 1 and legal[0].is_pass:
            k = 0
        else:
            k = path[j]
            j += 1
        assert 0 <= k < len(legal)
        ref.apply(branch, legal[k])
    assert j == len(path) and branch.phase == gd.Phase.RoundEnd
    r = ref.end_round(branch)
    return int(r.seat_return[seat])


def without_time(record):
    return {k: v for k, v in record.items() if k != "elapsed_ms"}


@torch.no_grad()
def solve(ref, model, deal, game, q, repeat):
    root = Root(ref, deal, q)
    public = root.redrawn
    actions = ref.legal_actions(public)
    seat = q["seat"]
    search = player(model, root)
    seed = 3350000000 + q["i"]
    t = Trace(search)
    with (
        patch.object(search_rollout, "apply_and_observe", t.apply),
        patch.object(search, "sample_world", t.sample),
        patch.object(search, "_root_log_probs", t.score),
    ):
        choice = search.select(ref, public, actions, random.Random(seed))
    (record,) = search.decisions
    assert digest(search.blueprint.stream, ref, public) == root.visible
    assert choice == record["choice"] and record["sampler"] == "conditional"
    baseline = record["baseline"]
    top = [baseline] + sorted(
        [i for i in range(len(actions)) if i != baseline], key=lambda i: -t.logp[i]
    )[:2]
    n = len(top)
    assert record["worlds"] == len(t.samples) == 4 and not record["budget_exhausted"]
    assert len(t.paths) == 4 * n
    paths = list(t.paths.values())
    table = [match_result(ref, t.samples[j // n], p, seat) for j, p in enumerate(paths)]
    assert [p[0] for p in paths] == top * 4
    assert np.array(table).reshape(4, n).mean(0).tolist() == record["means"]
    assert choice == top[np.argmax(record["means"])]
    pool = sorted(c for h in hand_key(public, seat) for c in h)
    weights = np.array(search._world_weights).reshape(3, 54)[:, pool]
    # The live search has already finished. Repeat the first question of each
    # shard on the original deal, without instrumentation, as an invariance check.
    if repeat:
        direct = player(model, root)
        k = direct.select(ref, root.truth, ref.legal_actions(root.truth), random.Random(seed))
        assert k == choice and without_time(direct.decisions[0]) == without_time(record)
        assert search._world_weights == direct._world_weights
    grade = None
    if choice != baseline or baseline != game["picks"][q["explicit"]]:
        u = Trace(search)
        with patch.object(search_rollout, "apply_and_observe", u.apply):
            values = search_rollout.rollout_values(
                search,
                ref,
                [root.truth, root.truth],
                actions,
                [baseline, choice],
                seat,
                float("inf"),
                {},
            )
        moves = list(u.paths.values())
        assert len(moves) == 2 and [p[0] for p in moves] == [baseline, choice]
        assert [match_result(ref, root.truth, p, seat) for p in moves] == values
        grade = dict(paths=moves, net=list(map(int, values)))
    return dict(
        q=q,
        visible=root.visible,
        recheck=repeat,
        choice=choice,
        logp=t.logp,
        weights=weights.tolist(),
        record=record,
        worlds=[hand_key(w, seat) for w in t.samples],
        top=top,
        paths=paths,
        returns=table,
        grade=grade,
        redrawn_different=hand_key(public, seat) != hand_key(root.truth, seat),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--pilot", type=int)
    ap.add_argument("--start", type=int, default=FIRST + 1)
    ap.add_argument("--stop", type=int, default=STOP)
    args = ap.parse_args()
    assert __debug__ and FIRST < args.start < args.stop <= STOP
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == CODE
    assert hashlib.sha256(args.model.read_bytes()).hexdigest() == ACTOR
    model = load_policy(str(args.model))
    assert model.policy_id == POLICY and not model.sample and model.device.type == "cpu"
    meta = dict(
        code=CODE,
        engine=ENGINE,
        policy=POLICY,
        actor=ACTOR,
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        config=asdict(CFG),
    )
    args.dest.mkdir(exist_ok=True, parents=True)
    for part in [FIRST] if args.pilot else range(args.start, args.stop):
        file = args.dest / f"part-{part}.json.gz"
        if file.exists():
            continue
        t = time.monotonic()
        cpu = time.process_time()
        sha, tasks = source(args.games, part)
        ref = engine()
        data = []
        for j, (deal, game, q) in enumerate(tasks[: args.pilot]):
            data.append(solve(ref, model, deal, game, q, j == 0))
            if len(data) % 16 == 0:
                print(
                    "progress", part, len(data), len(tasks), round(time.monotonic() - t, 2), flush=True
                )
        packet = dict(part=part, sha=sha, meta=meta, rows=data)
        with file.open("xb") as f:
            f.write(
                gzip.compress(
                    json.dumps(packet, separators=(",", ":"), allow_nan=False).encode(), mtime=0
                )
            )
        print(
            "done",
            part,
            len(data),
            round(time.process_time() - cpu, 2),
            round(time.monotonic() - t, 2),
            flush=True,
        )
    assert source_identity()["source_sha256"] == CODE


if __name__ == "__main__":
    main()
