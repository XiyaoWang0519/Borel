"""Given the public past, score actual plays independently under each possible own hand."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import time
import zipfile

import gd
import numpy as np
import torch

from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from pairs import identity
from select_endings import ENGINE, N, PARTS, SKETCH, engine, generate_deals, seed_for, support
from train.history_events import apply_and_observe
from train.public_history import PublicStream
from worlds import POLICY, ACTOR, CODE

FILES = {
    "sketch": (SKETCH, "789419b6b6eacc10aae1282e32dbe6a54ef872c3f262897a0e50b6376c7d8d84"),
    "u16824": (POLICY, ACTOR),
}


class Listener:
    def __init__(self):
        self.stream = PublicStream(0)

    def observe(self, event):
        self.stream.append(event)


def decode(ref, deal, row):
    """The archive uses local move indices. Return only the moves and focal hand."""
    s = gd.MatchState()
    ref.set_deal(s, deal)
    public = []
    for pick in row["path"]:
        legal = ref.legal_actions(s)
        assert 0 <= pick < len(legal) and s.phase == gd.Phase.Play
        m = legal[pick]
        public.append((s.to_move, m))
        ref.apply(s, m)
    assert s.to_move == row["seat"] and s.level == row["level"] and s.round_index == 0
    return tuple(s.hand(s.to_move)), public


@dataclass
class View:
    stream: PublicStream
    seat: int
    obs: np.ndarray
    candidates: np.ndarray
    chosen: int
    dest: list


def hypothetical(ref, own, public, seat, level):
    # No hidden assignment, original candidate lists or future outcomes here.
    played = [[] for _ in range(4)]
    last = {}
    for t, (s, move) in enumerate(public):
        played[s].extend(move.cards)
        last[s, move.is_pass] = t
    left = [27 - len(p) for p in played]
    assert left[seat] == len(own)
    active = sorted(t for (s, _), t in last.items() if s != seat and left[s] > 0)
    pool = Counter({i: 2 for i in range(54)})
    pool.subtract(own)
    for cards in played:
        pool.subtract(cards)
    assert min(pool.values()) >= 0
    sizes = [left[(seat + 1 + j) % 4] for j in range(3)]
    keys = sorted(support(sorted(pool.elements()), sizes))
    record = {}
    for t in active:
        s, m = public[t]
        relatives = (s - seat) % 4 - 1
        hands = sorted({k[relatives] for k in keys})
        record[t] = [relatives, bool(m.is_pass), {h: None for h in hands}]
    cache = {}
    previous = None
    # Generate the same observation from scratch in every compatible world.
    for world, k in enumerate(keys):
        initial = gd.DealSpec()
        initial.leader = public[0][0]
        initial.level = level
        initial.team_levels = [level, level]
        initial.owner = -1
        hands = [own, *k]
        initial.hands = [sorted(played[s] + list(hands[(s - seat) % 4])) for s in range(4)]
        assert all(len(h) == 27 for h in initial.hands)
        state = gd.MatchState()
        ref.set_deal(state, initial)
        listener = Listener()
        top = None
        for t, (s, m) in enumerate(public):
            assert state.phase == gd.Phase.Play and state.to_move == s
            if state.top_is_open:
                top = None
            assert gd.is_legal(state.hand(s), level, top, m)
            if t in record:
                rel, passed, lookup = record[t]
                assert passed == m.is_pass and hands[rel + 1] == k[rel]
                legal = ref.legal_actions(state)
                (j,) = [i for i, a in enumerate(legal) if identity(a) == identity(m)]
                obs = np.asarray(state.observation(s), dtype=np.float32)
                cand = np.stack([ref.encode_action(a, state, s) for a in legal])
                key = (t, k[rel])
                if key in cache:
                    old = cache[key]
                    assert old.chosen == j and old.seat == s
                    assert np.array_equal(obs, old.obs) and np.array_equal(cand, old.candidates)
                else:
                    if not world:
                        stream = PublicStream(0)
                        stream.extend_tokens(*listener.stream.arrays())
                    else:
                        stream = next(v.stream for (event, _), v in cache.items() if event == t)
                    assert stream.prefix == t
                    saved = [len(legal), j]
                    lookup[k[rel]] = saved
                    cache[key] = View(stream, s, obs, cand, j, saved)
            if not m.is_pass:
                top = m.as_tuple()
            if world == 0:
                apply_and_observe(ref, state, m, [listener])
            else:
                ref.apply(state, m)
        assert state.phase == gd.Phase.Play and state.to_move == seat
        assert all(sorted(state.hand(s)) == sorted(hands[(s - seat) % 4]) for s in range(4))
        ending = np.asarray(state.observation(seat))
        if previous is None:
            previous = ending
        else:
            assert np.array_equal(ending, previous)
    # All hand alternatives for one query are consecutive.
    visible = hashlib.sha256()
    views = []
    evidence = []
    for t, (rel, passed, lookup) in record.items():
        choices = []
        for hand, dest in lookup.items():
            v = cache[t, hand]
            for x in (*v.stream.arrays(), v.obs, v.candidates):
                visible.update(x.tobytes())
            assert dest is v.dest
            choices.append(dest)
            views.append(v)
        evidence.append([t, rel, passed, choices])
    return [len(keys), visible.hexdigest(), evidence], views


def concrete(policy, views):
    streams = list(dict.fromkeys(v.stream for v in views))
    lookup = {s: j for j, s in enumerate(streams)}
    off = np.cumsum([0] + [len(v.candidates) for v in views])
    x = policy.batch_inputs(
        streams,
        np.array([lookup[v.stream] for v in views]),
        np.array([v.seat for v in views]),
        np.stack([v.obs for v in views]),
        np.concatenate([v.candidates for v in views]),
        off,
        round_index=np.zeros(len(views), dtype=int),
    )
    logits, _ = policy.actor.score_candidates(x)
    assert torch.isfinite(logits).all()
    result = []
    for a, b, v in zip(off[:-1], off[1:], views, strict=True):
        z = logits[a:b].double()
        result.append(
            [int(z.argmax()), float(z.log_softmax(0)[v.chosen]), float(-z.topk(2).values.diff()[0])]
        )
    return result


@torch.inference_mode()
def predict(policy, views):
    counts = Counter()
    err = 0.0
    work = []
    for v in views:
        if len(v.candidates) > 1:
            work.append(v)
        else:
            v.dest.extend([0, 0.0, None])
            counts["forced"] += 1
    for i in range(0, len(work), 48):
        group = work[i : i + 48]
        values = concrete(policy, group)
        counts["batches"] += 1
        for j, (data, view) in enumerate(zip(values, group, strict=True)):
            counts["questions"] += 1
            if j == 0 or data[2] < 0.001:
                (single,) = concrete(policy, [view])
                counts["checks"] += 1
                counts["changed"] += int(data[0] != single[0])
                counts["close"] += int(data[2] < 0.001)
                err = max(err, abs(data[1] - single[1]))
                data = single
            view.dest.extend(data)
    return dict(counts, logp_error=err)


def build(part, raw):
    packet = json.loads(gzip.decompress(raw))
    assert packet["part"] == part
    ref = engine()
    deals = generate_deals(N, seed_for(part))
    records = []
    all_views = []
    for row in packet["rows"]:
        assert row["i"] // N == part
        own, public = decode(ref, deals[row["i"] % N], row)
        draft, views = hypothetical(ref, own, public, row["seat"], row["level"])
        assert draft[0] == row["worlds"] and not set(v.seat for v in views) & {row["seat"]}
        records.append([row["i"], *draft])
        all_views.extend(views)
    return records, all_views


def clean(records):
    return [
        [i, n, d, [[t, s, passed, [v[:2] for v in values]] for t, s, passed, values in events]]
        for i, n, d, events in records
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("questions", type=Path, help="roots directory or complete played.zip")
    p.add_argument("out", type=Path, help="scores directory or recorded scores.zip")
    p.add_argument("--sketch", type=Path)
    p.add_argument("--borel", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--stop", type=int, default=PARTS)
    args = p.parse_args()
    assert __debug__ and engine_digest() == ENGINE and 0 <= args.start < args.stop <= PARTS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policies = {}
    if not args.replay:
        assert source_identity()["source_sha256"] == CODE
        for name, file in (("sketch", args.sketch), ("u16824", args.borel)):
            with file.open("rb") as src:
                checksum = hashlib.file_digest(src, "sha256").hexdigest()
            policy = load_policy(str(file))
            assert not policy.sample and policy.device.type == "cpu"
            assert (policy.policy_id, checksum) == FILES[name]
            policies[name] = policy
        args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.stop):
        stamp = time.monotonic()
        name = f"past-{i:02}.json.gz"
        if args.questions.is_dir():
            raw = (args.questions / f"roots-{i:02}.json.gz").read_bytes()
        else:
            with zipfile.ZipFile(args.questions) as z:
                q = json.loads(gzip.decompress(z.read(f"played-{i:02}.json.gz")))["questions"]
            raw = gzip.compress(json.dumps(q, separators=(",", ":")).encode(), mtime=0)
        packet = json.loads(gzip.decompress(raw))
        digest = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        file = args.out / name
        if not args.replay and file.exists():
            continue
        records, views = build(i, raw)
        gen = round(time.monotonic() - stamp, 2)
        if args.replay:
            if args.out.is_dir():
                content = file.read_bytes()
            else:
                with zipfile.ZipFile(args.out) as z:
                    content = z.read(name)
            before = json.loads(gzip.decompress(content))
            assert before["questions"] == digest and clean(before["records"]) == records
            print(i, len(records), len(views), gen, flush=True)
        else:
            checks = {k: predict(policy, views) for k, policy in policies.items()}
            result = dict(
                code=CODE,
                engine=ENGINE,
                files=FILES,
                threads=torch.get_num_threads(),
                part=i,
                torch=str(torch.__version__),
                numpy=np.__version__,
                questions=digest,
                checks=checks,
                records=records,
            )
            raw = gzip.compress(
                json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0
            )
            with file.open("xb") as f:
                f.write(raw)
            print(
                i, len(records), len(views), gen, round(time.monotonic() - stamp, 2), checks, flush=True
            )


if __name__ == "__main__":
    main()
