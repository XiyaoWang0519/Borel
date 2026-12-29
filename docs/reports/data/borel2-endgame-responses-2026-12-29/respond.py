"""Play only first-move disagreements, with no state or history shared between continuations."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile

import gd
import torch

from check_responses import FILES, POLICIES, REPLIES, join, proposal, raw_file
from eval.history_policy import apply_and_observe, load_history_policy
from infra.history_artifacts import engine_digest, source_identity
from select_endings import N, PARTS, engine, generate_deals, seed_for
from worlds import CODE, Root, hand_key


def models(path):
    result = {}
    for tag, filename in zip(POLICIES, ("u16824", "sketch", "theorem"), strict=True):
        p = path / (filename + ".actor.pt")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == FILES[tag]
        policy = load_history_policy(p)
        assert policy.policy_id == POLICIES[tag] and policy.actor.config.greedy_from_logits
        assert not policy.sample and not policy.actor.training
        assert all(
            v.dtype == torch.float32 and v.device.type == "cpu" for v in policy.actor.parameters()
        )
        policy.start_match()
        result[tag] = policy
    return result


def original(ref, deal, q, game):
    """VecEnv omits forced passes. Locate this decision without guessing which passes were forced."""
    state = gd.MatchState()
    ref.set_deal(state, deal)
    count = 0
    for k in q["path"]:
        legal = ref.legal_actions(state)
        if not (len(legal) == 1 and legal[0].is_pass):
            assert game["picks"][count] == k
            count += 1
        ref.apply(state, legal[k])
    assert state.to_move == q["seat"] and len(ref.legal_actions(state)) == q["legal"]
    return game["picks"][count:]


def play(ref, root, move, mode, stats, players, saved):
    assert (players is None) != (saved is None)
    state = gd.MatchState.deserialize(root.truth.serialize())
    seat = state.to_move
    route = []
    if players is not None:
        # There is one public history for the branch. Only the current seat's
        # observation and its legal options go to a player at each step.
        watcher = copy.copy(players["borel"])
        watcher.stream = copy.deepcopy(root.stream)
        rng = random.Random(0)
    while state.phase == gd.Phase.Play:
        legal = ref.legal_actions(state)
        forced = len(legal) == 1 and legal[0].is_pass
        if forced:
            k = 0
            stats["forced"] += 1
        else:
            if len(route) == 0:
                k = move
            elif len(legal) == 1:
                k = 0
            else:
                tag = (
                    "sketch"
                    if mode == "sketch"
                    else ("theorem" if mode == "mixed" and (seat - state.to_move) % 2 else "borel")
                )
                stats[tag] += 1
                if players is None:
                    k = saved[0][len(route)]
                else:
                    policy = copy.copy(players[tag])
                    policy.stream = watcher.stream
                    k = int(policy.select(ref, state, legal, rng))
            route.append(k)
        assert type(k) is int and 0 <= k < len(legal)
        if players is not None:
            apply_and_observe(ref, state, legal[k], [watcher], forced=forced)
        else:
            ref.apply(state, legal[k])
        stats["steps"] += 1
    assert state.phase == gd.Phase.RoundEnd and route[0] == move
    result = ref.end_round(state)
    pair = [route, list(result.order)]
    if saved is not None:
        assert pair == saved
    stats["lines"] += 1
    return pair


@torch.inference_mode()
def one(games, played, part, players, saved):
    draw, data, source = join(games, played, part)
    assert data["code"] == CODE and data["engine"] == engine_digest()
    ref = engine()
    deals = generate_deals(N, seed_for(part))
    rows = []
    stats = Counter()
    for j, (q, r) in enumerate(zip(data["questions"]["rows"], data["table"], strict=True)):
        # Finish the proposal before opening the original deal.
        moves = proposal(q, r)
        if len(set(moves)) == 1:
            continue
        stats["roots"] += 1
        t = q["i"] % N
        root = Root(ref, deals[t], q)
        assert (
            root.visible == r["visible"]
            and list(map(list, hand_key(root.truth, q["seat"]))) == r["keys"][r["truth"]]
        )
        game = draw["rows"][t]
        path = original(ref, deals[t], q, game)
        old = None if players is not None else saved["rows"][len(rows)]
        block = {}
        for mode in REPLIES:
            block[mode] = [
                play(ref, root, k, mode, stats, players, None if old is None else old["routes"][mode][h])
                for h, k in enumerate(sorted(set(moves)))
            ]
        rows.append(dict(j=j, i=q["i"], choices=moves, remaining=len(path), routes=block))
    out = dict(
        part=part,
        played=source,
        policies=POLICIES,
        files=FILES,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__) if players is not None else saved["torch"],
        precision=torch.get_float32_matmul_precision() if players is not None else saved["precision"],
        source=CODE,
        engine=data["engine"],
        stats=stats,
        rows=rows,
    )
    if saved is not None:
        assert out == saved
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("played", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--models", type=Path, help="Generate new records. Omit to replay saved ones.")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--stop", type=int, default=PARTS)
    a = ap.parse_args()
    assert __debug__ and 0 <= a.start < a.stop <= PARTS and (a.start or a.stop == 1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    f32 = torch.get_float32_matmul_precision()
    assert f32 == "highest"
    players = None
    if a.models:
        assert source_identity()["source_sha256"] == CODE
        players = models(a.models)
        a.output.mkdir(parents=True, exist_ok=True)
    played = a.played if a.played.is_dir() else zipfile.ZipFile(a.played)
    out = a.output if a.output.is_dir() else zipfile.ZipFile(a.output)
    with zipfile.ZipFile(a.games) as games:
        for part in range(a.start, a.stop):
            name = f"response-{part:02}.json.gz"
            if a.models and (out / name).exists():
                continue
            start = time.monotonic()
            saved = None if a.models else json.loads(gzip.decompress(raw_file(out, name)))
            result = one(games, played, part, players, saved)
            if a.models:
                with (out / name).open("xb") as f:
                    f.write(
                        gzip.compress(
                            json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0
                        )
                    )
            print(part, dict(result["stats"]), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
