"""Sketch public self-play on the Botzone double-resistance subset, with hidden markers erased."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile

import gd
import numpy as np
import torch

from eval.batched import BatchActor, HistoryStreamStore, gather
from eval.duplicate import deal_set_sha256
from eval.policies import load_policy
from infra.history_artifacts import source_identity, engine_digest
from public_marks import HOLD, mask

SOURCE = "3ed61b208ff78255fdbc029358501e0000abd778f44229a1564717d4e1be357a"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"
N, PARTS = 256, 16


def deposit(path: Path, record: dict) -> None:
    data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
    with path.open("xb") as dest:
        dest.write(gzip.compress(data, mtime=0))


def load(path, part, folder):
    name = f"{folder}/part-{part:02}.json.gz"
    if path.is_dir():
        blob = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as src:
            blob = src.read(name)
    return json.loads(gzip.decompress(blob)), hashlib.sha256(blob).hexdigest()


def seed_for(part):
    return 3292800000 + 1000 * part


def deals(part):
    rng = random.Random(seed_for(part))
    result = []
    for _ in range(N):
        first = rng.randrange(4)
        last = (first + rng.choice((1, 3))) % 4
        level = rng.randrange(13)
        order = [first, (first + 2) % 4, (last + 2) % 4, last]
        allowed = [27 * seat + i for seat in order[2:] for i in range(27)]
        positions = set(rng.sample(allowed, 2))
        other = [c for c in range(53) for _ in range(2)]
        rng.shuffle(other)
        cards = [53 if i in positions else other.pop() for i in range(108)]
        assert not other
        d = gd.DealSpec()
        d.hands = [sorted(cards[i : i + 27]) for i in range(0, 108, 27)]
        d.level = level
        d.team_levels = [level, level]
        d.owner, d.prev_order = -1, order
        result.append(d)
    return result


def draw(part, policy, count=N):
    deck = deals(part)[:count]
    seed = seed_for(part)
    env = gd.VecEnv(count, 1, seed, rules=gd.RuleConfig.botzone(), encode=True, log_public_actions=True)
    env.reset(deck)
    streams = HistoryStreamStore(count)
    actor = BatchActor(policy, seed, streams, kv_cache=True)
    rows = [dict(i=part * N + j, picks=[]) for j in range(count)]
    done = np.zeros(count, bool)
    with actor.cache.frozen_weights():
        for _ in range(500):
            batch = env.pending()
            streams.ingest(env.drain_public_actions())
            for r in env.drain_finished_rounds():
                if done[r.env_id]:
                    continue
                assert r.match_id == 0
                rows[r.env_id].update(order=list(r.order), net=r.seat_return[0])
                done[r.env_id] = True
            if done.all():
                break
            slots = np.asarray(batch.env_id)
            live = np.flatnonzero(~done[slots])
            assert np.all(np.asarray(batch.phase)[live] == int(gd.Phase.Play))
            assert np.all(np.asarray(batch.match_id)[live] == 0)
            assert np.all(np.asarray(batch.round_index)[live] == 1)
            choices = np.zeros(len(slots), dtype=np.int32)
            ask = live[np.diff(np.asarray(batch.offsets))[live] > 1]
            if len(ask):
                ids = slots[ask]
                streams.sync(ids, np.asarray(batch.match_id)[ask])
                obs, cand, offsets = gather(
                    np.asarray(batch.obs), np.asarray(batch.cand), np.asarray(batch.offsets), ask
                )
                # No acting policy ever receives the native red-joker locations.
                public = mask(obs)
                assert not public[:, HOLD].any()
                choices[ask] = actor.act_history(
                    ids,
                    np.asarray(batch.seat)[ask],
                    public,
                    cand,
                    offsets,
                    np.asarray(batch.round_index)[ask],
                )
            for i in live:
                rows[slots[i]]["picks"].append(int(choices[i]))
            env.step(choices)
    assert done.all()
    return dict(
        seed=seed,
        part=part,
        deals=count,
        hash=deal_set_sha256(deck),
        rows=rows,
        source=SOURCE,
        engine=ENGINE,
        policy=SKETCH,
        torch=str(torch.__version__),
        numpy=np.__version__,
        batch_size=count,
        cache=True,
        threads=torch.get_num_threads(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_policy(args.policy)
    assert not model.sample and model.policy_id == SKETCH and not model.actor.training
    assert all(x.dtype == torch.float32 and x.device.type == "cpu" for x in model.actor.parameters())
    assert __debug__ and engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    args.folder.mkdir(parents=True, exist_ok=True)
    for part in range(1 if args.smoke else PARTS):
        path = args.folder / f"part-{part:02}.json.gz"
        if path.exists():
            assert not args.smoke
            continue
        t0 = time.monotonic()
        record = draw(part, model, 4 if args.smoke else N)
        deposit(path, record)
        print(
            part,
            record["hash"],
            sum(len(x["picks"]) for x in record["rows"]),
            round(time.monotonic() - t0, 2),
            flush=True,
        )
    assert source_identity()["source_sha256"] == SOURCE


if __name__ == "__main__":
    main()
