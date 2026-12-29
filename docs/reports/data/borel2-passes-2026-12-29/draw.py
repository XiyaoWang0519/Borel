"""Play and retain ordered greedy self-play decisions on fresh first rounds."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import time

import gd
import numpy as np
import torch

from eval.batched import BatchActor, HistoryStreamStore
from eval.duplicate import deal_set_sha256, generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity

SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"
SOURCE = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
N = 256
PARTS = 64


def seed_for(part: int) -> int:
    return 3292100000 + 1000 * part


def draw(part: int, policy) -> dict:
    seed = seed_for(part)
    deals = generate_deals(N, seed)
    env = gd.VecEnv(N, 1, seed, encode=True, log_public_actions=True)
    env.reset(deals)
    streams = HistoryStreamStore(N)
    actor = BatchActor(policy, seed, streams, kv_cache=True)
    finished = np.zeros(N, bool)
    rows = [dict(i=part * N + j, picks=[]) for j in range(N)]
    with actor.cache.frozen_weights():
        for _ in range(500):
            batch = env.pending()
            streams.ingest(env.drain_public_actions())
            for r in env.drain_finished_rounds():
                if finished[r.env_id]:
                    continue
                assert r.match_id == 0
                rows[r.env_id].update(order=list(r.order), net=r.seat_return[0])
                finished[r.env_id] = True
            if finished.all():
                break
            choices = np.asarray(batch.greedy_choice).copy()
            slots = np.asarray(batch.env_id)
            live = np.flatnonzero(~finished[slots])
            assert np.all(np.asarray(batch.match_id)[live] == 0)
            assert np.all(np.asarray(batch.round_index)[live] == 0)
            ask = live[np.diff(np.asarray(batch.offsets))[live] > 1]
            if len(ask):
                choices[ask] = actor.act(batch, ask)
            for k in live:
                rows[slots[k]]["picks"].append(int(choices[k]))
            env.step(choices)
    assert finished.all()
    return dict(
        seed=seed,
        part=part,
        deals=N,
        hash=deal_set_sha256(deals),
        rows=rows,
        policy=policy.policy_id,
        source=SOURCE,
        engine=ENGINE,
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        batch_size=N,
        kv_cache=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policy")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy = load_policy(args.policy)
    assert policy.policy_id == SKETCH and not policy.sample and policy.device.type == "cpu"
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    for part in range(PARTS):
        path = args.out / f"part-{part:02}.json.gz"
        if path.exists():
            with gzip.open(path) as src:
                record = json.load(src)
            assert record["policy"] == SKETCH and record["source"] == SOURCE
            assert record["part"] == part and record["seed"] == seed_for(part)
            continue
        t0 = time.monotonic()
        record = draw(part, policy)
        data = gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0)
        with path.open("xb") as dest:
            dest.write(data)
        print(part, record["hash"], round(time.monotonic() - t0, 2), len(data), flush=True)
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE


if __name__ == "__main__":
    main()
