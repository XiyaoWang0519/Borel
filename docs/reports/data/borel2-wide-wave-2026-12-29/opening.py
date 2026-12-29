"""Measure memory in a fresh process. No rollout, training, or other players."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import resource
import time

import gd
import numpy as np
import torch

from eval.batched import BatchActor, HistoryStreamStore
from eval.duplicate import generate_deals, deal_set_sha256
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert __debug__
    policy = load_policy(str(args.weights))
    assert policy.device.type == "cpu" and not policy.sample and not policy.actor.training
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in policy.actor.parameters())
    assert policy.policy_id == "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"
    n = args.size
    deals = generate_deals(n, args.seed)
    streams = HistoryStreamStore(n)
    env = gd.VecEnv(n, 1, args.seed, encode=True, log_public_actions=True)
    env.reset(deals)
    batch = env.pending()
    streams.ingest(env.drain_public_actions())
    sizes = np.diff(np.asarray(batch.offsets))
    assert len(sizes) == n and (sizes > 1).all()
    index = np.arange(n)
    assert np.array_equal(np.asarray(batch.env_id), index)
    start = dict(
        seed=args.seed,
        n=n,
        deal_hash=deal_set_sha256(deals),
        engine=engine_digest(),
        source=source_identity()["source_sha256"],
        policy=policy.policy_id,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cache=not args.no_cache,
        widths=sizes.tolist(),
    )
    print(n, int(sizes.max()), int(sizes.sum()), flush=True)
    actor = BatchActor(policy, args.seed, streams, kv_cache=not args.no_cache)
    clock = time.monotonic()
    cpu = time.process_time()
    with actor.cache.frozen_weights() if actor.cache else nullcontext():
        picks = actor.act(batch, index)
    result = dict(
        **start,
        seconds=time.process_time() - cpu,
        wall=time.monotonic() - clock,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        picks=picks.tolist(),
        fingerprint=hashlib.sha256(picks.astype("<i8").tobytes()).hexdigest(),
    )
    assert (picks >= 0).all() and (picks < sizes).all()
    print(result["peak_kib"], result["seconds"], result["wall"], result["fingerprint"], flush=True)
    with args.destination.open("x") as out:
        json.dump(result, out, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
