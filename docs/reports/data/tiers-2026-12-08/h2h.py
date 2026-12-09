"""Head to head between two history checkpoints on the standard deal set.

    PYTHONPATH=python:oracle:. python .work/h2h-tiers-2026-12-08/h2h.py \
        --a A.pt --b B.pt --deals 4000 --output out.json.gz [--device mps]

Same deals as the DanLM yardstick (eval.danlm.arena.generate_deals, seed
2026111001, tribute fraction 0.5), so about half the deals open with a
tribute; both sides use the engine's fixed tribute rule. Each deal is played
twice with the teams swapped, both sides greedy, one engine as referee. The
score is A's net levels per round; a checkpoint against itself scores 0.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from eval.batched import EvalConfig, play_duplicate_batch
from eval.danlm.arena import generate_deals, has_tribute
from eval.duplicate import bootstrap_interval, deal_set_sha256
from eval.policies import load_policy
from infra.history_artifacts import sha256, source_identity


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deals", type=int, default=4000)
    p.add_argument("--deal-offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026111001)
    p.add_argument("--tribute-fraction", type=float, default=0.5)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to replace {args.output}")
    torch.set_num_threads(args.threads)
    a = load_policy(args.a, args.device)
    b = load_policy(args.b, args.device)
    deals = generate_deals(args.deal_offset + args.deals, args.seed,
                           args.tribute_fraction)[args.deal_offset:]
    config = EvalConfig(batch_size=args.batch_size, kv_cache=True)
    start = time.time()
    scores = play_duplicate_batch(deals, (a, a), (b, b), args.seed, config)
    elapsed = time.time() - start
    per_deal = np.array([s.levels_per_round for s in scores])
    legs = [(s.first, 0) for s in scores] + [(s.swapped, 1) for s in scores]
    tribute = np.array([has_tribute(d) for d in deals])
    out = {
        "a": args.a, "a_sha256": sha256(Path(args.a)), "b": args.b, "b_sha256": sha256(Path(args.b)),
        "deals": args.deals, "deal_offset": args.deal_offset, "seed": args.seed,
        "tribute_fraction": args.tribute_fraction, "deal_set_sha256": deal_set_sha256(deals),
        "a_levels_per_round": float(per_deal.mean()),
        "ci95": list(bootstrap_interval(per_deal.tolist(), args.seed, 5000)),
        "a_first_out_rate": sum(r.winning_team == t for r, t in legs) / len(legs),
        "a_double_rate": sum(r.double_win(t) for r, t in legs) / len(legs),
        "b_double_rate": sum(r.double_win(1 - t) for r, t in legs) / len(legs),
        "with_tribute": {"deals": int(tribute.sum()),
                         "a_levels_per_round": float(per_deal[tribute].mean()) if tribute.any() else None},
        "without_tribute": {"deals": int((~tribute).sum()),
                            "a_levels_per_round": float(per_deal[~tribute].mean()) if (~tribute).any() else None},
        "elapsed_seconds": elapsed, "device": args.device, "batch_size": args.batch_size,
        "source_sha256": source_identity()["source_sha256"],
        "per_deal": per_deal.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if k != "per_deal"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
