"""Head-to-head duplicate evaluation of one history checkpoint against another.

    python -m eval.lineage_eval --candidate NEW.pt --baseline OLD.pt --deals 2000 \\
        --output out.json [--device mps --batch-size 512 --seed 2026100301]

The internal yardstick of the nightly report (October 3, 2026): the new
endpoint against the lineage's previous endpoint on a reproducible deal set,
both sides greedy, every deal played twice with the teams swapped. The score
is the candidate's net levels per round; identical checkpoints score exactly 0.
One engine plays both sides, so no deal is ever excluded (a round past the
decision bound raises instead). Two runs against the same baseline pair per
deal with ``python -m eval.paired``. Optionally add ``--match-pairs N`` to
measure full-match wins over N seeds, swapping teams once per seed.
Batched VecEnv backend (eval/batched.py); the external yardstick stays DanLM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.batched import EvalConfig, play_duplicate_batch, play_match_slots_batch
from eval.duplicate import (deal_set_sha256, generate_deals, play_duplicate, summarize_duplicates,
                            summarize_match_pairs)
from eval.inputs import EvaluationFile
from eval.policies import checkpoint_path_from_spec, load_policy
from infra.history_artifacts import engine_digest, source_identity


def evaluate(candidate_path: str | Path, baseline_path: str | Path, deals: int, seed: int,
             device: str = "cpu", batch_size: int = 512, *, match_pairs: int = 0,
             borel3_depth: int | None = None) -> dict:
    if match_pairs < 0:
        raise ValueError("match_pairs must be nonnegative")
    candidate_file = EvaluationFile(checkpoint_path_from_spec(str(candidate_path)))
    baseline_file = EvaluationFile(checkpoint_path_from_spec(str(baseline_path)))
    deal_specs = generate_deals(deals, seed)
    if borel3_depth is not None:
        from eval.borel3 import Borel3Policy
        from infra.model_identity import model_digest
        from train.borel3.ppo import load_actor

        if match_pairs:
            raise ValueError("Borel 3 lineage evaluation supports duplicate rounds only")

        def fixed_depth(path):
            actor = load_actor(path, device)
            policy = Borel3Policy(actor, borel3_depth)
            policy.policy_id = f"{model_digest(actor.state_dict())}:depth={borel3_depth}"
            return policy

        candidate, baseline = fixed_depth(candidate_path), fixed_depth(baseline_path)
        scores = [play_duplicate(d, candidate, baseline, seed + i) for i, d in enumerate(deal_specs)]
        backend = dict(backend="borel3_scalar", depth=borel3_depth, kv_cache=True)
    else:
        candidate = load_policy(str(candidate_path), device)
        baseline = load_policy(str(baseline_path), device)
        for name, policy in (("candidate", candidate), ("baseline", baseline)):
            if getattr(policy, "stage", None) != "history_ppo":
                raise ValueError(f"{name} must be a history_ppo checkpoint")
            if policy.sample:
                raise ValueError(f"{name} must play greedily in lineage_eval")
        config = EvalConfig(batch_size=batch_size, kv_cache=True)
        scores = play_duplicate_batch(deal_specs, (candidate, candidate),
                                      (baseline, baseline), seed, config)
        backend = dict(backend="batched", batch_size=batch_size, kv_cache=True)
    summary = summarize_duplicates(scores, seed, 2000)
    extra = {}
    if match_pairs:
        slots = [(seed + i, team) for i in range(match_pairs) for team in (0, 1)]
        played = play_match_slots_batch(candidate, baseline, slots, config=config)
        extra["full_matches"] = summarize_match_pairs(zip(played[::2], played[1::2], strict=True), seed)
    return dict(candidate=str(candidate_path),
                candidate_sha256=candidate_file.digest(), candidate_policy_id=candidate.policy_id,
                baseline=str(baseline_path),
                baseline_sha256=baseline_file.digest(), baseline_policy_id=baseline.policy_id,
                engine_digest=engine_digest(),
                deals=deals, seed=seed, deal_set_sha256=deal_set_sha256(deal_specs),
                excluded_deals=0, duplicates=summary,
                mean_net_levels_per_round=summary["mean_net_levels_per_round"],
                bootstrap_95_ci=summary["bootstrap_95_ci"],
                evaluator=dict(**backend, device=device, torch_threads=torch.get_num_threads(),
                               source_sha256=source_identity()["source_sha256"]),
                claim="development yardstick against the previous lineage endpoint", **extra)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=2000)
    parser.add_argument("--match-pairs", type=int, default=0,
                        help="also play two full matches per seed, swapping teams")
    parser.add_argument("--seed", type=int, default=2026100301)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--borel3-depth", type=int, choices=(1, 2, 4))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    report = evaluate(args.candidate, args.baseline, args.deals, args.seed, args.device,
                      args.batch_size, match_pairs=args.match_pairs, borel3_depth=args.borel3_depth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    ci = report["bootstrap_95_ci"]
    print(f"{args.candidate} vs {args.baseline}: {report['mean_net_levels_per_round']:+.3f} "
          f"[{ci[0]:+.3f}, {ci[1]:+.3f}] over {args.deals} deals")
    if args.match_pairs:
        full = report["full_matches"]
        print(f"Match win rate {full['win_rate']:.2%} over {args.match_pairs} seed pairs, "
              f"95% interval {full['bootstrap_95_ci']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
