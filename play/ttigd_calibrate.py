"""Map one checkpoint's outcome score to team win frequency in independent self-play deals."""
import argparse
import csv
import json
from pathlib import Path

import gd
import numpy as np
import torch

from eval.duplicate import generate_deals
from eval.history_policy import apply_and_observe, load_history_policy
from play.server import PlayServer


@torch.inference_mode()
def play_deal(policy, engine, deal, observer):
    state = gd.MatchState()
    engine.set_deal(state, deal)
    policy.start_match()
    scores = []
    while True:
        seat = state.to_move
        options = engine.legal_actions(state)
        inputs = policy.decision_inputs(engine, state, options)
        rank_out = policy.actor.rank_out()
        feature = policy.actor.decision_states(None, inputs, rank_out=rank_out)
        if seat == observer:
            scores.append(policy.actor.outcome_value(feature).item())
        logits = policy.actor.candidate_logits(feature, inputs.cand, inputs.offsets,
                                              rows=inputs.rows, obs=inputs.obs,
                                              rank_tokens=policy.actor.rank_tokens(rank_out))
        action = options[logits.argmax().item()]
        event = apply_and_observe(engine, state, action, [policy])
        if event is not None and event.cards_left == 0:   # None: a held exchange choice
            return scores, int(seat % 2 == observer % 2)


def calibrate(args):
    torch.set_num_threads(1)
    policy = load_history_policy(args.checkpoint)
    engine = PlayServer.new_engine()
    splits = []
    with args.raw.open("x") as raw:
        writer = csv.writer(raw)
        writer.writerow(["split", "deal", "decision", "outcome_score", "won"])
        for split, count in enumerate((args.fit, args.holdout)):
            samples = []
            for i, deal in enumerate(generate_deals(count, args.seed + split)):
                scores, won = play_deal(policy, engine, deal, i % 4)
                for j, score in enumerate(scores):
                    writer.writerow([split, i, j, score, won])
                    samples.append((score, won, 1 / len(scores)))
            splits.append(np.asarray(samples).T)
    # Logistic calibration, with equal total weight per deal in each split.
    scores, won, weights = splits[0]
    x = np.column_stack([np.ones_like(scores), scores])
    beta = np.zeros(2)
    for _ in range(30):
        prob = 1 / (1 + np.exp(-x @ beta))
        curvature = x.T @ ((weights * prob * (1 - prob))[:, None] * x)
        step = np.linalg.solve(curvature, x.T @ (weights * (won - prob)))
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    scores, won, weights = splits[1]
    prob = 1 / (1 + np.exp(-(beta[0] + beta[1] * scores)))
    result = dict(checkpoint_id=policy.checkpoint_id, fit_deals=args.fit,
                  holdout_deals=args.holdout, fit_seed=args.seed, holdout_seed=args.seed+1,
                  intercept=beta[0], slope=beta[1],
                  holdout_brier=float(np.average((prob - won)**2, weights=weights)),
                  holdout_decisions=len(scores))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fit", type=int, default=384)
    parser.add_argument("--holdout", type=int, default=192)
    parser.add_argument("--seed", type=int, default=18476001)
    calibrate(parser.parse_args())
