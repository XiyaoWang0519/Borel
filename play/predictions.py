"""Read the live actor's diagnostic heads using its own observation and public history."""
from functools import lru_cache
import json
import math
from pathlib import Path

import gd
import numpy as np
import torch

from train.common.segments import segment_log_softmax
from train.history_response import PLAY_ACTION_TYPES


@lru_cache(maxsize=1)
def win_calibration():
    path = Path(__file__).with_name("ttigd_win_calibration.json")
    return json.loads(path.read_text()) if path.is_file() else {}


def complete_hidden_hands(hands):
    """Closest integer deal to the seat expectations, preserving both margins."""
    left = [h["cards_left"] for h in hands]
    faces = sorted({face for h in hands for face in h["expected"]})
    # Track the first two seat totals. The third is fixed by the number
    # of copies allocated so far. Each face has at most six allocations.
    costs = np.full((left[0]+1, left[1]+1), np.inf)
    costs[0, 0] = 0
    steps = []
    for face in faces:
        expected = np.array([h["expected"].get(face, 0.) for h in hands])
        copies = round(expected.sum())
        allocations = [(a,b,copies-a-b) for a in range(copies+1)
                       for b in range(copies-a+1)]
        best = np.full_like(costs, np.inf)
        choice = np.zeros(costs.shape, dtype=np.uint8)
        for j, (a,b,c) in enumerate(allocations):
            if a > left[0] or b > left[1] or c > left[2]:
                continue
            target = best[a:, b:]
            scores = costs[:target.shape[0], :target.shape[1]] + np.square(expected-(a,b,c)).sum()
            improved = scores < target
            target[improved] = scores[improved]
            choice[a:, b:][improved] = j
        costs = best
        steps.append((face, allocations, choice))
    a,b = left[:2]
    if not np.isfinite(costs[a,b]):
        raise ValueError("Unseen cards do not fit public hand sizes")
    result = [[], [], []]
    for face, allocations, choice in reversed(steps):
        take = allocations[choice[a,b]]
        for cards, count in zip(result, take):
            cards.extend([face]*count)
        a -= take[0]
        b -= take[1]
    if list(map(len, result)) != left:
        raise ValueError("Unseen inventory disagrees with public hand sizes")
    return result


def projected_hands(logits: np.ndarray, obs: np.ndarray) -> list[dict]:
    """Only the acting seat's observation supplies constraints on the three hands."""
    counts = obs[gd.OBS_UNSEEN:gd.OBS_UNSEEN+108].reshape(2, 54).sum(0)
    left = obs[gd.OBS_CARDS_LEFT:gd.OBS_CARDS_LEFT+84].reshape(3, 28).argmax(1)
    known = obs[gd.OBS_KNOWN_HOLDINGS:gd.OBS_KNOWN_HOLDINGS+162].reshape(3, 54).T.astype(int)
    # With no exchanges, a known red joker came from anti-tribute. If only
    # one other holder remains, every unseen red joker must be there.
    if known[53].sum() == 1 and not obs[gd.OBS_TRIBUTE:gd.OBS_TRIBUTE+248].any():
        known[53] *= int(counts[53])
    return hidden_card_estimates(logits, counts, left, known)


def hidden_card_estimates(logits, counts, left, known=None):
    """Reserve publicly known copies before fitting and rounding the remaining hands."""
    if known is not None:
        counts = counts - known.sum(1)
        left = left - known.sum(0)
        if (counts < 0).any() or (left < 0).any():
            raise ValueError("Known holdings exceed the unseen inventory")
    active = left > 0
    unseen = counts > 0
    expected = np.zeros((54, 3))
    if active.any() and unseen.any():
        scores = logits[np.ix_(unseen, active)].astype(float)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True)).clip(min=1e-12)
        copies = counts[unseen, None]
        for _ in range(128):
            weights *= copies / weights.sum(axis=1, keepdims=True)
            totals = weights.sum(axis=0)
            if np.max(np.abs(totals - left[active])) < 1e-5:
                break
            weights *= left[active] / totals
        expected[np.ix_(unseen, active)] = weights
    hands = [{"cards_left": int(number),
             "expected": {gd.card_str(i): float(values[i]) for i in np.flatnonzero(values)}}
            for number, values in zip(left, expected.T)]
    for seat, (hand, cards) in enumerate(zip(hands, complete_hidden_hands(hands))):
        if known is not None:
            for face in np.flatnonzero(known[:, seat]):
                copies = int(known[face, seat])
                card = gd.card_str(int(face))
                cards.extend([card] * copies)
                hand["cards_left"] += copies
                hand["expected"][card] = hand["expected"].get(card, 0.) + copies
        hand["projected_cards"] = cards
    return hands


@torch.inference_mode()
def decision_predictions(policy, inputs, chosen: int, first_finisher: int):
    actor = policy.actor
    heads = actor.aux_head_names
    rank_out = actor.rank_out()
    feature = actor.decision_states(None, inputs, rank_out=rank_out)
    selected = torch.tensor([chosen], device=feature.device)
    lead = []
    mode = actor.config.response_mode
    logits, response = actor.candidate_outputs(
        feature, inputs.cand, inputs.offsets, obs=inputs.obs, rows=inputs.rows,
        predict=mode != "none", response_rows=selected if mode == "auxiliary" else None,
        lead_rows=selected if "lead" in heads else None, lead_out=lead,
        rank_tokens=actor.rank_tokens(rank_out))
    logp = segment_log_softmax(logits, inputs.rows, inputs.decisions)
    info = {}
    if "outcome" in heads:
        value = actor.outcome_value(feature).item()
        info["expected_levels"] = value
        mapping = win_calibration()
        if first_finisher >= 0:
            info["win_source"] = "first_finisher"
            info["win_probability"] = float(first_finisher % 2 == 0)
        elif mapping and getattr(policy, "checkpoint_id", None) == mapping["checkpoint_id"]:
            info["win_source"] = "selfplay_calibration"
            info["win_probability"] = 1 / (1 + math.exp(-mapping["intercept"] - mapping["slope"] * value))
    if lead:
        info["next_trick"] = lead[0][0].softmax(-1).tolist()  # self, next, partner, previous, end
    if response is not None:
        probs = response[0 if mode == "auxiliary" else chosen].softmax(-1)
        info["first_opponent"] = dict(no_event=probs[0].item(),
                                      next=probs[1:1+PLAY_ACTION_TYPES].tolist(),
                                      previous=probs[1+PLAY_ACTION_TYPES:].tolist())
    if "belief" in heads:
        info["hidden_cards"] = projected_hands(actor.belief_logits(feature)[0].cpu().numpy(),
                                               inputs.obs[0].cpu().numpy())
    return logp, info
