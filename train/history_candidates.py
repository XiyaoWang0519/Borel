"""Extra inputs of the candidate scorer and of the critic (all opt-in).

Three independent switches of ``HistoryPolicyConfig``. With all of them off
the player is the earlier one bit for bit. Each adds parameters, so a run can
use them only from random initialization.

``candidate_afterstate``: every candidate is scored together with the hand
it would leave behind. The scorer otherwise receives the decision state and
the candidate's own cards and has to work out the remaining hand by itself
(``docs/reports/from-scratch-run-2026-11-27.md``). The features use only the
acting seat's own hand (``obs[:, :108]``) and the candidate (``cand``), both
already actor inputs, so no opponent-private information is added.

``candidate_context``: every candidate also receives the element-wise maximum
of its decision's candidate features, so a candidate is scored knowing what
the alternatives look like instead of in isolation.

``critic_seat_identity``: the critic is told, for the three other seats,
whether a frozen snapshot plays there and how many updates old it is. Half of
the non-learner seats are snapshots (``HistoryPopulation.assignment``); without
this the critic cannot tell an old partner's mistakes from the learner's.
Training-time information of the critic only; the actor never sees it.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

NUM_CARD_IDS = 54            # gd::kNumCardIds: 13 ranks x 4 suits, then the two jokers
HAND_DIM = 2 * NUM_CARD_IDS  # "held at least once" then "held twice"
RANKS = 13
MAX_RANK_COPIES = 8
MAX_HAND = 27
# gd/encoder.h offsets of the two one-hot wild-card counts the features read.
OBS_WILD_HELD = 787          # kObsWildHeld, 3: wild cards in the acting seat's hand
ACT_WILDS = 143              # kActWilds, 3: wild cards the candidate plays
WILD_STATES = 3

# remaining cards (108) + copies left of every rank, thermometer (13 x 8)
# + cards left, one-hot 0..27 (28) + wild cards left, one-hot 0..2 (3)
AFTERSTATE_DIM = HAND_DIM + RANKS * MAX_RANK_COPIES + (MAX_HAND + 1) + WILD_STATES

SEAT_FEATURES = 6            # per other seat (next, partner, previous): is snapshot, age
SEAT_AGE_SCALE = 16.0        # log2(1 + age in updates) / 16: 65,535 updates old is 1.0


def afterstate_features(obs: Tensor, cand: Tensor, rows: Tensor, *,
                        include_action: bool = False) -> Tensor:
    """FP32 features of the hand each candidate leaves (``AFTERSTATE_DIM`` columns).

    With ``include_action``, prepend the action in the same concatenation so
    the scorer never materializes a separate matrix of afterstates.

    ``obs`` holds one row per decision, ``cand`` one row per candidate and
    ``rows[c]`` is the decision of candidate ``c``. Both use the engine's card
    layout (present once, present twice). Counts are small exact integers, so
    the result is the same on every device.
    """
    if obs.shape[-1] < OBS_WILD_HELD + WILD_STATES or cand.shape[-1] < ACT_WILDS + WILD_STATES:
        raise ValueError("afterstate features need the engine's observation and action layouts")
    hand = obs[:, :HAND_DIM].float()
    if include_action:
        cand = cand.float()
    played = cand[:, :HAND_DIM].float()
    # Only the gathered counts are scratch. Neither scorer input is modified.
    left = (hand[:, :NUM_CARD_IDS] + hand[:, NUM_CARD_IDS:])[rows]
    left.sub_(played[:, :NUM_CARD_IDS]).sub_(played[:, NUM_CARD_IDS:]).clamp_min_(0.0)
    per_rank = left[:, :RANKS * 4].reshape(len(left), RANKS, 4).sum(-1)
    steps = torch.arange(1, MAX_RANK_COPIES + 1, device=left.device, dtype=left.dtype)
    copies = (per_rank[:, :, None] >= steps).reshape(len(left), RANKS * MAX_RANK_COPIES)
    total = left.sum(-1).long().clamp_(0, MAX_HAND)
    size = torch.zeros((len(left), MAX_HAND + 1), device=left.device, dtype=left.dtype)
    size.scatter_(1, total[:, None], 1.0)
    wild_values = torch.arange(WILD_STATES, device=left.device, dtype=left.dtype)
    wild_held = (obs[:, OBS_WILD_HELD:OBS_WILD_HELD + WILD_STATES].float() * wild_values).sum(-1)
    wild_used = (cand[:, ACT_WILDS:ACT_WILDS + WILD_STATES].float() * wild_values).sum(-1)
    wild_left = (wild_held[rows] - wild_used).clamp_(0, WILD_STATES - 1).long()
    wilds = torch.zeros((len(left), WILD_STATES), device=left.device, dtype=left.dtype)
    wilds.scatter_(1, wild_left[:, None], 1.0)
    # The FP32 one-hot fields promote the Boolean planes during the copy.
    parts = (left >= 1.0, left >= 2.0, copies, size, wilds)
    return torch.cat((cand, *parts) if include_action else parts, dim=-1)


def candidate_context(features: Tensor, rows: Tensor, decisions: int) -> Tensor:
    """``[decisions, width]``: the element-wise maximum of each decision's candidate
    features. A decision without candidates (never produced by the engine) reads zeros."""
    index = rows[:, None].expand(-1, features.shape[-1])
    return features.new_zeros((decisions, features.shape[-1])).scatter_reduce(
        0, index, features, reduce="amax", include_self=False)


def seat_features(seat: np.ndarray, version: np.ndarray, seat_updates: np.ndarray) -> np.ndarray:
    """``[rows, SEAT_FEATURES]`` float32 critic input.

    ``seat_updates[i]`` holds, for the four absolute seats of row ``i``'s match,
    the update at which the frozen snapshot playing there was taken, or -1 for
    the learner's current weights. ``version[i]`` is the update the row was
    collected at. For the next seat, the partner and the previous seat in that
    order: 1.0 if a snapshot plays there, then ``log2(1 + age) / 16``.
    """
    seat = np.asarray(seat, np.int64)
    version = np.asarray(version, np.int64)
    updates = np.asarray(seat_updates, np.int64).reshape(len(seat), 4)
    out = np.zeros((len(seat), SEAT_FEATURES), np.float32)
    for rel in (1, 2, 3):
        taken = updates[np.arange(len(seat)), (seat + rel) % 4]
        frozen = taken >= 0
        age = np.maximum(version - taken, 0)
        out[:, 2 * (rel - 1)] = frozen
        out[:, 2 * (rel - 1) + 1] = np.where(frozen, np.log2(1.0 + age) / SEAT_AGE_SCALE, 0.0)
    return out
