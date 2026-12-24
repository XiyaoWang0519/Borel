"""Auxiliary prediction heads on the history actor's shared encoder (Oct 2026).

Four supervised targets, all free labels of own-lineage self-play, none of
which enters the actor's inputs or scoring path (``aux_heads`` in
``HistoryPolicyConfig``; a head's weights change nothing until its loss is on):

* ``next``: the next public token at EVERY encoded stream position, all seats
  and phases. Position ``s`` of ``encode_stream`` has seen the first ``s``
  tokens and predicts token ``s``, so the labels are the stream itself. The
  target is factorised over the token's fields (one cross-entropy per one-hot
  field, a mean binary cross-entropy per multi-hot field) instead of a flat
  action vocabulary, so the head stays a width x 179 linear map.
* ``belief``: who holds which unseen cards, from the final decision state
  (``HistoryPolicyConfig.state_width``). The
  rollout buffer stores the three hidden hands' per-card counts (relative
  seats +1, +2, +3) for the critic; the head predicts, per card, the seat each
  unseen copy sits in. That per-card seat distribution is exactly what a
  constrained hidden-hand sampler for test-time search needs.
* ``outcome``: the acting team's return of the current round, from the same
  final decision state (regression; the dense value-like signal DanLM's trunk gets).
* ``lead`` (Nov 2026): for the executed candidate, which seat leads the next
  trick of the round, or that the round ends first (5 classes,
  ``train.history_response.next_leader_labels``). Unlike the other three it
  reads the scorer's input (decision state, candidate and, when configured, the
  candidate context) of the chosen candidate, because who keeps the lead depends
  on the play. The response head (``response_mode``) predicts only the first
  opposing seat's reply; this target runs to the end of the trick and counts
  the partner.
* ``rank_count`` (Borel 2, December 2026): per hidden seat, how many cards of
  each rank it holds, from the decision state. 13 ranks of 0..8 cards, each
  joker 0..2, and the round's wild heart card 0..2 on its own (it also counts
  in its rank). A full distribution per count (cross-entropy); classes the
  public counts rule out (more than the seat holds, more than are unseen,
  fewer than must be there) are masked. ``rank_count_baseline`` is the loss of
  the hypergeometric guess from the hand sizes alone. Labels are the stored
  hidden counts; no new storage.
* ``can_beat`` (Borel 2): for a few candidates of each Play row (the executed
  one and the most probable others, ``can_beat_candidates`` in all), whether
  each other seat, partner included, could answer it if it were the trick's
  top: not at all, only with a bomb, or with an ordinary play; and whether one
  answer would empty that hand. Labels come from the engine's legal moves
  (``gd.can_beat_labels``), which describe what a seat could do, unlike the
  response head's record of what it did. Finished seats, pass candidates and
  exchange rows carry no label. Like ``lead`` the head reads the scorer input
  of those candidates.
* ``branch`` (Borel 2): one value per candidate from the scorer input, trained
  by ``train.history_branch`` on the results of branches played from a few
  training decisions, with its own weight (``branch_coef``), not ``aux_coef``.

Exchange rows (``tribute_policy="learned"``): ``next`` reads the public stream
and does not depend on the decision row. ``belief`` and ``outcome`` are
defined on Tribute/BackTribute rows as well (the stored hidden counts are the
other hands at that decision, before a held simultaneous card moves; the
outcome is the team's round return) and train on every stored row. ``lead``
and the response head are Play-only: the trainer filters exchange rows out
before building their labels.

Information boundary: labels are only read by the losses below, which the
learner computes from stored rows and public streams; ``HistoryActor`` never
receives a label. Future public events supply ``next`` labels, hidden counts
and round results supply the other two. ``rank_count`` masks and baseline use
only public counts (hand sizes, unseen copies); ``can_beat`` picks candidates
by the actor's own detached probabilities.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from train.public_history import TOKEN_DIM
from train.rollout_targets import HIDDEN_SEATS, NUM_CARDS

AUX_HEADS = ("next", "belief", "outcome", "lead", "rank_count", "can_beat", "branch")

# Public token layout (train/public_history.py public_token, cpp/include/gd/encoder.h).
SEAT = slice(0, 4)
CARDS1 = slice(4, 58)
CARDS2 = slice(58, 112)
TYPE = slice(112, 125)
KEY = slice(125, 140)
BOMB = slice(140, 147)          # one-hot for bombs, all zero otherwise
WILDS = slice(147, 150)
TRIBUTE_FLAGS = slice(150, 158)  # always zero in the public token
CARDS_LEFT = slice(158, 186)
assert CARDS_LEFT.stop == TOKEN_DIM

# One-hot fields (cross-entropy) and multi-hot fields (mean binary cross-entropy).
ONE_HOT_FIELDS = (("seat", SEAT), ("type", TYPE), ("key", KEY), ("wilds", WILDS),
                  ("cards_left", CARDS_LEFT))
MULTI_HOT_FIELDS = (("cards1", CARDS1), ("cards2", CARDS2))
BOMB_CLASSES = BOMB.stop - BOMB.start + 1      # sizes 4..10 plus "not a bomb"
NEXT_LOGITS = (sum(s.stop - s.start for _, s in ONE_HOT_FIELDS)
               + sum(s.stop - s.start for _, s in MULTI_HOT_FIELDS) + BOMB_CLASSES)
NEXT_FIELDS = len(ONE_HOT_FIELDS) + len(MULTI_HOT_FIELDS) + 1   # the bomb field

# rank_count: per hidden seat 13 ranks x 9 classes (0..8), 2 jokers x 3 and the
# wild heart card x 3 (0..2): 16 targets, 126 logits.
RANK_CLASSES = 9
JOKER_CLASSES = 3
RANK_COUNT_TARGETS = 16
RANK_COUNT_PER_SEAT = 13 * RANK_CLASSES + 3 * JOKER_CLASSES
RANK_COUNT_LOGITS = HIDDEN_SEATS * RANK_COUNT_PER_SEAT
# can_beat: per hidden seat 3 classes (cannot, bomb only, ordinary) + 1 finish logit.
CAN_BEAT_CLASSES = 3
CAN_BEAT_LOGITS = HIDDEN_SEATS * (CAN_BEAT_CLASSES + 1)


def parse_aux_heads(spec: str) -> tuple[str, ...]:
    """``"next,belief"`` -> ``("next", "belief")`` in canonical order; "" -> ()."""
    names = [part.strip() for part in str(spec).split(",") if part.strip()]
    unknown = set(names) - set(AUX_HEADS)
    if unknown:
        raise ValueError(f"unknown auxiliary heads {sorted(unknown)}; choose from {AUX_HEADS}")
    return tuple(name for name in AUX_HEADS if name in names)


def canonical_aux_heads(spec: str) -> str:
    return ",".join(parse_aux_heads(spec))


def _next_slices() -> dict[str, slice]:
    """Logit slices of the next-token head, in layout order."""
    slices, start = {}, 0
    for name, field in (*ONE_HOT_FIELDS, *MULTI_HOT_FIELDS):
        width = field.stop - field.start
        slices[name] = slice(start, start + width)
        start += width
    slices["bomb"] = slice(start, start + BOMB_CLASSES)
    assert start + BOMB_CLASSES == NEXT_LOGITS
    return slices


NEXT_SLICES = _next_slices()
_NEXT_WIDTHS = [s.stop - s.start for s in NEXT_SLICES.values()]


def next_token_loss(logits: Tensor, tokens: Tensor, valid: Tensor) -> dict[str, Tensor]:
    """Factorised next-token loss over positions where ``valid`` is true.

    ``logits`` ``[..., NEXT_LOGITS]`` predict ``tokens`` ``[..., TOKEN_DIM]`` at
    the same index (the caller aligns position ``s`` with token ``s``);
    ``valid`` ``[...]`` masks padding. Returns the field losses' mean
    (``next_loss``; the mean over the eight fields keeps this head at the same
    order of magnitude as the other heads, so ``aux_coef`` weighs them evenly),
    each field's own mean, and type/seat accuracies plus the fraction of
    positions whose 108 card bits are all right (``next_cards_exact``). Means
    are over valid positions; an all-padding batch gives zeros.
    """
    logits = logits.reshape(-1, NEXT_LOGITS).float()
    # One split lets autograd concatenate the field gradients in one pass.
    parts = dict(zip(NEXT_SLICES, logits.split(_NEXT_WIDTHS, dim=-1)))
    tokens = tokens.reshape(-1, TOKEN_DIM)
    weight = valid.reshape(-1).to(logits.dtype)
    total = weight.sum().clamp_min(1.0)

    def masked_mean(values: Tensor) -> Tensor:
        return (values * weight).sum() / total

    stats: dict[str, Tensor] = {}
    loss = logits.new_zeros(())
    for name, field in ONE_HOT_FIELDS:
        target = tokens[:, field].argmax(-1)
        part = parts[name]
        stats[f"next_{name}_loss"] = masked_mean(F.cross_entropy(part, target, reduction="none"))
        loss = loss + stats[f"next_{name}_loss"]
        if name in ("type", "seat"):
            stats[f"next_{name}_accuracy"] = masked_mean((part.argmax(-1) == target).to(logits.dtype))
    cards_right = torch.ones_like(weight, dtype=torch.bool)
    for name, field in MULTI_HOT_FIELDS:
        target = tokens[:, field].to(logits.dtype)
        part = parts[name]
        stats[f"next_{name}_loss"] = masked_mean(
            F.binary_cross_entropy_with_logits(part, target, reduction="none").mean(-1))
        loss = loss + stats[f"next_{name}_loss"]
        cards_right &= ((part > 0) == (target > 0.5)).all(-1)
    stats["next_cards_exact"] = masked_mean(cards_right.to(logits.dtype))
    bomb = tokens[:, BOMB]
    bomb_target = torch.where(bomb.sum(-1) > 0, bomb.argmax(-1),
                              torch.full_like(bomb[:, 0], BOMB_CLASSES - 1, dtype=torch.long))
    stats["next_bomb_loss"] = masked_mean(
        F.cross_entropy(parts["bomb"], bomb_target, reduction="none"))
    loss = loss + stats["next_bomb_loss"]
    stats["next_loss"] = loss / NEXT_FIELDS
    return stats


def belief_loss(logits: Tensor, hidden: Tensor) -> dict[str, Tensor]:
    """Per-card seat assignment likelihood of the hidden counts.

    ``logits`` ``[n, 54, 3]``: for each card, one logit per relative seat
    (+1, +2, +3). ``hidden`` ``[n, 3, 54]`` (or ``[n, 162]``): the stored
    counts of that seat's unseen copies of that card. The loss is the mean
    negative log-probability per unseen copy of the seat that actually holds
    it; ``belief_baseline`` is the same quantity for the hand-size proportional
    guess (what uniform determinization implies), so the gap is the head's
    information in nats per card.
    """
    counts = hidden.reshape(len(hidden), HIDDEN_SEATS, NUM_CARDS).to(logits.dtype).transpose(1, 2)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    total = counts.sum().clamp_min(1.0)
    loss = -(counts * log_probs).sum() / total
    with torch.no_grad():
        per_seat = counts.sum(1)                                   # [n, 3]
        share = per_seat / per_seat.sum(-1, keepdim=True).clamp_min(1.0)
        baseline = -(counts * share.clamp_min(1e-12).log()[:, None, :]).sum() / total
    return {"belief_loss": loss, "belief_baseline": baseline}


def outcome_loss(prediction: Tensor, target: Tensor) -> dict[str, Tensor]:
    """Squared error of the predicted round return; ``outcome_baseline`` is the
    minibatch's target variance (the error of predicting the mean)."""
    prediction = prediction.reshape(-1).float()
    target = target.reshape(-1).to(prediction.dtype)
    loss = F.mse_loss(prediction, target)
    with torch.no_grad():
        baseline = target.var(unbiased=False) if len(target) > 1 else target.new_zeros(())
    return {"outcome_loss": loss, "outcome_baseline": baseline}


def round_outcomes(buffer, rows: np.ndarray) -> np.ndarray:
    """The acting team's round return for each stored row (its trajectory's
    reward); rows of unfinished rounds are refused."""
    rows = np.asarray(rows, np.int64)
    traj = buffer.compact()["traj"][rows]
    records = buffer.trajectories
    complete = np.fromiter((t.complete for t in records), bool, len(records))
    if not complete[traj].all():
        raise ValueError("round outcomes require a completed round")
    rewards = np.fromiter((t.reward for t in records), np.float32, len(records))
    return rewards[traj]


def lead_loss(logits: Tensor, targets: Tensor) -> dict[str, Tensor]:
    """Cross-entropy of the next-trick-leader head over the executed candidates.

    ``lead_baseline`` is the accuracy of always naming the minibatch's most
    common class, the number ``lead_accuracy`` has to beat.
    """
    logits = logits.float()
    if not len(targets):
        # No executed Play action (a minibatch of exchange rows only): a zero
        # loss still connected to the head, so every parameter gets a gradient.
        zero = logits.sum() * 0.0
        return {"lead_loss": zero, "lead_accuracy": zero.detach(), "lead_baseline": zero.detach()}
    # Use the known class count. CUDA bincount would sync to read the maximum.
    classes = torch.arange(logits.shape[-1], device=targets.device)
    counts = (targets[:, None] == classes).sum(0).to(logits.dtype)
    return {"lead_loss": F.cross_entropy(logits, targets),
            "lead_accuracy": (logits.argmax(-1) == targets).to(logits.dtype).mean(),
            "lead_baseline": counts.max() / counts.sum()}


# ---- Borel 2: rank_count -----------------------------------------------------------

def rank_count_targets(hidden: Tensor, level: Tensor) -> dict[str, Tensor]:
    """Targets and public bounds of the rank-count head.

    ``hidden`` ``[n, 3, 54]`` (or ``[n, 162]``): the three other hands' card
    counts (relative seats +1..+3); ``level`` ``[n]``: the round's level rank.
    Returns ``target`` ``[n, 3, 16]`` (13 ranks, black joker, red joker, wild
    heart card), the public ``low``/``high`` bounds of each count, ``total``
    (copies unseen by the mover, summed over the three seats: public, since it
    is 8 or 2 minus the mover's own and the played copies), ``size`` ``[n, 3]``
    (each hand's size, public) and ``valid`` ``[n, 3]`` (seats still holding
    cards).
    """
    counts = hidden.reshape(len(hidden), HIDDEN_SEATS, NUM_CARDS).long()
    ranks = counts[:, :, :52].reshape(len(counts), HIDDEN_SEATS, 13, 4).sum(-1)
    wild = counts.gather(2, (level.long() * 4 + 1)[:, None, None].expand(-1, HIDDEN_SEATS, 1))
    target = torch.cat((ranks, counts[:, :, 52:54], wild), dim=-1)        # [n, 3, 16]
    size = counts.sum(-1)                                                  # [n, 3]
    total = target.sum(1, keepdim=True).expand_as(target)                  # unseen copies
    pool = size.sum(-1)[:, None, None]
    high = torch.minimum(total, size[:, :, None])
    low = (size[:, :, None] + total - pool).clamp_min(0)
    return {"target": target, "low": low, "high": high, "total": total, "size": size,
            "valid": size > 0}


def _log_choose(n: Tensor, k: Tensor) -> Tensor:
    return torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)


def rank_count_loss(logits: Tensor, hidden: Tensor, level: Tensor) -> dict[str, Tensor]:
    """Masked cross-entropy of every count of every hand still holding cards.

    ``logits`` ``[n, RANK_COUNT_LOGITS]``. ``rank_count_baseline`` is the mean
    negative log-probability of the same targets under the hypergeometric
    distribution of a random deal of the unseen cards into the hand sizes;
    ``rank_count_accuracy`` the share of counts whose most probable allowed
    class is right.
    """
    t = rank_count_targets(hidden, level)
    n = len(logits)
    per_seat = logits.float().reshape(n, HIDDEN_SEATS, RANK_COUNT_PER_SEAT)
    ranks = per_seat[:, :, :13 * RANK_CLASSES].reshape(n, HIDDEN_SEATS, 13, RANK_CLASSES)
    small = per_seat[:, :, 13 * RANK_CLASSES:].reshape(n, HIDDEN_SEATS, 3, JOKER_CLASSES)
    small = F.pad(small, (0, RANK_CLASSES - JOKER_CLASSES), value=0.0)
    scores = torch.cat((ranks, small), dim=2)                              # [n, 3, 16, 9]
    classes = torch.arange(RANK_CLASSES, device=logits.device)
    allowed = (classes >= t["low"][..., None]) & (classes <= t["high"][..., None])
    log_probs = F.log_softmax(scores.masked_fill(~allowed, -1e9), dim=-1)
    target = t["target"]
    picked = log_probs.gather(-1, target[..., None])[..., 0]               # [n, 3, 16]
    weight = t["valid"][..., None].expand_as(picked).to(picked.dtype)
    count = weight.sum()
    if float(count) == 0:
        zero = logits.sum() * 0.0
        return {"rank_count_loss": zero, "rank_count_baseline": zero.detach(),
                "rank_count_accuracy": zero.detach()}
    loss = -(picked * weight).sum() / count
    with torch.no_grad():
        right = (log_probs.argmax(-1) == target).to(picked.dtype)
        accuracy = (right * weight).sum() / count
        k = target.to(torch.float64)
        big_k = t["total"].to(torch.float64)
        size = t["size"][:, :, None].to(torch.float64).expand_as(k)
        pool = t["size"].sum(-1)[:, None, None].to(torch.float64).expand_as(k)
        hyper = (_log_choose(big_k, k) + _log_choose(pool - big_k, size - k)
                 - _log_choose(pool, size))
        baseline = -(hyper.to(picked.dtype) * weight).sum() / count
    return {"rank_count_loss": loss, "rank_count_baseline": baseline,
            "rank_count_accuracy": accuracy}


# ---- Borel 2: can_beat --------------------------------------------------------------

def select_label_candidates(logits: Tensor, rows: Tensor, offsets: Tensor, chosen: Tensor,
                            is_pass: Tensor, total: int, decisions: Tensor | None = None
                            ) -> Tensor:
    """Global candidate indices to label: per decision the executed candidate and
    the most probable others, ``total`` distinct ones in all, passes dropped.

    ``logits`` ``[candidates]`` (detached inside), ``rows`` the decision of each
    candidate, ``offsets`` ``[decisions + 1]``, ``chosen`` the executed global
    index per decision, ``is_pass`` ``[candidates]``. ``decisions`` restricts
    the result to those decisions (e.g. Play rows). Sorted by decision, then by
    rank (executed first).
    """
    scores = logits.detach().float().clone()
    count = len(offsets) - 1
    # The executed candidate first, then the others by probability; never a pass.
    scores[chosen] = float("inf")
    scores[is_pass] = float("-inf")
    local = torch.arange(len(scores), device=scores.device) - offsets[:-1][rows]
    width = int((offsets[1:] - offsets[:-1]).max()) if count else 0
    table = torch.full((count, max(width, 1)), float("-inf"), device=scores.device)
    table[rows, local] = scores
    k = min(int(total), table.shape[1])
    values, top = table.topk(k, dim=1)                                     # [decisions, k]
    keep = values > float("-inf")
    if decisions is not None:
        mask = torch.zeros(count, dtype=torch.bool, device=scores.device)
        mask[decisions] = True
        keep &= mask[:, None]
    return (offsets[:-1][:, None] + top)[keep]


def can_beat_targets(cand: np.ndarray, hidden: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """``[k, 3, 2]`` labels (class, finish) of ``k`` candidates against each of the
    three other hands; class -1 marks a seat with no cards (no label)."""
    import gd

    k = len(cand)
    hidden = np.asarray(hidden, np.uint8).reshape(k, HIDDEN_SEATS, NUM_CARDS)
    flat = gd.can_beat_labels(np.repeat(np.asarray(cand, np.float32), HIDDEN_SEATS, axis=0),
                              hidden.reshape(k * HIDDEN_SEATS, NUM_CARDS),
                              np.repeat(np.asarray(levels, np.int32), HIDDEN_SEATS))
    labels = np.asarray(flat, np.int64).reshape(k, HIDDEN_SEATS, 2)
    labels[hidden.sum(-1) == 0] = -1
    return labels


def can_beat_loss(logits: Tensor, labels: Tensor) -> dict[str, Tensor]:
    """Cross-entropy of the class and binary cross-entropy of the finish bit over
    every (candidate, seat) with a label. ``can_beat_baseline`` is the accuracy of
    always naming the most common class. No labelled pair: zero loss, graph kept."""
    logits = logits.float().reshape(len(logits), HIDDEN_SEATS, CAN_BEAT_CLASSES + 1)
    labels = labels.reshape(len(labels), HIDDEN_SEATS, 2)
    valid = labels[..., 0] >= 0
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return {"can_beat_loss": zero, "can_beat_class_loss": zero.detach(),
                "can_beat_finish_loss": zero.detach(), "can_beat_accuracy": zero.detach(),
                "can_beat_baseline": zero.detach()}
    scores = logits[valid]
    cls = labels[..., 0][valid]
    finish = labels[..., 1][valid].to(scores.dtype)
    class_loss = F.cross_entropy(scores[:, :CAN_BEAT_CLASSES], cls)
    finish_loss = F.binary_cross_entropy_with_logits(scores[:, CAN_BEAT_CLASSES], finish)
    with torch.no_grad():
        accuracy = (scores[:, :CAN_BEAT_CLASSES].argmax(-1) == cls).to(scores.dtype).mean()
        classes = torch.arange(CAN_BEAT_CLASSES, device=cls.device)
        counts = (cls[:, None] == classes).sum(0).to(scores.dtype)
        baseline = counts.max() / counts.sum()
    return {"can_beat_loss": class_loss + finish_loss, "can_beat_class_loss": class_loss.detach(),
            "can_beat_finish_loss": finish_loss.detach(), "can_beat_accuracy": accuracy,
            "can_beat_baseline": baseline}
