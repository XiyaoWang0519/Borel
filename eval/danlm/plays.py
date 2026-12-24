"""The card and play rows shared by the DanLM v1 and DanZero-V1T players."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from eval.danlm.bridge import (DIM_CARDS as DIM_CARDS, DIM_RANK, DIM_TYPE,
                               PLAY_TYPES, SMALL_JOKER, TYPE_OURS_TO_THEIRS,
                               card_ours_to_theirs, power, their_rank_from_key)

RANK_OFFSET = DIM_CARDS + DIM_TYPE
DIM_PLAY = RANK_OFFSET + DIM_RANK
TYPE_INDEX = {name: index for index, name in enumerate(PLAY_TYPES)}
_RANKLESS = ("Pass", "JokerBomb")


def card_rank(card: int) -> int:
    """Natural rank index 0..12 of a DanLM card; 13 and 14 for the jokers."""
    return 13 + card - SMALL_JOKER if card >= SMALL_JOKER else card % 13


def single_play(card: int) -> np.ndarray:
    """The 80-dim "single" play of one card (DanLM's ``cards_to_actions_80`` row)."""
    row = np.zeros(DIM_PLAY, np.float32)
    row[card] = 1.0
    row[DIM_CARDS + TYPE_INDEX["single"]] = 1.0
    row[RANK_OFFSET + card_rank(card)] = 1.0
    return row


def play_vector(type_name: str, cards_ours: Sequence[int], rank: int | None) -> np.ndarray:
    """DanLM 80-dim play (float32) from a gd type name, gd cards and DanLM rank."""
    row = np.zeros(DIM_PLAY, np.float32)
    for card in cards_ours:
        row[card_ours_to_theirs(int(card))] += 1.0
    row[DIM_CARDS + TYPE_INDEX[TYPE_OURS_TO_THEIRS[type_name]]] = 1.0
    if rank is not None:
        row[RANK_OFFSET + rank] = 1.0
    return row


def action_vector(action, level: int) -> np.ndarray:
    """A ``gd.Action`` in DanLM's encoding; pass and joker bomb carry no rank bit."""
    rank = None if action.type in _RANKLESS else their_rank_from_key(action.type, int(action.key), level)
    return play_vector(action.type, action.cards, rank)


def action_identity(action) -> tuple:
    key = None if action.type in _RANKLESS else int(action.key)
    return action.type, tuple(sorted(int(c) for c in action.cards)), key


def _vector_power(vector: np.ndarray, level: int) -> int:
    """gd power of a single/pair DanLM vector (natural rank -> power, jokers 13/14)."""
    return power(int(vector[RANK_OFFSET:].argmax()), level)


def danlm_order_key(play: np.ndarray, level: int) -> tuple:
    """Where DanLM's move generator lists a play, as far as probing could pin it down.

    ``hand_calculator_v2`` lists plays by type index, then rank; inside one type
    and rank, singles, pairs, triples and bombs come with the fewest wild cards
    first, then in ascending lexicographic order of their 54 card counts (for
    singles: the highest card id first). Measured on 400 random hands: exact
    for singles, pairs and triples; sequences and full houses follow another
    (unidentified) order, and wild-card plays of other ranks can be listed out
    of rank order.
    """
    type_index = int(play[DIM_CARDS:RANK_OFFSET].argmax())
    rank_bits = play[RANK_OFFSET:]
    rank = int(rank_bits.argmax()) if rank_bits.any() else -1
    return type_index, rank, int(play[level]), tuple(play[:DIM_CARDS].tolist())


def break_ties(q: np.ndarray, plays: np.ndarray, level: int) -> int:
    """Index of the row DanLM's ``argmax`` would pick among rows tied at the maximum.

    DanLM takes the first maximum in its own legal-list order, which we do not
    rebuild in full. Ties are rare (about 1 in 30,000 decisions) and arise
    between near-identical plays (the int8 network can map different suits of
    one rank to the same value), so ``danlm_order_key`` decides them.
    """
    best = np.flatnonzero(q == q.max())
    if len(best) == 1:
        return int(best[0])
    return int(min(best, key=lambda i: danlm_order_key(plays[i], level)))


@dataclass
class LegalPlays:
    rows: np.ndarray                 # (N, 80) float32, DanLM encoding
    actions: list                    # gd action played for each row
    declared: list[bool]             # row is a DanLM-only wild declaration


def danlm_legal_plays(actions: Sequence, hand: Sequence[int], level: int,
                      lead: np.ndarray | None) -> LegalPlays:
    """DanLM's legal set for a decision, from our FULL-mode legal list.

    ``lead`` is the trick's current top play (DanLM vector) or ``None`` when
    leading. Order: our engine's order, then the declarations by rank.
    """
    rows: list[np.ndarray] = []
    chosen: list = []
    declared: list[bool] = []
    seen: set[bytes] = set()
    for action in actions:
        if action.type == "FullHouse" and all(int(c) // 4 == level for c in action.cards):
            continue
        row = action_vector(action, level)
        key = row.tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
        chosen.append(action)
        declared.append(False)
    wild = level * 4 + 1                       # heart of the level rank
    wilds = sum(1 for c in hand if int(c) == wild)
    lead_type = None if lead is None else int(lead[DIM_CARDS:RANK_OFFSET].argmax())
    for count, type_name, type_index in ((1, "Single", 1), (2, "Pair", 2)):
        if wilds < count or (lead is not None and lead_type != type_index):
            continue
        reading = next((a for a in actions if a.type == type_name
                        and [int(c) for c in a.cards] == [wild] * count), None)
        for rank in range(13):
            if rank == level:
                continue
            if lead is not None and power(rank, level) <= _vector_power(lead, level):
                continue
            row = play_vector(type_name, [wild] * count, rank)
            if row.tobytes() in seen:
                continue
            seen.add(row.tobytes())
            rows.append(row)
            chosen.append(reading)
            declared.append(True)
    return LegalPlays(np.stack(rows) if rows else np.zeros((0, DIM_PLAY), np.float32),
                      chosen, declared)


def tribute_plays(actions: Sequence) -> tuple[list[int], np.ndarray]:
    """Legal exchange cards in DanLM order, with one single-play row per card."""
    cards = sorted({card_ours_to_theirs(int(a.cards[0])) for a in actions})
    return cards, np.stack([single_play(card) for card in cards])
