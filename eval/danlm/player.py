"""The scalar policy and public history protocol for the pure DanLM players."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import gd
import numpy as np

from eval.danlm.bridge import BIG_JOKER, DIM_CARDS, SMALL_JOKER, card_ours_to_theirs
from eval.danlm.plays import action_identity, action_vector

PLAY_PHASE = int(gd.Phase.Play)
TRIBUTE_PHASE = int(gd.Phase.Tribute)
BACK_PHASE = int(gd.Phase.BackTribute)


def danlm_card_power(card: int, level: int) -> int:
    """DanLM ``single_card_power`` (DanLM card, gd level 0..12): rank, level 98, jokers 99/100."""
    if card >= SMALL_JOKER:
        return 99 + card - SMALL_JOKER
    return 98 if card % 13 == level else card % 13


class RoundRecord:
    """Public trick, finish and tribute history for one round."""

    def __init__(self, level: int, prev_order: Sequence[int] | None,
                 anti: np.ndarray | None) -> None:
        self.level = level                         # gd 0..12
        self.prev_order = list(prev_order) if prev_order else None
        self.anti = anti
        self.records: list[tuple[int, int, int]] = []     # (giver, receiver, DanLM card)
        self.gives: dict[int, int] = {}
        self.receivers: dict[int, int] = {}
        self.played = [np.zeros(DIM_CARDS, np.float32) for _ in range(4)]
        self.trick: list[np.ndarray | None] = [None] * 4
        self.trick_open = True
        self.top: np.ndarray | None = None
        self.holder = -1
        self.passes = 0
        self.finished: list[int] = []

    @property
    def is_double(self) -> bool:
        p3, p4 = self.prev_order[2], self.prev_order[3]
        return (p3 - p4) % 4 == 2

    def tribute_absolute(self) -> np.ndarray | None:
        """``MLPTributeAgent._tribute_received_abs`` after ``notify_tribute``."""
        if self.anti is not None:
            return self.anti
        if self.prev_order is None:
            return None
        absolute = np.zeros((4, DIM_CARDS), np.float32)
        for _, receiver, card in self.records:
            if card >= 0:
                absolute[receiver, card] += 1.0
        return absolute

    def back_to(self, seat: int) -> int:
        return next((payer for payer, r in self.receivers.items() if r == seat), self.prev_order[3])

    def on_tribute(self, seat: int, card: int) -> None:
        p1, p2, p3, p4 = self.prev_order
        self.gives[seat] = card
        if not self.is_double:
            self.receivers[seat] = p1
            self.records.append((seat, p1, card))
        elif len(self.gives) == 2:
            power4 = danlm_card_power(self.gives[p4], self.level)
            power3 = danlm_card_power(self.gives[p3], self.level)
            if power4 == power3:
                self.receivers.update({p4: (p4 + 3) % 4, p3: (p3 + 3) % 4})
            else:
                self.receivers.update({p4: p1, p3: p2} if power4 > power3 else {p4: p2, p3: p1})
            for payer in (p4, p3):
                self.records.append((payer, self.receivers[payer], self.gives[payer]))

    def on_back(self, seat: int, card: int) -> None:
        self.records.append((seat, self.back_to(seat), card))

    def on_play(self, seat: int, vector: np.ndarray, is_pass: bool, cards_left: int) -> None:
        if is_pass:
            self.trick[seat] = vector
            self.passes += 1
            active = sum(1 for s in range(4) if s != self.holder and s not in self.finished)
            if self.passes >= active:
                self.trick_open = True
            return
        if self.trick_open:
            self.trick = [None] * 4
            self.trick_open = False
        self.trick[seat] = vector
        self.top = vector
        self.holder = seat
        self.passes = 0
        self.played[seat] = self.played[seat] + vector[:DIM_CARDS]
        if cards_left == 0 and seat not in self.finished:
            self.finished.append(seat)

    def visible_trick(self) -> list[np.ndarray | None]:
        return [None] * 4 if self.trick_open else list(self.trick)


def anti_tribute_holders(deal: gd.DealSpec, state: gd.MatchState) -> list[int] | None:
    """Seats recorded as resisting tribute, in the lockstep arena's order (twice for a lone holder)."""
    order = [int(s) for s in deal.prev_order]
    if sorted(order) != [0, 1, 2, 3] or state.phase != gd.Phase.Play:
        return None
    _, _, p3, p4 = order
    is_double = (p3 - p4) % 4 == 2
    holders = [s for s in ((p3, p4) if is_double else (p4,))
               if list(state.hand(s)).count(BIG_JOKER) >= 2]
    if not holders and is_double:
        holders = [p4, p3]
    return holders * 2 if len(holders) == 1 else holders


def anti_tribute_matrix(deal: gd.DealSpec, state: gd.MatchState) -> np.ndarray | None:
    """The arena's anti-tribute record when the engine skipped the tribute phase."""
    holders = anti_tribute_holders(deal, state)
    if holders is None:
        return None
    anti = np.zeros((4, DIM_CARDS), np.float32)
    for seat in holders:
        anti[seat, BIG_JOKER] += 1.0
    return anti


class FullModePlayer(ABC):
    """Common history tracking and action selection on the full legal list."""

    needs_history = True

    def __init__(self, name: str) -> None:
        self.name = name
        self.rules = gd.RuleConfig.house()
        self.engine_full = gd.Engine(self.rules, gd.ActionConfig.full())
        self.engine_full.auto_pass = False
        self.events = 0
        self.round: RoundRecord | None = None
        self.pending: tuple[int, list[int] | None, np.ndarray | None] | None = None
        self.decisions = 0
        self.declared_choices = 0

    # -- history protocol -----------------------------------------------------

    def begin_round(self, deal: gd.DealSpec, state: gd.MatchState) -> None:
        """Public round context: level, previous finishing order, anti-tribute."""
        order = [int(s) for s in deal.prev_order]
        has_tribute = sorted(order) == [0, 1, 2, 3]
        self.pending = (int(deal.level), order if has_tribute else None,
                        anti_tribute_matrix(deal, state) if has_tribute else None)
        self.round = RoundRecord(*self.pending)

    def start_match(self, match_id: int = -1) -> None:
        self.events = 0
        self.round = RoundRecord(*self.pending) if self.pending else None

    @property
    def events_seen(self) -> int:
        return self.events

    def observe(self, event: Any) -> None:
        self.events += 1
        record = self._record()
        action = event.action
        if action is None:
            raise ValueError(f"{type(self).__name__} needs the gd action in every event")
        phase = int(event.phase)
        if phase == TRIBUTE_PHASE:
            record.on_tribute(int(event.seat), card_ours_to_theirs(int(action.cards[0])))
        elif phase == BACK_PHASE:
            record.on_back(int(event.seat), card_ours_to_theirs(int(action.cards[0])))
        elif phase == PLAY_PHASE:
            record.on_play(int(event.seat), action_vector(action, record.level),
                           bool(action.is_pass), int(event.cards_left))

    def _record(self) -> RoundRecord:
        if self.round is None:
            raise RuntimeError(f"{self.name}: begin_round(deal, state) was not called")
        return self.round

    @abstractmethod
    def decide(self, state: gd.MatchState) -> Any:
        """Score the full legal list and return the decision."""

    def select(self, engine: gd.Engine, state: gd.MatchState, actions: Sequence,
               rng: Any = None) -> int:
        """Index into ``actions`` (pass a FULL-mode list: suits affect the score)."""
        action = self.decide(state).action
        target = action_identity(action)
        for index, candidate in enumerate(actions):
            if action_identity(candidate) == target:
                return index
        for index, candidate in enumerate(actions):        # same cards, other reading
            if candidate.type == action.type and \
                    sorted(int(c) for c in candidate.cards) == sorted(int(c) for c in action.cards):
                return index
        raise RuntimeError(f"{self.name}: chosen {action} is not among the offered actions; "
                           "offer the full-mode legal list")
