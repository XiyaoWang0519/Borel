"""Botzone card IDs for our answers and the replay.

The two decks are identical. The model chooses faces and counts, exactly as in
training; which physical copy goes into the answer is bookkeeping here and
never a model input or a separate candidate.
"""
from copy import copy
from itertools import groupby
import random
from typing import Dict, Iterator, List, Optional, Sequence, Set

from . import pyengine as pe
from .protocol import RoundLog, card_to_gd, claim_faces, face_to_bz, physical_claim

FACE = tuple(card_to_gd(card) for card in range(108))


def returnable(card: int, level: int) -> bool:
    rank = pe.rank_of(FACE[card])
    return rank != level and rank <= 7


def initial_ids(log: RoundLog) -> Dict[int, int]:
    """Original owners of IDs disclosed by our deal, exchanges or later plays."""
    owners = {c: log.me for c in log.deliver}
    exchanged = {}
    for payments in (log.tribute_cards, log.return_cards):
        for seat, card in payments.items():
            exchanged.setdefault(card, seat)
            if owners.setdefault(card, exchanged[card]) != exchanged[card]:
                raise ValueError("exchange disagrees with the original deal")
    for move in log.moves:
        for card in move.action:
            owner = exchanged.get(card, move.seat)
            if owners.setdefault(card, owner) != owner:
                raise ValueError("inconsistent public owner for card %d" % card)
    return owners


def assign_ids(hands: Sequence[Sequence[int]], owners: Dict[int, int],
               rng: random.Random) -> List[Set[int]]:
    """Attach IDs to a sampled face deal, satisfying every revealed original ID."""
    result = [set() for _ in hands]
    for card, seat in owners.items():
        result[seat].add(card)
    for face in range(54):
        pool = [face_to_bz(face, deck) for deck in (0, 1)
                if face_to_bz(face, deck) not in owners]
        rng.shuffle(pool)
        for seat, hand in enumerate(hands):
            need = hand.count(face) - sum(FACE[c] == face for c in result[seat])
            if not 0 <= need <= len(pool):
                raise ValueError("face deal cannot satisfy disclosed card IDs")
            result[seat].update(pool[:need])
            del pool[:need]
    return result


def response_for(action: pe.Action, level: int) -> List[List[int]]:
    if action.is_pass:
        return [[], []]
    declared = claim_faces(action.type_name, action.key, action.cards, level, action.fh_pair)
    if declared is None:
        raise ValueError("invalid platform declaration %r" % action)
    used = list(action.physical)
    return [used, physical_claim(action.cards, declared, used)]


class PlatformState(pe.State):
    def __init__(self, hands: Sequence[Sequence[int]], level: int, leader: int,
                 order: Optional[Sequence[int]], original: Sequence[Set[int]]) -> None:
        super().__init__(hands, level, [level, level], leader, order)
        self.original = original
        self.ids = [set(cards) for cards in original]
        self.played_ids = [set() for _ in hands]
        self.known_ids = [set() for _ in hands]
        self.payments = {}
        self.returns = {}
        self.exchange_ids = []

    def iter_actions(self) -> Iterator[pe.Action]:
        seat = self.to_move
        held = self.ids[seat]
        if self.phase in (pe.PHASE_TRIBUTE, pe.PHASE_BACK_TRIBUTE):
            if self.phase == pe.PHASE_TRIBUTE:
                eligible = pe.generate_tribute(self.hands[seat], self.level)
                faces = {a.cards[0] for a in eligible}
                if eligible and eligible[0].key == 12:
                    faces.add(pe.wild_id(self.level))
                choices = (c for c in self.original[seat] if FACE[c] in faces)
                kind = pe.TRIBUTE
            else:
                choices = (c for c in self.original[seat] if returnable(c, self.level))
                kind = pe.BACK_TRIBUTE
            seen = set()
            for card in sorted(choices, key=lambda c: (FACE[c], c)):
                face = FACE[card]
                if face in seen:        # the second copy of a face is the same choice
                    continue
                seen.add(face)
                a = pe.Action(kind, pe.power(pe.rank_of(face), self.level),
                              counts=pe.counts_of([face]))
                a.physical = (card,)
                yield a
            return

        if self.phase != pe.PHASE_PLAY:
            return
        # One candidate per play. When only one of two held copies is played,
        # the copy others can already place in this hand goes first.
        known = self.known_ids[seat]
        by_face = {}
        for card in sorted(held, key=lambda c: (c not in known, c)):
            by_face.setdefault(FACE[card], []).append(card)
        for reading in pe.generate_moves(self.hands[seat], self.level, self.top):
            if reading.is_pass:
                yield reading
                continue
            action = copy(reading)
            action.physical = self.physical_for(reading.cards, by_face)
            yield action

    @staticmethod
    def physical_for(faces: Sequence[int], by_face: Dict[int, List[int]]) -> tuple:
        chosen = []
        for face, group in groupby(faces):
            chosen.extend(sorted(by_face[face][:len(tuple(group))]))
        return tuple(chosen)

    def legal_actions(self) -> List[pe.Action]:
        return list(self.iter_actions())

    def shown_red_jokers(self, seat: int) -> int:
        # Botzone only announces that tribute was resisted. After a single
        # tribute that pins both red jokers on the last finisher; after a
        # double tribute it does not say which loser held them.
        order = self.prev_order
        single = pe.partner(order[0]) != order[1]
        return 2 if self.anti_tribute and single and seat == order[3] else 0

    def _transfer(self, giver: int, receiver: int, card: int) -> None:
        self.ids[giver].remove(card)
        self.ids[receiver].add(card)
        self.known_ids[giver].discard(card)
        self.known_ids[receiver].add(card)
        self.exchange_ids.append(card)

    def apply(self, action: pe.Action) -> None:
        phase, seat = self.phase, self.to_move
        if phase == pe.PHASE_TRIBUTE:
            self.payments[seat] = action.physical[0]
        elif phase == pe.PHASE_BACK_TRIBUTE:
            self.returns[seat] = action.physical[0]
        elif phase == pe.PHASE_PLAY:
            self.ids[seat].difference_update(action.physical)
            self.played_ids[seat].update(action.physical)
            self.known_ids[seat].difference_update(action.physical)
        super().apply(action)
        if phase == pe.PHASE_TRIBUTE and self.phase == pe.PHASE_BACK_TRIBUTE:
            if self.tribute_payers[1] < 0:
                self.first_leader = pe.partner(self.tribute_payers[0])
            for move in self.tribute_moves:
                self._transfer(move.payer, move.receiver, self.payments[move.payer])
        if phase == pe.PHASE_BACK_TRIBUTE and self.phase != phase:
            # Returns are simultaneous too: the ids move once both are chosen.
            for move in self.tribute_moves:
                if move.back:
                    self._transfer(move.payer, move.receiver, self.returns[move.payer])
