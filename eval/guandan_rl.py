"""Evaluation-only adapter for wlx7/guandan-rl 1.16.1 (single deals at level 2)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import random
from typing import Any

import gd

from eval.history_events import PublicEvent

KINDS = ("Pass", "Single", "Pair", "Triple", "FullHouse", "Straight", "Tube",
         "Plate", "Bomb", "StraightFlush", "JokerBomb")
Move = tuple[int, int, tuple[int, ...]]


def move_key(action: gd.Action) -> Move:
    # The two engines share card IDs and sequence windows. At level 2 the
    # other engine leaves a gap at power 0. Never collapse two declarations.
    kind = KINDS.index(action.type)
    key = int(action.key) + int(kind in (1, 2, 3, 4, 8))
    return kind, key, tuple(sorted(action.cards))


def weights_path() -> Path:
    import guandan
    if guandan.__version__ != "1.16.1":
        raise ValueError("expected guandan-rl 1.16.1")
    return Path(guandan.__file__).parent / "models" / "guandan-medium.pt"


class GuandanRL:
    name = "guandan-rl"
    needs_history = True

    def __init__(self) -> None:
        import torch
        from guandan import _core
        from guandan.agents import GameAgent
        from guandan.model import GuandanNet, ModelConfig

        probe = _core.Game(0)
        probe.set_view([0, 0], -1, 0, [[1, 4], [8], [12], [16]], 0)
        try:
            probe.apply(1, 1, [1])
        except ValueError as exc:
            raise ValueError("build guandan-rl with eval/guandan_rl.patch for low wilds") from exc
        data = torch.load(weights_path(), map_location="cpu", weights_only=True)
        model = GuandanNet(ModelConfig(**data["config"]))
        model.load_state_dict(data["state_dict"])
        self.agent = GameAgent(model.eval())  # upstream network, no search
        self.masked_straights = 0
        self.start_match()

    def start_match(self) -> None:
        self.plays: list[tuple[int, Move]] = []

    def observe(self, event: PublicEvent) -> None:
        self.plays.append((event.seat, move_key(event.action)))

    def view(self, seat: int, hand: Sequence[int]) -> Any:
        """Rebuild from public moves and this seat's cards only, even for self-play."""
        from guandan import _core

        hands: list[list[int]] = [[], [], [], []]
        hands[seat].extend(hand)
        for actor, (_, _, cards) in self.plays:
            hands[actor].extend(cards)
        # The Rust API requires four starting hands. The unplayed cards of
        # other seats are arbitrary fillers, never obtained from the referee.
        known = Counter(c for cards in hands for c in cards)
        unseen = iter(c for c in range(54) for _ in range(2 - known[c]))
        for cards in hands:
            cards.extend(next(unseen) for _ in range(27 - len(cards)))
        game = _core.Game(0)
        game.set_view([0, 0], -1, 0, hands, self.plays[0][0] if self.plays else seat)
        for actor, move in self.plays:
            if actor != game.current:
                raise ValueError("guandan-rl replay diverged from the referee")
            game.apply(*move)
        if game.current != seat or sorted(game.hand(seat)) != sorted(hand):
            raise ValueError("guandan-rl turn or hand mismatch")
        return game

    def select(self, engine: gd.Engine, state: gd.MatchState, actions: Sequence[gd.Action],
               rng: random.Random) -> int:
        if state.level != 0 or state.phase != gd.Phase.Play or state.tribute_moves:
            raise ValueError("guandan-rl adapter requires level 2 without tribute")
        seat = state.to_move
        game = self.view(seat, state.hand(seat))
        kind, key, cards = self.agent.choose(game)
        wanted = (kind, key, tuple(sorted(cards)))
        for i, action in enumerate(actions):
            if move_key(action) == wanted:
                return i
        # Upstream also allows five natural cards of one suit as an ordinary
        # straight. Mask that reading and take its own highest legal score.
        if (kind == 5 and len(cards) == 5 and 1 not in cards
                and len({c % 4 for c in cards}) == 1
                and any(a.type == "StraightFlush" and a.key == key
                        and sorted(a.cards) == list(wanted[2]) for a in actions)):
            self.masked_straights += 1
            legal = {move_key(a): i for i, a in enumerate(actions)}
            for (kind, key, cards), _ in self.agent.evaluate(game):
                index = legal.get((kind, key, tuple(sorted(cards))))
                if index is not None:
                    return index
        raise ValueError(f"guandan-rl move not offered by referee: {wanted}")
