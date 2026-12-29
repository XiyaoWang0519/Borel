"""The fixed DanLM deal sequence and the shared gd-refereed round runner."""
from __future__ import annotations

import random
from collections.abc import Generator
from typing import TYPE_CHECKING

import gd

from eval.duplicate import make_deal
from eval.history_events import apply_and_observe, needs_history

if TYPE_CHECKING:
    from eval.danlm.player import FullModePlayer


def generate_deals(count: int, seed: int, tribute_fraction: float = 0.5) -> list[gd.DealSpec]:
    """Like ``eval.duplicate.generate_deals`` plus DanLM's random tribute setup."""
    if count < 1 or not 0 <= tribute_fraction <= 1:
        raise ValueError("positive deal count and tribute fraction in [0, 1] required")
    rng = random.Random(seed)
    return [make_deal(rng, tribute_fraction) for _ in range(count)]


def has_tribute(deal: gd.DealSpec) -> bool:
    """True when the deal opens in its tribute phase (a full previous order)."""
    return sorted(int(s) for s in deal.prev_order) == [0, 1, 2, 3]


def deal_to_json(deal: gd.DealSpec) -> dict:
    return {"hands": [list(h) for h in deal.hands], "level": int(deal.level),
            "team_levels": list(deal.team_levels), "leader": int(deal.leader),
            "prev_order": list(deal.prev_order) if has_tribute(deal) else []}


def deal_from_json(payload: dict) -> gd.DealSpec:
    deal = gd.DealSpec()
    deal.hands = payload["hands"]
    deal.level = payload["level"]
    deal.team_levels = payload["team_levels"]
    deal.owner = -1
    if len(payload["prev_order"]) == 4:
        deal.prev_order = payload["prev_order"]
    else:
        deal.leader = payload["leader"]
    return deal


def tribute_kind(deal: gd.DealSpec, state: gd.MatchState) -> str:
    """none, single, double or anti, read right after ``set_deal``."""
    if not has_tribute(deal):
        return "none"
    if state.phase == gd.Phase.Play:
        return "anti"
    p3, p4 = int(deal.prev_order[2]), int(deal.prev_order[3])
    return "double" if (p3 - p4) % 4 == 2 else "single"


def start_round(deal: gd.DealSpec) -> tuple[gd.Engine, gd.Engine, gd.MatchState]:
    """Our seats index canonical legal actions. The opponent and referee use full mode."""
    rules = gd.RuleConfig.house()
    full = gd.Engine(rules, gd.ActionConfig.full())
    canonical = gd.Engine(rules, gd.ActionConfig())
    full.auto_pass = canonical.auto_pass = False
    state = gd.MatchState()
    full.set_deal(state, deal)
    return full, canonical, state


def _action_index(actions: list[gd.Action], selected: gd.Action) -> int:
    try:
        return actions.index(selected)
    except ValueError:
        # Standalone opponents can regenerate the legal list in decide().
        # Match the full reading, including the pair rank of a full house.
        def reading(a):
            return a.as_tuple(), a.fh_pair_rank, a.wilds

        key = reading(selected)
        index, = (i for i, a in enumerate(actions) if reading(a) == key)
        return index


def play_round(deal: gd.DealSpec, seats: tuple[str, str, str, str], policy,
               opponent: FullModePlayer, rng: random.Random, max_decisions: int = 2000,
               *, record_actions: bool = False) -> dict:
    """Play one house-rules round with canonical policy seats and a full-mode opponent."""
    turns = play_turns(deal, seats, policy, opponent, rng, max_decisions, record_actions=record_actions)
    choice = None
    while True:
        try:
            engine, state, actions = turns.send(choice)
        except StopIteration as finished:
            return finished.value
        choice = policy.select(engine, state, actions, rng)


def play_turns(deal: gd.DealSpec, seats: tuple[str, str, str, str], policy,
               opponent: FullModePlayer, rng: random.Random, max_decisions: int = 2000,
               *, record_actions: bool = False,
               ) -> Generator[tuple[gd.Engine, gd.MatchState, list[gd.Action]], int | None, dict]:
    """Run until a play choice is needed. Send its local index to resume."""
    engine_full, engine_canon, state = start_round(deal)
    kind = tribute_kind(deal, state)
    opponent.begin_round(deal, state)
    opponent.start_match()
    # Only opt in on the class that defines the fast path. An inherited
    # method could bypass a subclass override of decide(state).
    decide_from_actions = (opponent.decide_from_actions
                           if "decide_from_actions" in vars(type(opponent)) else None)
    listeners = [opponent]
    if needs_history(policy):
        policy.start_match()
        listeners.append(policy)
    elif hasattr(policy, "start_match"):
        policy.start_match()
    decisions = declared = 0
    indices = []
    while state.phase != gd.Phase.RoundEnd:
        if decisions >= max_decisions:
            raise RuntimeError(f"round exceeded {max_decisions} decisions")
        seat = int(state.to_move)
        if seats[seat] == "ours":
            actions = engine_canon.legal_actions(state)
            if len(actions) == 1:
                action = actions[0]
            elif state.phase == gd.Phase.Play:
                choice = yield engine_canon, state, actions
                action = actions[choice]
            else:
                action = actions[policy.select(engine_canon, state, actions, rng)]
        else:
            actions = engine_full.legal_actions(state)
            if len(actions) == 1:
                action = actions[0]
            else:
                decision = (decide_from_actions(state, actions) if decide_from_actions is not None
                            else opponent.decide(state))
                action, declared = decision.action, declared + int(decision.declared)
        if record_actions:
            # DanLM's own row numbers can differ from the referee's (including
            # exchanges and declared wilds). Its fast path returns a list member.
            indices.append(_action_index(actions, action))
        apply_and_observe(engine_full, state, action, listeners)
        decisions += 1
    if needs_history(policy) and policy.events_seen != opponent.events_seen:
        raise RuntimeError("the two players saw different event counts")
    result = engine_full.end_round(state)
    return {"order": [int(s) for s in result.order], "returns": [int(r) for r in result.seat_return],
            "decisions": decisions, "tribute": kind, "declared_wild": declared,
            **({"action_indices": indices} if record_actions else {})}


def play_leg(deal: gd.DealSpec, seats: tuple[str, str, str, str], policy, v1t: FullModePlayer,
             rng: random.Random, max_decisions: int = 2000) -> dict:
    """Compatibility entry point with the V1T arena's original result field."""
    result = play_round(deal, seats, policy, v1t, rng, max_decisions)
    result["v1t_declared_wild"] = result.pop("declared_wild")
    return result
