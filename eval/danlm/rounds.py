"""The fixed DanLM deal sequence and the shared gd-refereed round runner."""
from __future__ import annotations

import random
from typing import TYPE_CHECKING

import gd

from eval.history_events import apply_and_observe, needs_history

if TYPE_CHECKING:
    from eval.danlm.player import FullModePlayer


def generate_deals(count: int, seed: int, tribute_fraction: float = 0.5) -> list[gd.DealSpec]:
    """Like ``eval.duplicate.generate_deals`` plus DanLM's random tribute setup."""
    if count < 1 or not 0 <= tribute_fraction <= 1:
        raise ValueError("positive deal count and tribute fraction in [0, 1] required")
    rng = random.Random(seed)
    deals = []
    for _ in range(count):
        deck = [card for card in range(54) for _ in range(2)]
        rng.shuffle(deck)
        deal = gd.DealSpec()
        deal.hands = [sorted(deck[seat * 27:(seat + 1) * 27]) for seat in range(4)]
        deal.level = rng.randrange(13)
        deal.team_levels = [deal.level, deal.level]
        deal.owner = -1
        if rng.random() < tribute_fraction:
            order = list(range(4))
            rng.shuffle(order)
            deal.prev_order = order
        else:
            deal.leader = rng.randrange(4)
        deals.append(deal)
    return deals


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


def play_round(deal: gd.DealSpec, seats: tuple[str, str, str, str], policy,
               opponent: FullModePlayer, rng: random.Random, max_decisions: int = 2000) -> dict:
    """Play one house-rules round with canonical policy seats and a full-mode opponent."""
    rules = gd.RuleConfig.house()
    engine_full = gd.Engine(rules, gd.ActionConfig.full())
    engine_canon = gd.Engine(rules, gd.ActionConfig())
    engine_full.auto_pass = engine_canon.auto_pass = False
    state = gd.MatchState()
    engine_full.set_deal(state, deal)
    kind = tribute_kind(deal, state)
    opponent.begin_round(deal, state)
    opponent.start_match()
    listeners = [opponent]
    if needs_history(policy):
        policy.start_match()
        listeners.append(policy)
    elif hasattr(policy, "start_match"):
        policy.start_match()
    decisions = declared = 0
    while state.phase != gd.Phase.RoundEnd:
        if decisions >= max_decisions:
            raise RuntimeError(f"round exceeded {max_decisions} decisions")
        seat = int(state.to_move)
        if seats[seat] == "ours":
            actions = engine_canon.legal_actions(state)
            if len(actions) == 1:
                action = actions[0]
            else:
                action = actions[policy.select(engine_canon, state, actions, rng)]
        else:
            actions = engine_full.legal_actions(state)
            if len(actions) == 1:
                action = actions[0]
            else:
                decision = opponent.decide(state)
                action, declared = decision.action, declared + int(decision.declared)
        apply_and_observe(engine_full, state, action, listeners)
        decisions += 1
    if needs_history(policy) and policy.events_seen != opponent.events_seen:
        raise RuntimeError("the two players saw different event counts")
    result = engine_full.end_round(state)
    return {"order": [int(s) for s in result.order], "returns": [int(r) for r in result.seat_return],
            "decisions": decisions, "tribute": kind, "declared_wild": declared}


def play_leg(deal: gd.DealSpec, seats: tuple[str, str, str, str], policy, v1t: FullModePlayer,
             rng: random.Random, max_decisions: int = 2000) -> dict:
    """Compatibility entry point with the V1T arena's original result field."""
    result = play_round(deal, seats, policy, v1t, rng, max_decisions)
    result["v1t_declared_wild"] = result.pop("declared_wild")
    return result
