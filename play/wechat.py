"""Choose a move from one seat's visible WeChat round transcript."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import gd
import torch

from eval.history_policy import HistoryPolicy, apply_and_observe, load_history_policy
from play.server import PlayServer, RANKS, reading_label
from play.predictions import decision_predictions


def card_ids(names: list[str]) -> list[int]:
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("cards must be a list of face names")
    ids = [gd.card_id(n) for n in names]
    if any(not 0 <= c < 54 or gd.card_str(c) != n for c, n in zip(ids, names)):
        raise ValueError(f"invalid card faces: {names}")
    return sorted(ids)


def seat_index(value: int) -> int:
    if type(value) is not int or value not in range(4):
        raise ValueError("seat must be 0..3 in play order")
    return value


def table_sequence(matches, faces, level):
    """Order hypotheses by displayed slots, using the high window to break ties."""
    typ = matches[0].type
    copies = {"Straight": 1, "StraightFlush": 1, "Tube": 2, "Plate": 3}.get(typ)
    if copies is None or any(a.type != typ for a in matches):
        return matches
    wild = "H" + level.replace("10","T")
    ordered = []
    for action in matches:
        if all(card == wild or card[1:] == "23456789TJQKA"[(action.key - 1 + pos // copies) % 13]
               for pos,card in enumerate(faces)):
            ordered.append(action)
    return sorted(matches, key=lambda a: (a in ordered, a.key), reverse=True)


class AmbiguousReading(ValueError):
    def __init__(self, index, matches):
        super().__init__(f"event {index} has {len(matches)} legal readings; verify cards/type/key")
        self.index = index
        self.readings = [(a.type, a.key) for a in matches]


class ContradictedReading(ValueError):
    """A later play or the client's legal-action feedback excludes this history."""


def check_table_feedback(actions, observations):
    for observation in observations:
        if observation == "pass_only":
            if any(not a.is_pass for a in actions):
                raise ContradictedReading("Table only allows pass")
        else:
            faces = card_ids(observation)
            if any(a.cards == faces for a in actions):
                raise ContradictedReading("Table rejected these physical cards")


def choose(snapshot: dict, policy: HistoryPolicy, *, top_k: int = 0, with_next_seat: bool = False,
           pass_only: bool = False) -> dict:
    """Replay an independent play-only deal. Seat 0 is always the observer."""
    initial = card_ids(snapshot["initial_hand"])
    hand = card_ids(snapshot["hand"])
    if len(initial) != 27:
        raise ValueError("need all 27 initial cards")
    events = [(seat_index(e["seat"]), card_ids(e["cards"]), e) for e in snapshot["events"]]

    # Reserve all publicly played faces for the seats that played them. The
    # remaining unseen cards only satisfy the native engine's deal contract.
    hands = [initial.copy(), [], [], []]
    for seat, faces, _ in events:
        if seat:
            hands[seat].extend(faces)
    unseen = Counter({c: 2 for c in range(54)})
    for cards in hands:
        if len(cards) > 27:
            raise ValueError("seat played more than its starting hand")
        unseen.subtract(cards)
    if any(n < 0 for n in unseen.values()):
        raise ValueError("visible cards exceed the two-deck inventory")
    pool = iter(unseen.elements())
    for cards in hands[1:]:
        cards.extend(next(pool) for _ in range(27 - len(cards)))

    deal = gd.DealSpec()
    deal.hands = hands
    deal.level = RANKS.index(snapshot["level"])
    deal.team_levels = [RANKS.index(r) for r in snapshot["team_levels"]]
    deal.leader = seat_index(snapshot["leader"])
    engine = PlayServer.new_engine()
    state = gd.MatchState()
    engine.set_deal(state, deal)
    policy.start_match()
    finished_holder = None
    implicit_passes = []
    for i, (seat, faces, event) in enumerate(events):
        legal = engine.legal_actions(state)
        if (finished_holder is not None and seat==(finished_holder+2)%4 and faces
                and event.get("table_order") and not state.top_is_open
                and not any(a.cards==faces for a in legal if state.to_move==seat)):
            # The finished holder's partner is showing a play that cannot
            # beat the old trick. Their earlier pass is already overwritten.
            # Let the engine verify that passing really hands them the lead.
            # Never supply an unobserved pass for the checkpoint's own seat.
            while not state.top_is_open and state.to_move!=0 and state.phase==gd.Phase.Play:
                passed=next((a for a in engine.legal_actions(state) if a.is_pass),None)
                if passed is None:
                    break
                implicit_passes.append((i,state.to_move))
                apply_and_observe(engine,state,passed,[policy])
            if not state.top_is_open or state.to_move!=seat:
                raise ContradictedReading(f"Cannot reconcile partner lead at event {i}")
            legal=engine.legal_actions(state)
        if state.phase != gd.Phase.Play or state.to_move != seat:
            raise ValueError(f"turn mismatch at event {i}")
        check_table_feedback(legal, snapshot.get("feedback",{}).get(i,[]))
        matches = [a for a in legal if a.cards == faces
                   and a.type == event.get("type", a.type)
                   and a.key == event.get("key", a.key)]
        if (len(matches)>1 and event.get("table_order") and
                all(a.type=="FullHouse" for a in matches)):
            # TTIGD lays out the triplet first, including any declared wilds.
            front = event["cards"][:3]
            natural = {card[1:] for card in front if card != "H"+snapshot["level"].replace("10","T")}
            if len(natural)==1:
                rank = natural.pop().replace("T","10")
                if rank in RANKS:
                    matches = [a for a in matches if a.key == gd.power(RANKS.index(rank), deal.level)]
        if len(matches) > 1 and event.get("table_order"):
            matches = table_sequence(matches, event["cards"], snapshot["level"])
        if len(matches) > 1 and event.get("table_order"):
            raise AmbiguousReading(i, matches)
        if len(matches) != 1:
            raise ContradictedReading(f"event {i} has {len(matches)} legal readings; verify cards/type/key")
        apply_and_observe(engine, state, matches[0], [policy])
        if not matches[0].is_pass:
            finished_holder = seat if state.hand_size(seat) == 0 else None
        if state.top_is_open:
            finished_holder=None
    if state.phase != gd.Phase.Play or state.to_move != 0 or sorted(state.hand(0)) != hand:
        raise ValueError("not our turn, or visible hand disagrees with history")
    options = engine.legal_actions(state)
    check_table_feedback(options, snapshot.get("feedback",{}).get(len(events),[]))
    rejected = snapshot.get("rejected",{}).get(len(events),[])
    if rejected:
        excluded={tuple(card_ids(cards)) for cards in rejected}
        options=[a for a in options if tuple(a.cards) not in excluded]
        if not options:
            raise ValueError("No available model action after table feedback")
    if pass_only:
        options = [a for a in options if a.is_pass]
        if not options:
            raise ContradictedReading("Table shows forced pass on a reconstructed lead")
    chosen = policy.select(engine, state, options, random.Random(0))

    def describe(index):
        action = options[index]
        return {"cards": [gd.card_str(c) for c in action.cards], "type": action.type,
                "key": action.key, "label": "不出" if action.is_pass else reading_label(action, deal.level)}

    result = describe(chosen)
    if implicit_passes:
        result["implicit_passes"]=implicit_passes
    if top_k:
        with torch.inference_mode():
            inputs = policy.decision_inputs(engine, state, options)
            logp, predictions = decision_predictions(policy, inputs, chosen, state.order[0])
            if not torch.isfinite(logp).all():
                raise ValueError("Non-finite candidate log probabilities")
            ranked = logp.argsort(descending=True, stable=True)[:top_k].tolist()
            result["ranking"] = [dict(describe(i), probability=logp[i].exp().item(),
                                      chosen=i == chosen) for i in ranked]
            result["legal_count"] = len(options)
            result["predictions"] = predictions
    if with_next_seat:
        engine.apply(state, options[chosen])
        result["next_seat"] = int(state.to_move) if state.phase == gd.Phase.Play else None
    return result


def choose_visible(snapshot: dict, policy: HistoryPolicy, **options) -> dict:
    """Try the policy's preferred reading and prune it on verified table feedback."""
    pending = [snapshot]
    predictions = []
    examined = 0
    started = time.monotonic()
    readings = {}
    viable = []
    while pending:
        current = pending.pop()
        examined += 1
        try:
            result = choose(current, policy, **options)
        except AmbiguousReading as ambiguity:
            readings[ambiguity.index] = ambiguity.readings
            for typ, key in reversed(ambiguity.readings):
                events = current["events"].copy()
                events[ambiguity.index] = dict(events[ambiguity.index], type=typ, key=key)
                pending.append(dict(current, events=events))
            continue
        except ContradictedReading:
            if examined > 1:
                continue
            raise
        predictions.append(result)
        if readings:
            viable.append({i:(e["type"],e["key"]) for i in readings
                           if "type" in (e:=current["events"][i])})
        if time.monotonic()-started > 1.2 or examined >= 64:
            break
    if not predictions:
        raise ValueError("No reading matches the subsequent public plays")
    result = predictions[0]
    if readings:
        result["compatible_histories"] = len(predictions)
        result["reading_evidence"] = dict(candidates=readings, viable=viable,
            policy_choices=[{k:p[k] for k in ("type","key","cards")} for p in predictions],
            exhaustive=not pending)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy = load_history_policy(str(args.checkpoint), device="cpu")
    for line in sys.stdin:
        try:
            result = choose(json.loads(line), policy)
        except (ValueError, KeyError, RuntimeError, TypeError) as error:
            result = {"error": str(error)}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
