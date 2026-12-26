"""Check the two partial OGD rounds preserved in the M0 fixture.

From the root with this checkout's engine built:
PYTHONPATH=python:oracle:. python -B docs/reports/data/recheck-2026-12-26/ogd/replay.py

The order printed at the end of each prefix is an input to the next deal's
checks. To demonstrate non-identifiability, construct two different legal
orders with the same remaining cards, leader, promotion and exchange.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import gd
from eval.ogd_adapter import normalize as ogd
from infra.history_artifacts import engine_digest

FIXTURE = Path("tests/fixtures/ogd_trace_sample.jsonl")
RANKS = "23456789TJQKA"
PHASES = {"play": gd.Phase.Play, "tribute": gd.Phase.Tribute, "back": gd.Phase.BackTribute}
RULES = gd.RuleConfig.ogd()


def check(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(field)


def key(action: gd.Action) -> tuple:
    kind, rank, cards = action.as_tuple()
    return kind, None if kind in ("JokerBomb", "Pass") else rank, tuple(sorted(cards))


def continuation(engine: gd.Engine, state: gd.MatchState, order: list[int],
                 remaining: list[int]) -> dict:
    """Search for a witness, using natural singles and passes only."""
    blob = state.serialize()
    for seed in range(1, 501):
        rng = random.Random(seed)
        s = gd.MatchState.deserialize(blob)
        moves = []
        while s.phase == gd.Phase.Play and len(moves) < 500:
            seat = s.to_move
            hand = s.hand(seat)
            options = [a for a in engine.legal_actions(s) if not a.cards or
                       (len(a.cards) == 1 and
                        (a.cards[0] != ogd.wild_card_id(s.level) or key(a)[1] == 12))]
            if seat == order[-1]:
                spare = Counter(hand) - Counter(remaining)
                options = [a for a in options if Counter(a.cards) <= spare]
            elif seat != order[s.order.index(-1)]:
                options = [a for a in options if len(a.cards) < len(hand)]
            if not options:
                break
            choice = rng.choice(options)
            moves.append((seat, key(choice)))
            engine.apply(s, choice)
        if s.phase != gd.Phase.RoundEnd or sorted(s.hand(order[-1])) != remaining:
            continue
        result = engine.end_round(s)
        check(result.order == order, "witness order")
        return dict(seed=seed, steps=len(moves), order=result.order, gain=result.gain,
                    post_levels=[RANKS[i] for i in result.levels],
                    suffix_sha256=hashlib.sha256(json.dumps(moves).encode()).hexdigest())
    raise RuntimeError("No continuation found within search budget")


def replay(events: list[dict], witnesses: bool = False) -> list[dict]:
    """Check the fixture structure, including the one single-tribute boundary."""
    engine = gd.Engine(RULES, gd.ActionConfig.full())
    engine.auto_pass = False
    levels, owner, previous = [0, 0], None, None
    reports = []
    for index, chunk in enumerate((events[:14], events[14:30])):
        deal, end = chunk[0], chunk[-1]
        check(deal["event"] == "deal" and end["event"] == "episodeOver", "boundary")
        check(all(e["round"] == index and e["match"] == 0 for e in chunk), "index")
        level = levels[owner] if owner is not None else 0
        check(deal["level"] == end["level"] == RANKS[level], "round level")
        check(deal["team_levels"] == {str(t): RANKS[levels[t]] for t in range(2)}, "team levels")
        check(deal["owner_team"] == owner and
              deal["owner_seat"] == (previous[0] if previous else None), "owner")
        spec = gd.DealSpec()
        spec.hands = [sorted(map(ogd.card_id, h)) for h in deal["hands"]]
        check(all(len(h) == 27 for h in spec.hands) and
              sorted(sum(spec.hands, [])) == sorted(list(range(54)) * 2), "deck")
        spec.level, spec.team_levels = level, levels
        spec.owner = -1 if owner is None else owner
        if previous:
            spec.prev_order = previous
        else:
            spec.leader = deal["first_leader"]
        state = gd.MatchState()
        engine.set_deal(state, spec)
        played = total = 0
        extras, broadcasts = [], []
        for e in chunk[1:-1]:
            kind = e["event"]
            if kind in ("tribute", "back"):
                broadcasts.extend((p, r, ogd.card_id(c), kind == "back") for p, r, c in e["result"])
                check(broadcasts == state.tribute_moves, "exchange")
                continue
            check(kind == "act", "unexpected event")
            check(state.phase == PHASES[e["phase"]], "phase")
            check(state.to_move == e["seat"], "acting seat")
            check(state.hand(e["seat"]) == sorted(map(ogd.card_id, e["hand"])), "hand")
            if state.phase == gd.Phase.Play:
                if not played:
                    check(state.to_move == deal["first_leader"], "leader")
                    check(broadcasts == state.tribute_moves, "exchange")
                played += 1
            actions = {key(a): a for a in engine.legal_actions(state)}
            logged = ogd.normalize_action_list(e["action_list"], deal["level"])
            check(len(logged) == len(e["action_list"]) and logged <= actions.keys(), "candidates")
            total += len(logged)
            for typ, rank, cards in sorted(actions.keys() - logged):
                check(typ == "Straight" and ("StraightFlush", rank, cards) in logged, "extra play")
                extras.append(dict(play=played, straight_also_flush=rank))
            j = e["chosen_index"]
            check(0 <= j < len(logged) and e["action_list"][j] == e["chosen_action"], "choice")
            engine.apply(state, actions[ogd.normalize_action(e["chosen_action"], deal["level"])])
        check(state.phase == gd.Phase.Play and state.order == [-1] * 4, "partial round")
        order = end["order"]
        check(sorted(order) == list(range(4)), "order")
        check(len(end["rest_cards"]) == 1 and end["rest_cards"][0][0] == order[-1], "last seat")
        rest = sorted(map(ogd.card_id, end["rest_cards"][0][1]))
        check(bool(rest) and Counter(rest) <= Counter(state.hand(order[-1])), "rest cards")
        after, _, team, winner = gd.end_of_round(levels, [0, 0], owner, level, order, RULES)
        # Both reported finishes have the banker's partner last. Neither can win a match.
        check(order[0] == 0 and order[-1] == 2 and team == 0 and winner is None
              and after == [levels[0] + 1, levels[1]], "promotion")
        report = dict(play_steps=played, exchange_steps=len(broadcasts),
                      transfers=[[p, r, ogd.id_to_card(c), "back" if b else "tribute"]
                                 for p, r, c, b in broadcasts], first_leader=deal["first_leader"],
                      logged_legal=total, engine_extras=extras,
                      remaining_at_cut=[len(state.hand(i)) for i in range(4)],
                      reported_order=order, conditional_levels=[RANKS[i] for i in after])
        if witnesses:
            swapped = [order[0], order[2], order[1], order[3]]
            report["synthetic_suffixes"] = [continuation(engine, state, o, rest)
                                             for o in (order, swapped)]
            for suffix in report["synthetic_suffixes"]:
                check(suffix["post_levels"] == report["conditional_levels"], "continuation levels")
        reports.append(report)
        levels, owner, previous = after, team, order
    return reports


def controls(events: list[dict]) -> list[str]:
    mutations = [
        (1, "seat", 2, "acting seat"), (2, "hand", [], "hand"),
        (4, "chosen_index", 0, "choice"), (13, "order", [0, 3], "order"),
        (13, "level", "K", "round level"), (13, "rest_cards", [[2, ["HR"]]], "rest cards"),
        (14, "team_levels", {"0": "A", "1": "A"}, "team levels"),
        (14, "owner_seat", 2, "owner"), (14, "first_leader", 0, "leader"),
        (16, "result", [[2, 1, "HR"]], "exchange"), (18, "result", [[0, 2, "S5"]], "exchange"),
        (16, "event", "anti-tribute", "unexpected event"),
    ]
    rejected = []
    for row, field, bad, reason in mutations:
        changed = deepcopy(events)
        changed[row][field] = bad
        try:
            replay(changed)
        except ValueError as err:
            check(str(err) == reason, "wrong rejection reason")
            rejected.append(f"line {row+1} {field}: {reason}")
        else:
            raise AssertionError(f"accepted changed {row} {field}")
    return rejected


if __name__ == "__main__":
    raw = FIXTURE.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    check(len(records) == 31 and records[-1]["event"] == "gameResult", "fixture layout")
    alternate = deepcopy(records)
    for row in (13, 29):
        order = alternate[row]["order"]
        order[1], order[2] = order[2], order[1]
    replay(alternate)
    print(json.dumps(dict(
        fixture_sha256=hashlib.sha256(raw).hexdigest(), engine_digest=engine_digest(),
        scope="Only the two prefixes are observed. Terminal order and rest cards constrain "
              "synthetic suffixes. The disconnected gameResult is excluded.",
        prefixes=replay(records, witnesses=True), rejected_mutations=controls(records),
        swapped_second_and_third_consistent_with_prefixes=True,
    ), indent=2))
