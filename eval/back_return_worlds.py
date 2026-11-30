"""Sample original house deals given only the returner's private and public information."""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

import gd


@dataclass(frozen=True)
class ReturnInfo:
    level: int
    order: tuple[int, ...]
    seat: int
    recipient: int
    original_hand: tuple[int, ...]
    hand: tuple[int, ...]
    prefix: tuple[tuple[int, int, int], ...]  # phase, seat, face
    cards: tuple[int, ...]
    greedy: int


def make_deal(level: int, order: Sequence[int], hands: Sequence[Sequence[int]]) -> gd.DealSpec:
    deal = gd.DealSpec()
    deal.level = level
    deal.owner = -1
    deal.team_levels = [level, level]
    deal.prev_order = order
    deal.hands = hands
    return deal


def describe(engine: gd.Engine, deal: gd.DealSpec, state: gd.MatchState,
             prefix: Sequence[tuple[int, int, int]]) -> ReturnInfo:
    seat = state.to_move
    legal = engine.legal_actions(state)
    greedy = legal[engine.greedy(state)]
    clone = gd.MatchState.deserialize(state.serialize())
    sizes = [len(clone.hand(i)) for i in range(4)]
    engine.apply(clone, greedy)
    recipient, = [i for i in range(4) if len(clone.hand(i)) == sizes[i] + 1]
    return ReturnInfo(deal.level, tuple(deal.prev_order), seat, recipient,
                      tuple(deal.hands[seat]), tuple(state.hand(seat)), tuple(prefix),
                      tuple(a.cards[0] for a in legal), greedy.cards[0])


def positions(engine: gd.Engine, deal: gd.DealSpec) -> Iterator[ReturnInfo]:
    """Return all opportunities on a real evaluation deal before any play actions."""
    state = gd.MatchState()
    engine.set_deal(state, deal)
    prefix = []
    while state.phase in (gd.Phase.Tribute, gd.Phase.BackTribute):
        if state.phase == gd.Phase.BackTribute:
            yield describe(engine, deal, state, prefix)
        action = engine.legal_actions(state)[engine.greedy(state)]
        prefix.append((int(state.phase), state.to_move, action.cards[0]))
        engine.apply(state, action)


def roots(per_role: int, seed: int) -> list[tuple[str, int, ReturnInfo, gd.DealSpec]]:
    """Independently shuffled physical decks, one equally weighted return slot per deal."""
    rng = random.Random(seed)
    engine = gd.Engine()
    found = Counter()
    output = []
    deal_id = 0
    while min(found['partner'], found['opponent']) < per_role:
        deck = [i // 2 for i in range(108)]
        rng.shuffle(deck)
        order = rng.sample(range(4), 4)
        level, slot = rng.randrange(13), rng.randrange(2)
        deal = make_deal(level, order, [sorted(deck[n:n+27]) for n in range(0, 108, 27)])
        opportunities = list(positions(engine, deal))
        if slot < len(opportunities):
            info = opportunities[slot]
            role = 'partner' if info.seat % 2 == info.recipient % 2 else 'opponent'
            if found[role] < per_role:
                output.append((f'{role}-{found[role]:03d}', deal_id, info, deal))
                found[role] += 1
        deal_id += 1
    return output


def verify_prefix(engine: gd.Engine, info: ReturnInfo, deal: gd.DealSpec) -> bool:
    """The engine replays the original tribute, anti-tribute and any earlier return."""
    state = gd.MatchState()
    engine.set_deal(state, deal)
    for phase, seat, card in info.prefix:
        if int(state.phase) != phase or state.to_move != seat:
            return False
        actions = engine.legal_actions(state)
        chosen = actions[engine.greedy(state)]
        if chosen.cards[0] != card:
            return False
        engine.apply(state, chosen)
    if state.phase != gd.Phase.BackTribute or state.to_move != info.seat:
        return False
    if describe(engine, deal, state, info.prefix) != info:
        raise RuntimeError('matching public exchanges failed to recover the same return decision')
    return True


def hidden_worlds(info: ReturnInfo, n: int, seed: int) -> tuple[list[gd.DealSpec], int]:
    """Uniform shuffle conditional on own hand, power caps and observed greedy exchanges.

    Fill the tightest power cap first. The allowed physical-card sets are nested,
    so the number of available choices at each remaining seat is independent of
    which eligible copies were assigned earlier. Rejection then conditions on
    exactly the same public events as in the real-deal generator.
    """
    engine = gd.Engine()
    rng = random.Random(seed)
    base = list(range(108))
    for card in info.original_hand:
        base.remove(2 * card if 2 * card in base else 2 * card + 1)
    wild = 4 * info.level + 1
    powers = [gd.power(c // 4 if c < 52 else c - 39, info.level) for c in range(54)]
    caps = {s: powers[c] for phase, s, c in info.prefix if phase == int(gd.Phase.Tribute)}
    others = sorted((s for s in range(4) if s != info.seat), key=lambda s: caps.get(s, 15))
    deals, attempts = [], 0
    while len(deals) < n:
        attempts += 1
        pool = base.copy()
        hands = [None] * 4
        hands[info.seat] = info.original_hand
        for s in others[:-1]:
            eligible = [p for p in pool if p // 2 == wild or powers[p // 2] <= caps.get(s, 15)]
            chosen = set(rng.sample(eligible, 27))
            hands[s] = sorted(p // 2 for p in chosen)
            pool = [p for p in pool if p not in chosen]
        hands[others[-1]] = sorted(p // 2 for p in pool)
        deal = make_deal(info.level, info.order, hands)
        if verify_prefix(engine, info, deal):
            deals.append(deal)
    return deals, attempts


def hand_kind(info: ReturnInfo) -> dict:
    card = info.greedy
    if card >= 52 or card == 4 * info.level + 1:
        return dict(kind='other', wild_can_replace=False)
    rank = card // 4
    wild = 4 * info.level + 1
    ranks = Counter(c // 4 for c in info.hand if c < 52 and c != wild)
    windows = [(12, 0, 1, 2, 3)] + [tuple(range(i, i+5)) for i in range(9)]
    full = [w for w in windows if rank in w and all(ranks[r] for r in w)]
    if ranks[rank] > 1:
        kind = {2: 'pair', 3: 'triple'}.get(ranks[rank], 'bomb')
    elif any(rank in w[1:-1] for w in full):
        kind = 'straight_middle'
    else:
        kind = 'straight_end' if full else 'isolated'
    return dict(kind=kind, wild_can_replace=bool(full and ranks[rank] == 1 and wild in info.hand))


def record(info: ReturnInfo) -> dict:
    return {**asdict(info), **hand_kind(info)}
