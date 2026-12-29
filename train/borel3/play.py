"""House-rule play and isolated forced continuations for the Borel 3 reference."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gd
import numpy as np
import torch

from train.borel3 import DEPTHS
from train.borel3.auxiliary import ENDED, HORIZON, Future
from train.borel3.history import PublicCache
from train.borel3.model import Borel3Actor, choose
from train.common.inputs import DecisionInputs, StreamBatch
from train.history_events import apply_and_observe, held_exchange_count
from train.public_history import PublicStream
from train.rollout_targets import team_return

ENDGAME_CARDS = 40


def make_engine() -> gd.Engine:
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    engine.auto_pass = False  # lone passes must also enter the public stream
    return engine


@dataclass
class Table:
    state: gd.MatchState
    stream: PublicStream
    cache: PublicCache = field(default_factory=PublicCache)

    @classmethod
    def new(cls, engine: gd.Engine, seed: int, match: int = 0) -> Table:
        state = gd.MatchState()
        engine.new_match(state, seed)
        return cls(state, PublicStream(match))

    def observe(self, event: Any) -> None:
        self.stream.append(event)

    def play(self, engine: gd.Engine, action: gd.Action) -> None:
        apply_and_observe(engine, self.state, action, [self])

    def pending(self, engine: gd.Engine) -> list[gd.Action]:
        """Apply only the declared tribute heuristic and forced actions."""
        while self.state.phase != gd.Phase.RoundEnd:
            if self.state.phase == gd.Phase.MatchEnd:
                raise ValueError("open a new match before requesting a decision")
            actions = engine.legal_actions(self.state)
            if self.state.phase != gd.Phase.Play:
                self.play(engine, actions[engine.greedy(self.state)])
            elif len(actions) == 1:
                self.play(engine, actions[0])
            else:
                return actions
        return []

    def record(self) -> dict:
        # The pending public event is held outside the serialized engine state.
        if held_exchange_count(self.state):
            raise ValueError("cannot copy a simultaneous exchange before both choices are public")
        return dict(state=self.state.serialize(), match=self.stream.match_id,
                    events=tuple(a.copy() for a in self.stream.arrays()))

    @classmethod
    def restore(cls, record: dict) -> Table:
        stream = PublicStream(record["match"])
        stream.extend_tokens(*record["events"])
        return cls(gd.MatchState.deserialize(record["state"]), stream)


@dataclass(frozen=True)
class PlayRows:
    obs: np.ndarray
    cand: np.ndarray
    offsets: np.ndarray
    seat: np.ndarray
    rounds: np.ndarray


def play_rows(engine: gd.Engine, tables: list[Table], actions: list[list[gd.Action]]) -> PlayRows:
    """Actor input boundary. Every row is encoded for its own current mover."""
    obs, moves, offsets, seats, rounds = [], [], [0], [], []
    for table, legal in zip(tables, actions, strict=True):
        state = table.state
        seat = int(state.to_move)
        seats.append(seat)
        rounds.append(int(state.round_index))
        obs.append(state.observation(seat))
        moves.append(engine.encode_actions(legal, state, seat))
        offsets.append(offsets[-1] + len(legal))
    return PlayRows(np.stack(obs), np.concatenate(moves), np.asarray(offsets),
                    np.asarray(seats), np.asarray(rounds))


def decision_inputs(engine: gd.Engine, tables: list[Table], actions: list[list[gd.Action]],
                    device: torch.device | str) -> DecisionInputs:
    host = play_rows(engine, tables, actions)
    streams = StreamBatch.from_streams([t.stream for t in tables], device)
    return DecisionInputs(
        streams=streams, match_index=torch.arange(len(tables), device=device),
        prefix=streams.lengths, seat=torch.as_tensor(host.seat, device=device),
        obs=torch.as_tensor(host.obs, device=device), cand=torch.as_tensor(host.cand, device=device),
        offsets=torch.as_tensor(host.offsets, device=device),
        round_index=torch.as_tensor(host.rounds, device=device))


@torch.no_grad()
def depth_choices(engine: gd.Engine, actor: Borel3Actor, table: Table,
                  shallow: int, deep: int, *, summaries: PublicCache | None = None
                  ) -> tuple[list[gd.Action], int, int]:
    """Lock two greedy choices on one legal list before either continuation."""
    if table.state.phase != gd.Phase.Play:
        raise ValueError("compare decisions only in the play phase")
    if shallow >= deep:
        raise ValueError("deep must exceed shallow")
    legal = engine.legal_actions(table.state)
    inputs = decision_inputs(engine, [table], [legal], actor.history.bos.device)
    caches = [summaries] if summaries is not None else None
    exits = actor.exits(inputs, (shallow, deep), caches=caches)
    if summaries is not None:
        summaries.keep_summaries()
    a, b = (choose(exits[k], inputs.offsets, greedy=True)[0].item() for k in (shallow, deep))
    return legal, a, b


class Continuation:
    """One forced line. Inspect every lead, including forced plays and wind catches."""

    def __init__(self, engine: gd.Engine, root: dict, action: int, *,
                 depth: int, to_end: bool, plan_branches: bool) -> None:
        if engine.auto_pass:
            raise ValueError("a continuation requires explicit public passes")
        if depth not in DEPTHS:
            raise ValueError("invalid continuation depth")
        self.table = Table.restore(root)
        state = self.table.state
        self.observer = int(state.to_move)
        legal = engine.legal_actions(state)
        if state.phase != gd.Phase.Play or not 0 <= action < len(legal):
            raise ValueError("expected a legal play at a branch root")
        # Decide at the common root, before either move can change the cutoff.
        self.to_end = to_end
        self.need_first = (plan_branches and state.order[0] < 0
                           and (to_end or sum(len(state.hand(s)) for s in range(4)) <= ENDGAME_CARDS))
        self.leaders: list[int] = []
        self.counts: list[tuple[int, ...]] = []
        self.table.play(engine, legal[action])

    def pending(self, engine: gd.Engine) -> list[gd.Action]:
        """Advance through forced actions to the next policy query or cutoff."""
        state = self.table.state
        while state.phase != gd.Phase.RoundEnd:
            if state.top_is_open and len(self.leaders) < HORIZON:
                self.leaders.append((int(state.to_move) - self.observer) % 4)
                self.counts.append(tuple(len(state.hand((self.observer + i) % 4)) for i in range(4)))
            if (not self.to_end and len(self.leaders) == HORIZON
                    and (not self.need_first or state.order[0] >= 0)):
                break
            legal = engine.legal_actions(state)
            if len(legal) > 1:
                return legal
            self.table.play(engine, legal[0])
        return []

    def finish(self, engine: gd.Engine) -> Future:
        state = self.table.state
        first = (state.order[0] - self.observer) % 4 if self.need_first else None
        gain = None
        if state.phase == gd.Phase.RoundEnd:
            gain = team_return(engine.end_round(state).seat_return, self.observer)
            self.leaders.extend([ENDED] * (HORIZON - len(self.leaders)))
        return Future(tuple(self.leaders), tuple(self.counts), gain, first)


@torch.no_grad()
def continuation(engine: gd.Engine, actor: Borel3Actor, root: dict, action: int, *,
                 depth: int, to_end: bool, plan_branches: bool = False,
                 summaries: PublicCache | None = None) -> Future:
    """Force once and play greedily. Only completed public rounds may be reused."""
    line = Continuation(engine, root, action, depth=depth, to_end=to_end, plan_branches=plan_branches)
    table = line.table
    if summaries is not None:
        table.cache = summaries
    while legal := line.pending(engine):
        inputs = decision_inputs(engine, [table], [legal], actor.history.bos.device)
        choice, _ = actor.act(inputs, depth=depth, caches=[table.cache])
        table.play(engine, legal[int(choice[0])])
    if summaries is not None:
        summaries.keep_summaries()
    return line.finish(engine)
