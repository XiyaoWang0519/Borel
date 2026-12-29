"""Deterministic house fixtures. Public play comes from the built-in greedy evaluator."""

from __future__ import annotations

import gd

from eval.history_policy import apply_and_observe, resolve_forced_passes
from train.public_history import PublicStream


class Record:
    def __init__(self, seed: int) -> None:
        self.stream = PublicStream(seed)

    def observe(self, event: object) -> None:
        self.stream.append(event)


def fixture(index: int):
    """One independent match per index, with a fixed target round and retry stride."""
    target = index % 4
    for attempt in range(100):
        seed = 3294200000 + index + (48 * attempt if index >= 0 else -48 * attempt)
        engine, state, record = gd.Engine(), gd.MatchState(), Record(seed)
        engine.auto_pass = False
        engine.new_match(state, seed)
        for _ in range(2000):
            if state.phase == gd.Phase.RoundEnd:
                engine.end_round(state)
                if state.winner >= 0 or state.round_index > target:
                    break
                engine.begin_round(state)
            resolve_forced_passes(engine, state, [record])
            if state.phase == gd.Phase.RoundEnd:
                continue
            actions = engine.legal_actions(state)
            if state.round_index == target and state.phase == gd.Phase.Play and len(actions) >= 3:
                left = [len(state.hand(s)) for s in range(4) if s != state.to_move]
                if sum(left) <= 12 and sum(n > 0 for n in left) >= 2:
                    return engine, state, record.stream, seed, attempt
            apply_and_observe(engine, state, actions[engine.greedy(state)], [record])
        else:
            raise RuntimeError("fixture exceeded 2000 actions")
    raise RuntimeError(f"no position for index {index}")
