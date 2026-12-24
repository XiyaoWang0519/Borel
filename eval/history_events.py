"""Manage evaluator history listeners and match streams.

Scalar engine event helpers retain their original imports here. Batched
loops reset each slot's stream when its match generation changes.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from train.history_events import (EXCHANGE as EXCHANGE, PLAY as PLAY,
                                  PublicEvent as PublicEvent,
                                  apply_and_observe as apply_and_observe,
                                  explicit_passes as explicit_passes,
                                  held_exchange_count as held_exchange_count,
                                  resolve_forced_passes as resolve_forced_passes)
from train.public_history import PublicStream


def needs_history(policy: object) -> bool:
    return bool(getattr(policy, "needs_history", False))


def history_listeners(policies: Iterable[object]) -> list:
    """The distinct history policies of a lineup, in seat order."""
    listeners: list = []
    for policy in policies:
        if needs_history(policy) and not any(policy is seen for seen in listeners):
            listeners.append(policy)
    return listeners


class HistoryStreamStore:
    """One ``PublicStream`` per VecEnv slot, fed from ``drain_public_actions()``.

    A slot restarts a new match inside ``pending()`` with a new ``match_id``;
    the store resets that slot's stream on the first event of the new match
    and, because the first decision of a match precedes its first event,
    also when ``sync`` sees a newer ``match_id`` on a pending row.
    """

    def __init__(self, num_envs: int) -> None:
        if num_envs < 1:
            raise ValueError("a stream store needs at least one slot")
        self.streams = [PublicStream() for _ in range(num_envs)]
        self.ingested = 0

    def __len__(self) -> int:
        return len(self.streams)

    def ingest(self, events: Iterable[Any]) -> int:
        count = 0
        for event in events:
            stream = self.streams[int(event.env_id)]
            if stream.match_id != int(event.match_id):
                stream.reset(int(event.match_id))
            stream.append(event)
            count += 1
        self.ingested += count
        return count

    def sync(self, env_ids: np.ndarray, match_ids: np.ndarray) -> None:
        for env_id, match_id in zip(env_ids, match_ids):
            stream = self.streams[int(env_id)]
            if stream.match_id != int(match_id):
                stream.reset(int(match_id))

    def select_streams(self, env_ids: np.ndarray) -> tuple[list, np.ndarray]:
        """The distinct streams of ``env_ids`` and each row's index into them."""
        unique, match_index = np.unique(np.asarray(env_ids, dtype=np.int64), return_inverse=True)
        return [self.streams[int(e)] for e in unique], match_index.reshape(-1)

    def prefix(self, env_id: int) -> int:
        return self.streams[int(env_id)].prefix
