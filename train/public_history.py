"""Public event tokens and per-match streams, independent of models and the engine.

Only public action encodings, seat, remaining card count, round index and phase
enter this schema. The forced flag and private tribute structure are excluded.
Arrays stay read-only and retain their contents across append, growth and reset.
"""
from __future__ import annotations

from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np

TOKEN_DIM = 4 + 154 + 28
TOKEN_SCHEMA_VERSION = 1      # 186 public dims + round index + phase; no forced bit


def public_token(event: object) -> np.ndarray:
    token = np.zeros(TOKEN_DIM, dtype=np.uint8)
    token[int(event.seat)] = 1
    token[4:158] = event.encoded_action
    # Tribute structure is private, even if an older engine emits those flags.
    token[4 + 146:4 + 154] = 0
    token[158 + int(event.cards_left)] = 1
    return token


class PublicStream:
    """Raw public events of one match for one environment, in order.

    ``append`` takes a ``gd.PublicActionEvent`` (or anything with ``seat``,
    ``encoded_action``, ``cards_left``, ``round_index`` and ``phase``).
    ``reset`` starts a new match. ``prefix`` is the number of tokens a
    decision taken now may read. Streams never store observations,
    candidates, hidden counts or the forced flag.

    Events live in contiguous growable arrays, so ``arrays()`` and the
    ``tokens``/``rounds``/``phases`` properties are O(1) read-only views of
    the first ``prefix`` events. A view never changes: appends write past
    every earlier view's end, growth copies into a new buffer, and ``reset``
    starts new buffers instead of overwriting the old ones.
    """

    __slots__ = ("_tokens", "_rounds", "_phases", "_length", "match_id", "generation")
    _INITIAL_CAPACITY = 64

    def __init__(self, match_id: int = -1) -> None:
        self._new_buffers(0)
        self.match_id = int(match_id)
        self.generation = 0

    def _new_buffers(self, capacity: int) -> None:
        self._tokens = np.zeros((capacity, TOKEN_DIM), dtype=np.uint8)
        self._rounds = np.zeros(capacity, dtype=np.int64)
        self._phases = np.zeros(capacity, dtype=np.int64)
        self._length = 0

    def reset(self, match_id: int = -1) -> None:
        self.generation += 1
        self._new_buffers(0)
        self.match_id = int(match_id)

    def append(self, event: Any) -> None:
        self.append_token(public_token(event), int(event.round_index), int(event.phase))

    def _reserve(self, length: int) -> None:
        if length <= len(self._rounds):
            return
        n = self._length
        capacity = max(self._INITIAL_CAPACITY, 2 * len(self._rounds), length)
        tokens, rounds, phases = self._tokens, self._rounds, self._phases
        self._new_buffers(capacity)
        self._tokens[:n] = tokens[:n]
        self._rounds[:n] = rounds[:n]
        self._phases[:n] = phases[:n]
        self._length = n

    def append_token(self, token: np.ndarray, round_index: int, phase: int) -> None:
        token = np.asarray(token, dtype=np.uint8)
        if token.shape != (TOKEN_DIM,):
            raise ValueError(f"public token must have {TOKEN_DIM} entries")
        if token[:4].sum() != 1 or token[158:].sum() != 1:
            raise ValueError("public token needs exactly one seat and one cards-left bit")
        if token[4 + 146:4 + 154].any():
            raise ValueError("private tribute flags must not enter the public stream")
        if round_index < 0 or phase < 0:
            raise ValueError("round index and phase must not be negative")
        n = self._length
        self._reserve(n + 1)
        self._tokens[n] = token
        self._rounds[n] = int(round_index)
        self._phases[n] = int(phase)
        self._length = n + 1

    @staticmethod
    def _validated_batch(tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate public arrays once before distributing them among streams."""
        tokens = np.asarray(tokens, dtype=np.uint8)
        rounds = np.asarray(rounds, dtype=np.int64)
        phases = np.asarray(phases, dtype=np.int64)
        if tokens.ndim != 2 or tokens.shape[1] != TOKEN_DIM:
            raise ValueError(f"public tokens must have shape [events, {TOKEN_DIM}]")
        if rounds.shape != (len(tokens),) or phases.shape != (len(tokens),):
            raise ValueError("rounds and phases need one entry per public token")
        if ((tokens[:, :4].sum(1) != 1).any()
                or (tokens[:, 158:].sum(1) != 1).any()):
            raise ValueError("public token needs exactly one seat and one cards-left bit")
        if tokens[:, 4 + 146:4 + 154].any():
            raise ValueError("private tribute flags must not enter the public stream")
        if (rounds < 0).any() or (phases < 0).any():
            raise ValueError("round index and phase must not be negative")
        return tokens, rounds, phases

    def _extend_validated(self, tokens: np.ndarray, rounds: np.ndarray,
                          phases: np.ndarray) -> None:
        """Append a slice of arrays already checked by ``_validated_batch``."""
        if not len(tokens):
            return
        start, end = self._length, self._length + len(tokens)
        self._reserve(end)
        self._tokens[start:end] = tokens
        self._rounds[start:end] = rounds
        self._phases[start:end] = phases
        self._length = end

    def extend_tokens(self, tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray) -> None:
        """Append public token arrays, preserving old views and owning the new data."""
        self._extend_validated(*self._validated_batch(tokens, rounds, phases))

    @staticmethod
    def _view(array: np.ndarray, length: int) -> np.ndarray:
        view = array[:length]
        view.flags.writeable = False
        return view

    @property
    def tokens(self) -> np.ndarray:
        """uint8 ``[prefix, TOKEN_DIM]``, read-only."""
        return self._view(self._tokens, self._length)

    @property
    def rounds(self) -> np.ndarray:
        """int64 ``[prefix]``, read-only."""
        return self._view(self._rounds, self._length)

    @property
    def phases(self) -> np.ndarray:
        """int64 ``[prefix]``, read-only."""
        return self._view(self._phases, self._length)

    @property
    def prefix(self) -> int:
        return self._length

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.tokens, self.rounds, self.phases


class PublicAppend(NamedTuple):
    tokens: np.ndarray
    rounds: np.ndarray
    phases: np.ndarray

    def positions(
        self, starts: Sequence[int] | np.ndarray, counts: Sequence[int] | np.ndarray,
        limit: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Seat and round for dense appends. BOS and padding stay zero."""
        seat = np.zeros(self.rounds.shape, np.uint8)
        round_index = np.zeros_like(seat)
        if limit is not None:
            columns = np.arange(self.rounds.shape[1])[None, :]
            visible = (columns < np.asarray(counts)[:, None]) & (columns + np.asarray(starts)[:, None] > 0)
            batch, slot = np.nonzero(visible)
            seat[batch, slot], round_index[batch, slot] = compute_stream_pos_arrays(
                self.tokens[batch, slot, :4], self.rounds[batch, slot], limit)
        return seat, round_index


def append_events(
    streams: Iterable[PublicStream], starts: Sequence[int] | np.ndarray,
    counts: Sequence[int] | np.ndarray, width: int, *,
    padded_rows: int | None = None, row_index: np.ndarray | None = None,
) -> PublicAppend:
    """Copy only the new public prefix, optionally placed in padded policy slots.

    Cache lengths count the initial BOS, stream lengths count only game events.
    """
    rows = len(starts) if padded_rows is None else padded_rows
    tokens = np.zeros((rows, width, TOKEN_DIM), np.uint8)
    rounds = np.zeros((rows, width), np.int64)
    phases = np.zeros_like(rounds)
    for i, (stream, start, count) in enumerate(zip(streams, starts, counts, strict=True)):
        start = int(start)
        offset = int(start == 0)
        if count <= offset:
            continue
        row = i if row_index is None else row_index[i]
        first = max(start - 1, 0)
        last = first + int(count) - offset
        tokens[row, offset:count] = stream.tokens[first:last]
        rounds[row, offset:count] = stream.rounds[first:last]
        phases[row, offset:count] = stream.phases[first:last]
    return PublicAppend(tokens, rounds, phases)


def compute_stream_pos_arrays(
    tokens: np.ndarray,
    rounds: np.ndarray,
    max_rounds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos_seat_events, pos_round_events)`` as ``uint8 [K]`` arrays.

    Values are 1-based (``1..4`` for seat, ``1..max_rounds`` for round) so ``0``
    remains reserved for BOS and padding. ``max_rounds`` is the clip bound: a
    round-summary actor passes ``POS_ROUND_LIMIT`` to keep the true round.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    tokens_arr = np.asarray(tokens)
    rounds_arr = np.asarray(rounds)
    if len(tokens_arr) != len(rounds_arr):
        raise ValueError("tokens and rounds must have the same length")
    if len(tokens_arr) == 0:
        empty = np.zeros(0, dtype=np.uint8)
        return empty, empty.copy()
    pos_seat = (tokens_arr[:, :4].argmax(axis=1) + 1).astype(np.uint8)
    pos_round = (np.clip(rounds_arr, 0, max_rounds - 1) + 1).astype(np.uint8)
    return pos_seat, pos_round
