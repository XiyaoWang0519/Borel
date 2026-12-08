"""Public opponent-response targets for the candidate-conditioned T7 ablation.

For an executed learner action, predict the first opposing-seat Play event
after that action, before the observer acts again or the round ends. Partner
events may intervene. Class 0 is no response within that horizon; the other
22 classes are (relative seat 1 or 3, one of the 11 public Play action types).
An engine-resolved pass is just Pass. No forced flag, other-seat hand or
legal list is read. Future public events supply labels, never actor inputs.
Only completed rounds can supply the no-response label.
"""
from __future__ import annotations

import numpy as np

import gd

EXCHANGE_PHASES = (int(gd.Phase.Tribute), int(gd.Phase.BackTribute))
PLAY_ACTION_TYPES = 11   # encoder.h: Pass .. JokerBomb; excludes exchanges
RESPONSE_CLASSES = 1 + 2 * PLAY_ACTION_TYPES
RESPONSE_SCHEMA = "first_opponent_before_observer_or_round_end_v1"


def _require_play_rows(buffer, rows: np.ndarray, name: str) -> None:
    """Response and lead targets exist for executed Play actions only. A
    simultaneous exchange row's prefix need not hold its own event (the
    teammate's may come first), so exchange rows must be filtered out first."""
    if len(rows) and np.isin(buffer.compact()["phase"][rows], EXCHANGE_PHASES).any():
        raise ValueError(f"{name} labels are defined for Play rows only; "
                         "filter Tribute/BackTribute rows before labelling")


def opponent_response_labels(buffer, store, rows: np.ndarray,
                             round_streams: bool = False) -> np.ndarray:
    """One target for each row's executed action; never label unchosen actions.

    ``round_streams``: rows of the planted-habit ROUND view cite their round's
    own stream (``RoundEventStore.round_stream``); the labels are the same
    events, since a response never crosses the round boundary.
    """
    rows = np.asarray(rows, np.int64)
    _require_play_rows(buffer, rows, "response")
    if len(rows) < 8:
        return _scalar_opponent_response_labels(buffer, store, rows, round_streams)
    data = buffer.compact()
    labels = np.zeros(len(rows), np.int64)
    if any(not buffer.trajectories[trajectory].complete
           for trajectory in np.unique(data["traj"][rows]).tolist()):
        raise ValueError("response labels require a completed round")
    # Group rows only for this call: streams and buffers may grow, reset or be
    # compacted between minibatches, so no target or prefix cache is retained.
    fields = ("env", "match", "round") if round_streams else ("env", "match")
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, key in enumerate(zip(*(data[field][rows].tolist() for field in fields))):
        groups.setdefault(key, []).append(index)
    for key, positions in groups.items():
        if len(positions) < 8:
            labels[positions] = _scalar_opponent_response_labels(
                buffer, store, rows[positions], round_streams)
            continue
        stream = store.round_stream(*key) if round_streams else store.stream(*key)
        labels[positions] = _stream_labels(data, rows[positions], stream)
    return labels


def _scalar_opponent_response_labels(buffer, store, rows: np.ndarray,
                                     round_streams: bool = False) -> np.ndarray:
    """Original scan for small groups where vector setup would cost more."""
    data = buffer.compact()
    labels = np.zeros(len(rows), np.int64)
    for index, row in enumerate(np.asarray(rows, np.int64).tolist()):
        if not buffer.trajectories[int(data["traj"][row])].complete:
            raise ValueError("response labels require a completed round")
        stream = (store.round_stream(int(data["env"][row]), int(data["match"][row]),
                                     int(data["round"][row])) if round_streams else
                  store.stream(int(data["env"][row]), int(data["match"][row])))
        tokens, rounds, phases = stream.arrays()
        prefix, seat, rnd = (int(data[k][row]) for k in ("prefix", "seat", "round"))
        if prefix >= stream.prefix:
            raise ValueError("executed action missing from public history")
        own = tokens[prefix]
        chosen = data["cand"][int(data["cand_start"][row] + data["chosen"][row])]
        if (rounds[prefix] != rnd or phases[prefix] != int(data["phase"][row])
                or own[:4].sum() != 1 or int(own[:4].argmax()) != seat
                or not np.array_equal(own[4:150], chosen[:146])):
            raise ValueError("stored action does not match the public event at its prefix")
        for j in range(prefix + 1, stream.prefix):
            if rounds[j] != rnd:
                break
            if phases[j] != int(data["phase"][row]):
                raise ValueError("exchange inside a completed Play round")
            token = tokens[j]
            relative_seat = (int(token[:4].argmax()) - seat) % 4
            if relative_seat == 0:
                break
            if relative_seat == 2:
                continue
            action_type = token[4 + 108:4 + 121]
            if action_type.sum() != 1 or int(action_type.argmax()) >= PLAY_ACTION_TYPES:
                raise ValueError("invalid public Play action type")
            labels[index] = (1 + (relative_seat == 3) * PLAY_ACTION_TYPES
                             + int(action_type.argmax()))
            break
    return labels


def _stream_labels(data, rows: np.ndarray, stream) -> np.ndarray:
    """Advance all requested horizons together, without scanning old history."""
    tokens, rounds, phases = stream.arrays()
    prefix, seat, rnd, phase = (data[field][rows] for field in ("prefix", "seat", "round", "phase"))
    if (prefix >= stream.prefix).any():
        raise ValueError("executed action missing from public history")
    own = tokens[prefix]
    chosen = data["cand"][data["cand_start"][rows] + data["chosen"][rows], :146]
    if ((rounds[prefix] != rnd).any() or (phases[prefix] != phase).any()
            or (own[:, :4].sum(axis=1) != 1).any()
            or (own[:, :4].argmax(axis=1) != seat).any()
            or not np.array_equal(own[:, 4:150], chosen)):
        raise ValueError("stored action does not match the public event at its prefix")
    labels = np.zeros(len(rows), np.int64)
    cursor = prefix + 1
    active = np.arange(len(rows))
    while len(active):
        active = active[cursor[active] < stream.prefix]
        active = active[rounds[cursor[active]] == rnd[active]]
        if (phases[cursor[active]] != phase[active]).any():
            raise ValueError("exchange inside a completed Play round")
        relative = (tokens[cursor[active], :4].argmax(axis=1) - seat[active]) % 4
        opposing = (relative == 1) | (relative == 3)
        responding = active[opposing]
        action_type = tokens[cursor[responding], 4 + 108:4 + 121]
        kinds = action_type.argmax(axis=1)
        if (action_type.sum(axis=1) != 1).any() or (kinds >= PLAY_ACTION_TYPES).any():
            raise ValueError("invalid public Play action type")
        labels[responding] = 1 + (relative[opposing] == 3) * PLAY_ACTION_TYPES + kinds
        active = active[relative == 2]
        cursor[active] += 1
    return labels


# ---- next trick leader ("lead" auxiliary head, train/history_aux.py) ---------
#
# For an executed learner Play action, the relative seat (0 self, 1 next seat,
# 2 partner, 3 previous seat) that leads the NEXT trick of the same round, or
# LEAD_ROUND_END when the round ends before another trick opens. Unlike the
# response target above, the horizon runs to the end of the current trick and
# partner events count. Labels come from future public events only.
LEAD_ROUND_END = 4
LEAD_CLASSES = 5
LEAD_SCHEMA = "next_trick_leader_or_round_end_v1"
_TYPE = slice(4 + 108, 4 + 121)


def trick_leads(tokens: np.ndarray, rounds: np.ndarray, phases: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """``(lead, seat)`` per public event: whether it opens a trick, and its seat.

    Read from the public stream alone. Play events are the tokens with one of
    the 11 Play action types (tribute exchanges carry the other two), so the
    engine's phase numbering is not needed. A Play event opens a trick when it
    is not a pass and either no earlier non-pass exists in its round, or its seat
    made the round's last non-pass (everyone else passed), or its seat has
    already passed since that non-pass (the holder went out and the lead moved
    on). Between a trick's top play and the next lead each other seat passes
    at most once, so three events back is far enough.
    """
    count = len(rounds)
    seat = tokens[:count, :4].argmax(axis=1)
    kinds = tokens[:count, _TYPE]
    if (kinds.sum(axis=1) != 1).any():
        raise ValueError("invalid public action type")
    play = kinds.argmax(axis=1) < PLAY_ACTION_TYPES
    nonpass = play & (kinds[:, 0] == 0)
    index = np.arange(count)
    last = np.maximum.accumulate(np.where(nonpass, index, -1))
    before = np.concatenate(([-1], last[:-1]))        # last non-pass strictly earlier
    same_round = (before >= 0) & (rounds[np.maximum(before, 0)] == rounds[:count])
    lead = nonpass & (~same_round | (seat[np.maximum(before, 0)] == seat))
    for back in (1, 2, 3):
        earlier = index - back
        lead |= nonpass & same_round & (earlier > before) & (seat[np.maximum(earlier, 0)] == seat)
    return lead, seat


def next_leader_labels(buffer, store, rows: np.ndarray,
                       round_streams: bool = False) -> np.ndarray:
    """One ``LEAD_CLASSES`` target for each row's executed action (see above).

    Same row checks as ``opponent_response_labels``: the round must be complete
    and the public event at the row's prefix must be the stored action.
    """
    rows = np.asarray(rows, np.int64)
    _require_play_rows(buffer, rows, "lead")
    data = buffer.compact()
    labels = np.full(len(rows), LEAD_ROUND_END, np.int64)
    if any(not buffer.trajectories[trajectory].complete
           for trajectory in np.unique(data["traj"][rows]).tolist()):
        raise ValueError("lead labels require a completed round")
    fields = ("env", "match", "round") if round_streams else ("env", "match")
    groups: dict[tuple[int, ...], list[int]] = {}
    for position, key in enumerate(zip(*(data[field][rows].tolist() for field in fields))):
        groups.setdefault(key, []).append(position)
    for key, positions in groups.items():
        stream = store.round_stream(*key) if round_streams else store.stream(*key)
        tokens, rounds, phases = stream.arrays()
        group = rows[positions]
        prefix, seat, rnd, phase = (data[field][group]
                                    for field in ("prefix", "seat", "round", "phase"))
        if (prefix >= stream.prefix).any():
            raise ValueError("executed action missing from public history")
        own = tokens[prefix]
        chosen = data["cand"][data["cand_start"][group] + data["chosen"][group], :146]
        if ((rounds[prefix] != rnd).any() or (phases[prefix] != phase).any()
                or (own[:, _TYPE].argmax(axis=1) >= PLAY_ACTION_TYPES).any()
                or (own[:, :4].sum(axis=1) != 1).any()
                or (own[:, :4].argmax(axis=1) != seat).any()
                or not np.array_equal(own[:, 4:150], chosen)):
            raise ValueError("stored action does not match the public event at its prefix")
        lead, seats = trick_leads(tokens, rounds, phases)
        count = len(lead)
        # following[j]: the first lead strictly after event j, ``count`` if none.
        at_or_after = np.minimum.accumulate(np.where(lead, np.arange(count), count)[::-1])[::-1]
        following = np.concatenate((at_or_after[1:], [count]))[prefix]
        found = following < count
        target = np.minimum(following, count - 1)
        found &= rounds[target] == rnd
        labels[positions] = np.where(found, (seats[target] - seat) % 4, LEAD_ROUND_END)
    return labels
