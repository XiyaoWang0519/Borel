"""Public streams, vector environments and replay of recorded decisions."""
from __future__ import annotations

import gd
import numpy as np
import torch

from train.history_model import DecisionInputs, PublicStream, StreamBatch
from train.public_history import TOKEN_DIM

PLAY = int(gd.Phase.Play)


class Snapshot:
    """One pending batch of a VecEnv plus the public streams that precede it."""

    def __init__(self, streams, batch, prefix, match_ids=None):
        self.streams = streams                          # list of arrays() tuples per env
        self.match_ids = list(match_ids or [])
        self.obs = np.array(batch.obs, dtype=np.float32, copy=True)
        self.cand = np.array(batch.cand, dtype=np.float32, copy=True)
        self.offsets = np.asarray(batch.offsets, dtype=np.int64).copy()
        self.seat = np.asarray(batch.seat, dtype=np.int64).copy()
        self.env_id = np.asarray(batch.env_id, dtype=np.int64).copy()
        self.phase = np.asarray(batch.phase, dtype=np.int64).copy()
        self.hidden = np.array(batch.hidden_counts, dtype=np.uint8, copy=True)
        self.prefix = np.asarray(prefix, dtype=np.int64)

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def inputs(self, device="cpu", streams=None, obs=None, seat=None) -> DecisionInputs:
        arrays = self.streams if streams is None else streams
        return DecisionInputs(
            streams=StreamBatch.from_arrays(arrays, device),
            match_index=torch.tensor(self.env_id, device=device),
            prefix=torch.tensor(self.prefix, device=device),
            obs=torch.tensor(self.obs if obs is None else obs, device=device),
            seat=torch.tensor(self.seat if seat is None else seat, device=device),
            cand=torch.tensor(self.cand, device=device),
            offsets=torch.tensor(self.offsets, device=device))


class Rollout:
    """Greedy self-play of a few envs with public-event logging and per-env streams.

    ``snapshots`` holds the pending batch at a few steps; ``events`` every
    drained ``PublicActionEvent``; ``step0`` is the first pending batch (all
    prefixes 0, opening leads with hundreds of candidates).
    """

    def __init__(self, num_envs=4, steps=220, seed=3, capture=(0, 9, 60, 219)):
        env = gd.VecEnv(num_envs, num_threads=1, seed=seed, log_public_actions=True)
        env.reset()
        streams = [PublicStream() for _ in range(num_envs)]
        self.events = []
        self.snapshots = {}
        self.consistency_checks = 0
        self.widest_count = 0
        self.widest = None
        pending_check = None
        for step in range(steps):
            batch = env.pending()
            drained = env.drain_public_actions()
            self.events.extend(drained)
            for event in drained:
                stream = streams[int(event.env_id)]
                if stream.match_id != int(event.match_id):
                    stream.reset(int(event.match_id))
                stream.append(event)
            held = []
            if pending_check is not None:
                # The previous step's chosen candidate must be the token at its prefix.
                # A double tribute or back-tribute is simultaneous (RULES.md 9.2):
                # the first decision stays unpublished until the second one is
                # taken, and both tokens then follow that shared prefix in
                # decision order.
                for env_id, prefix, seat, action, phase in pending_check:
                    stream = streams[env_id]
                    if phase != PLAY and stream.prefix == prefix:
                        held.append((env_id, prefix, seat, action, phase))
                        continue
                    assert stream.prefix > prefix, "no event followed a decision"
                    window = range(prefix, min(stream.prefix, prefix + (2 if phase != PLAY else 1)))
                    at = [k for k in window if int(stream.tokens[k][:4].argmax()) == seat]
                    assert len(at) == 1, "the decision is not among the tokens at its prefix"
                    token = stream.tokens[at[0]]
                    assert token[:4].sum() == 1
                    np.testing.assert_array_equal(token[4:150], action[:146])
                    self.consistency_checks += 1
            prefix = []
            for row in range(len(batch.seat)):
                stream = streams[int(batch.env_id[row])]
                if stream.match_id != int(batch.match_id[row]):
                    stream.reset(int(batch.match_id[row]))
                prefix.append(stream.prefix)
            match_ids = [s.match_id for s in streams]
            if step in capture:
                self.snapshots[step] = Snapshot([s.arrays() for s in streams], batch, prefix, match_ids)
            widest = int(np.diff(np.asarray(batch.offsets)).max())
            if widest > self.widest_count:
                self.widest_count = widest
                self.widest = Snapshot([s.arrays() for s in streams], batch, prefix, match_ids)
            choice = np.asarray(batch.greedy_choice, dtype=np.int64)
            offsets = np.asarray(batch.offsets, dtype=np.int64)
            pending_check = held + [(int(batch.env_id[r]), prefix[r], int(batch.seat[r]),
                                     np.array(batch.cand[offsets[r] + choice[r]], copy=True),
                                     int(batch.phase[r]))
                                    for r in range(len(batch.seat))]
            env.step(np.asarray(choice, dtype=np.int32))
        self.step0 = self.snapshots[min(capture)]
        self.last = self.snapshots[max(capture)]
        self.middle = self.snapshots[sorted(capture)[-2]]
        self.num_envs = num_envs

    def middle_with_later_streams(self) -> Snapshot:
        """The middle decisions read against the later streams of the same matches,
        so real tokens exist after every prefix."""
        assert self.middle.match_ids == self.last.match_ids, "a match restarted between snapshots"
        snap = Snapshot.__new__(Snapshot)
        snap.__dict__.update(self.middle.__dict__)
        snap.streams = self.last.streams
        for t_old, t_new in zip(self.middle.streams, self.last.streams):
            np.testing.assert_array_equal(t_old[0], t_new[0][:len(t_old[0])])
        return snap


def valid_token(seat=0, action_bit=7, cards_left=20) -> np.ndarray:
    token = np.zeros(TOKEN_DIM, np.uint8)
    token[seat] = 1
    token[4 + action_bit] = 1
    token[158 + cards_left] = 1
    return token


NUM_ENVS = 4
SEED = 11


def make_env(num_envs: int = NUM_ENVS, seed: int = SEED) -> gd.VecEnv:
    return gd.VecEnv(num_envs=num_envs, num_threads=1, seed=seed, log_public_actions=True,
                     log_env_limit=num_envs)


def append_history(stream, count):
    start = stream.prefix
    for i in range(start, start + count):
        stream.append_token(valid_token(i % 4, 7 + i % 90, 27 - i % 28), i // 17, i % 4)


def append_events(stream, count, offset=0):
    for i in range(count):
        stream.append_token(valid_token((i+offset) % 4, 7+(i+offset) % 90, 27-i % 28),
                            (i+offset) // 17, (i+offset) % 4)
