"""Shared public-stream batches, actor inputs, and position encodings."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import gd
import numpy as np
import torch
from torch import Tensor

from train.public_history import TOKEN_DIM, PublicStream

if TYPE_CHECKING:
    from train.history_learner_graphs import LearnerGraphs
    from train.history_round_summary import RoundPlan

PLAY_PHASE = int(gd.Phase.Play)


def candidate_slices(starts: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return source indices and local offsets for slices starts[i]:starts[i]+counts[i]."""
    offsets = np.empty(len(counts) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    # Shift each output position back to its original row in the flat candidate list.
    src = np.repeat(starts - offsets[:-1], counts)
    src += np.arange(len(src), dtype=np.int64)
    return src, offsets


@dataclass
class StreamBatch:
    """Padded public streams of several matches on one device."""
    tokens: Tensor    # uint8 [B, T, TOKEN_DIM]
    rounds: Tensor    # int64 [B, T]
    phases: Tensor    # int64 [B, T]
    lengths: Tensor   # int64 [B]
    pos_seat: Tensor | None = None    # optional cached uint8/int64 [B, S]
    pos_round: Tensor | None = None   # optional cached uint8/int64 [B, S]
    decoder_kv: Tensor | None = None  # frozen rollout only: [layers, 2, B, heads, S, depth]
    grid_kv: tuple[Tensor, Tensor] | None = None  # frozen rollout only: ([B, S, D], [B, S, D])
    # Round-summary caches only: the streams are compact contexts [BOS, summaries,
    # current-round events] and this int64 [B] is the number of those positions each
    # decision of the stream may read (``DecisionInputs.prefix`` stays the public
    # prefix, which the observation mask hashes).
    context_prefix: Tensor | None = None

    @staticmethod
    def host_arrays(streams: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Zero-padded ``(tokens, rounds, phases, lengths)`` host arrays, in field order."""
        count = len(streams)
        longest = max((len(t) for t, _, _ in streams), default=0)
        tokens = np.zeros((count, longest, TOKEN_DIM), dtype=np.uint8)
        rounds = np.zeros((count, longest), dtype=np.int64)
        phases = np.full((count, longest), PLAY_PHASE, dtype=np.int64)
        lengths = np.zeros(count, dtype=np.int64)
        for b, (t, r, p) in enumerate(streams):
            n = len(t)
            lengths[b] = n
            if n:
                tokens[b, :n] = t
                rounds[b, :n] = r
                phases[b, :n] = p
        return tokens, rounds, phases, lengths

    @staticmethod
    def from_arrays(streams: list[tuple[np.ndarray, np.ndarray, np.ndarray]], device
                    ) -> "StreamBatch":
        from train.history_transfers import upload_arrays
        # One packed host-to-device copy on CUDA; zero-copy views on the CPU.
        return StreamBatch(*upload_arrays(StreamBatch.host_arrays(streams), device))

    @staticmethod
    def from_streams(streams: list[PublicStream], device) -> "StreamBatch":
        return StreamBatch.from_arrays([s.arrays() for s in streams], device)


@dataclass
class MatchGroup:
    """Matches of one learner length group (``length_groups``) and their decisions."""
    matches: Tensor       # int64 [m], stream indices in the StreamBatch
    rows: Tensor          # int64 [r], decision indices whose match is in this group
    local_match: Tensor   # int64 [r], each decision's position in ``matches``
    tokens: int           # public tokens to encode: the longest cited prefix
    match_rank: Tensor | None = None  # int64 [r], host-planned (see DecisionInputs)
    match_slots: int = 0


def length_groups(cited: np.ndarray, groups: int, width: int) -> list[np.ndarray]:
    """Partition matches into at most ``groups`` sets of similar encode length.

    ``cited[m]`` is the number of tokens match ``m``'s decisions read. Sorted by
    length, contiguous runs are chosen by dynamic programming to minimise the
    padded encoder work, ``sum_g n_g * T_g * (1 + T_g / (6 * width))`` (linear
    layers plus attention, in units of a width-sized token row). Returns match
    index arrays, longest group first.
    """
    order = np.argsort(-cited, kind="stable")
    ordered = cited[order].astype(np.float64) + 1.0          # + BOS
    n = len(order)
    groups = max(1, min(int(groups), n))
    unit = ordered * (1.0 + ordered / (6.0 * width))          # cost per match, group led by i
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    choice = np.zeros((groups + 1, n + 1), np.int64)
    layers = [best]
    ends = np.arange(1, n + 1)
    for g in range(1, groups + 1):
        previous, current = layers[-1], np.full(n + 1, np.inf)
        for start in range(n):
            if not np.isfinite(previous[start]):
                continue
            cost = previous[start] + (ends[start:] - start) * unit[start]
            better = cost < current[start + 1:]
            current[start + 1:][better] = cost[better]
            choice[g, start + 1:][better] = start
        layers.append(current)
    g = int(np.argmin([layer[n] for layer in layers[1:]])) + 1
    bounds, end = [], n
    while g > 0 and end > 0:
        start = int(choice[g, end])
        bounds.append((start, end))
        end, g = start, g - 1
    return [order[a:b] for a, b in reversed(bounds)]


@dataclass
class DecisionInputs:
    """Everything the actor needs for a batch of decisions.

    ``match_index[i]`` selects the stream of decision ``i`` inside the
    ``StreamBatch``; ``prefix[i]`` is how many of its tokens the decision may
    read. Candidates are ragged: ``cand[offsets[i]:offsets[i + 1]]`` are the
    full canonical candidates of decision ``i`` in engine order.
    ``match_groups`` (learner only, optional) encodes the streams in length
    groups, each only as far as its decisions read, instead of one batch
    padded to the longest stream.
    """
    streams: StreamBatch
    match_index: Tensor   # int64 [n]
    prefix: Tensor        # int64 [n]
    obs: Tensor           # uint8 or float [n, obs_dim]
    seat: Tensor          # int64 [n]
    cand: Tensor          # uint8 or float [sum_k, act_dim]
    offsets: Tensor       # int64 [n + 1]
    candidate_rows: Tensor | None = None  # optional precomputed ragged integer index
    one_decision_per_stream: bool = False  # rows match stream order; collector only
    match_groups: list[MatchGroup] | None = None
    # Optional host-planned layout of batched match attention: each decision's
    # rank among its match's decisions (in row order) and the largest per-match
    # count. The same integers the device would compute, without its sync.
    match_rank: Tensor | None = None
    match_slots: int = 0
    # int64 [n], optional 0-based round index for each decision.
    round_index: Tensor | None = None
    # Learner only: built from the same public stream and row indices before upload.
    round_plan: RoundPlan | None = None
    learner_graphs: LearnerGraphs | None = None

    @property
    def decisions(self) -> int:
        return len(self.obs)

    @property
    def counts(self) -> Tensor:
        return self.offsets[1:] - self.offsets[:-1]

    @property
    def rows(self) -> Tensor:
        if self.candidate_rows is not None:
            return self.candidate_rows
        return torch.repeat_interleave(torch.arange(self.decisions, device=self.obs.device),
                                       self.counts, output_size=len(self.cand))


def sinusoidal(length: int, width: int, device, dtype) -> Tensor:
    positions = torch.arange(length, device=device, dtype=dtype)[:, None]
    frequencies = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype)
                            * (-math.log(10000.0) / width))
    table = torch.zeros(length, width, device=device, dtype=dtype)
    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)
    return table
