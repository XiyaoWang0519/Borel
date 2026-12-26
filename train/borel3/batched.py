"""Batched public histories for one round of Borel 3 self-play or learning.

History depends on the observer and the public prefix, never on a hand,
depth or legal list. Each learner group owns a graph for one set of weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from train.borel3.attention import Layer
from train.borel3.history import PublicHistory
from train.common import precision
from train.common.inputs import sinusoidal
from train.history_transfers import upload_arrays
from train.public_history import PublicStream, TOKEN_DIM


_SUMMARY_TOKEN_BUDGET = 4096


@dataclass(frozen=True)
class RoundView:
    stream: PublicStream
    seat: int
    index: int
    start: int
    end: int

    @classmethod
    def current(cls, stream: PublicStream, seat: int, index: int, end: int) -> RoundView:
        if not 0 <= end <= stream.prefix or not 0 <= seat < 4 or index < 0:
            raise ValueError("invalid public prefix, round or seat")
        rounds = stream.rounds[:end]
        if len(rounds) and (rounds[0] < 0 or rounds[-1] > index or (np.diff(rounds) < 0).any()):
            raise ValueError("invalid public round order")
        return cls(stream, seat, index, int(np.searchsorted(rounds, index)), end)


def encode_rounds(encoder: PublicHistory, views: list[RoundView], summarize: bool) -> Tensor:
    """[views, events + BOS, layers + 1, width] or [views, 4, width].

    Causal attention excludes all trailing padding. Summary queries can see
    all real events of their own finished round, but never become keys.
    """
    lengths = np.array([v.end - v.start for v in views], dtype=np.int64)
    rounds = np.array([v.index for v in views], dtype=np.int64)
    n, size = len(views), int(lengths.max()) + 1
    tokens = np.zeros((n, size - 1, TOKEN_DIM), dtype=np.uint8)
    phases = np.zeros((n, size - 1), dtype=np.int64)
    for i, view in enumerate(views):
        part = slice(view.start, view.end)
        tokens[i, :lengths[i]] = view.stream.tokens[part]
        if view.seat:
            tokens[i, :lengths[i], :4] = np.roll(tokens[i, :lengths[i], :4], -view.seat, axis=1)
        phases[i, :lengths[i]] = view.stream.phases[part]
    if tokens[:, :, 4 + 146:4 + 154].any():
        raise ValueError("private tribute flags in public history")
    device, dtype = encoder.bos.device, encoder.bos.dtype
    t, p, r, length = upload_arrays((tokens, phases, rounds, lengths), device)
    pos = sinusoidal(max(size, int(rounds.max()) + 1), encoder.bos.size(1), device, dtype)
    marker = pos[r, None]
    x = encoder.event(t.float()) + encoder.phase(p)
    x = torch.cat((encoder.bos.expand(n, 1, -1), x), 1) + marker + pos[:size]
    ix = torch.arange(size, device=device)
    causal = not summarize and precision.current().fast_masked_attention
    allowed = None if causal else ix[None, :] <= ix[:, None]
    if not summarize:
        layers = [x]
        for layer in encoder.base:
            x = layer.public(x, x, allowed, causal=causal)
            layers.append(x)
        return torch.stack(layers, 2)

    z = encoder.summary_queries + marker
    read = (ix <= length[:, None])[:, None, None, :]
    mask = torch.cat((allowed.expand(n, 1, -1, -1), read.expand(-1, 1, z.size(1), -1)), 2)
    for layer in encoder.base[:-1]:
        combined = layer.public(torch.cat((x, z), 1), x, mask)
        x, z = combined[:, :size], combined[:, size:]
    return encoder.base[-1].public(z, x, read) + marker


def prior_rounds(encoder: PublicHistory, views: list[RoundView]) -> Tensor:
    """Padded four-vector summaries of completed rounds for each observer."""
    past = []
    for view in views:
        bounds = np.searchsorted(view.stream.rounds[:view.start], np.arange(view.index + 1))
        past.extend(RoundView(view.stream, view.seat, j, int(lo), int(hi))
                    for j, (lo, hi) in enumerate(zip(bounds, bounds[1:])))
    if not past:
        return encoder.bos.new_empty(len(views), 0, encoder.bos.size(1))
    # Bound activation storage on long matches. Rematerialize blocks only
    # when they would exceed the per-group budget, once in backward.
    block = max(1, _SUMMARY_TOKEN_BUDGET // max(v.end - v.start + 1 for v in past))
    # CUDA autograd workers need not inherit the caller's ContextVars. Enter
    # the captured mode inside the function on both passes (also in debug mode).
    mode = precision.current()

    def summarize(part: list[RoundView]) -> Tensor:
        with precision.scope(mode):
            return encode_rounds(encoder, part, True)

    results = []
    for start in range(0, len(past), block):
        part = past[start:start + block]
        if torch.is_grad_enabled() and len(past) > 2 * block:
            result = checkpoint(summarize, part, use_reentrant=False,
                                preserve_rng_state=False)
        else:
            result = encode_rounds(encoder, part, True)
        results.append(result)
    summaries = torch.cat(results).flatten(0, 1)
    return pad_sequence(summaries.split([4 * v.index for v in views]), batch_first=True)


class LearnerHistory:
    """One shared public forward, many private backwards, one public backward.

    The leaf accumulates dLoss/dHistory over all depths and chunks. Backprop
    through the original graph once, before gradient clipping and Adam.
    The shared layers also receive their ordinary private-path gradients.
    """

    def __init__(self, encoder: PublicHistory, views: list[RoundView],
                 observers: np.ndarray, prefixes: np.ndarray, *,
                 reason: tuple[Layer, ...] = ()) -> None:
        begin = np.array([v.start for v in views])
        end = np.array([v.end for v in views])
        self.observers = observers
        self.prior = np.array([4 * v.index for v in views])[observers]
        self.current = 1 + prefixes - begin[observers]
        # Rows belonging to another group have no view in this graph.
        active = observers >= 0
        if (active & ((self.current <= 0) | (prefixes > end[observers]))).any():
            raise ValueError("decision must be in its own public round")
        past = prior_rounds(encoder, views)
        live = encode_rounds(encoder, views, False)
        self.offset = past.size(1)
        self.source = torch.cat((past.unsqueeze(2).expand(-1, -1, live.size(2), -1), live), 1)
        self.projected = bool(reason)
        if reason:
            # Project each public token once per distinct layer. All reasoning
            # layers read the last public state. A repeated cycle reuses its pair.
            states = self.source.unbind(2)
            memory = [layer.kv(layer.norm(x))
                      for layer, x in zip(encoder.base, states[:-1], strict=True)]
            memory.extend(layer.kv(layer.norm(states[-1])) for layer in reason)
            self.source = torch.stack(memory, 2)
        self.leaf = self.source.detach().flatten(0, 1).requires_grad_()

    def read(self, rows: np.ndarray) -> tuple[tuple[Tensor, ...], Tensor]:
        """Gather only each decision's prefix. Padding reads its own BOS."""
        if (self.observers[rows] < 0).any():
            raise ValueError("decision outside this learner group")
        prior = self.prior[rows, None]
        length = prior + self.current[rows, None]
        positions = np.arange(int(length.max()))[None, :]
        valid = positions < length
        local = np.where(positions < prior, positions, positions - prior + self.offset)
        index = self.observers[rows, None] * self.source.size(1) + np.where(valid, local, self.offset)
        take, visible = upload_arrays((index, valid), self.leaf.device)
        batch = self.leaf.index_select(0, take.flatten()).unflatten(0, take.shape)
        return batch.unbind(2), visible

    def backward(self) -> None:
        if self.leaf.grad is None:
            raise RuntimeError("no learner gradient reached the public history")
        self.source.backward(self.leaf.grad.view_as(self.source))
