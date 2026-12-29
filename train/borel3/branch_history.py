"""Append-only public histories owned by a single batch of frozen continuations."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from train.borel3.batched import RoundView, encode_rounds
from train.borel3.history import PublicHistory
from train.common.inputs import sinusoidal
from train.history_transfers import upload_arrays
from train.public_history import PublicStream, TOKEN_DIM


class BranchHistory:
    """One public stream per forced line and one prefix per observing seat."""

    def __init__(self, streams: list[PublicStream]) -> None:
        self.base = {(s, s.generation): 4 * i for i, s in enumerate(streams)}
        if len(self.base) != len(streams):
            raise ValueError("each continuation must own its stream")
        self.length = np.zeros(4 * len(streams), np.int64)
        self.states = None

    def read(self, encoder: PublicHistory, views: list[RoundView]) -> Tensor:
        # Each entry includes the BOS. Positions beyond a row's valid prefix
        # are padding, never visible to an actual event or an actor query.
        slots = np.array([self.base[v.stream, v.stream.generation] + v.seat for v in views])
        ends = np.array([1 + v.end - v.start for v in views])
        starts = self.length[slots]
        new = ends - starts
        if torch.is_grad_enabled() or (new <= 0).any():
            raise ValueError("frozen append-only public streams required")
        size, count = int(ends.max()), int(new.max())
        span = int(starts.max()) + count
        if self.states is None or self.states.size(1) < size:
            capacity = (size + 63) // 64 * 64
            larger = encoder.bos.new_zeros(len(self.length), capacity, len(encoder.base) + 1,
                                            encoder.bos.size(1))
            if self.states is not None:
                larger[:, :self.states.size(1)] = self.states
            self.states = larger
        self.length[slots] = ends
        if not starts.any():
            live = encode_rounds(encoder, views, False)
            self.states[torch.as_tensor(slots, device=live.device), :size] = live
            return live
        tokens = np.zeros((len(views), count, TOKEN_DIM), np.uint8)
        phases = np.zeros((len(views), count), np.int64)
        for i, view in enumerate(views):
            source = slice(view.start + max(0, starts[i] - 1), view.end)
            target = slice(int(starts[i] == 0), new[i])
            tokens[i, target] = view.stream.tokens[source]
            if view.seat:
                tokens[i, target, :4] = np.roll(tokens[i, target, :4], -view.seat, axis=1)
            phases[i, target] = view.stream.phases[source]
        if tokens[:, :, 4 + 146:4 + 154].any():
            raise ValueError("private tribute flags in public history")
        rounds = np.array([v.index for v in views])
        rows = starts[:, None] + np.arange(count)
        # A long first query can share a batch with an observer appending one
        # event. Pack writes so padding never extends an existing prefix.
        used = rows < ends[:, None]
        src = np.flatnonzero(used)
        dst = (slots[:, None] * self.states.size(1) + rows)[used]
        t, p, r, pos, owners, take, write = upload_arrays(
            (tokens, phases, rounds, rows, slots, src, dst), encoder.bos.device)
        marker = sinusoidal(max(span, int(rounds.max()) + 1), encoder.bos.size(1),
                            encoder.bos.device, encoder.bos.dtype)
        x = encoder.event(t.float()) + encoder.phase(p)
        x = torch.where(pos[..., None] == 0, encoder.bos, x) + marker[r, None] + marker[pos]
        allowed = torch.arange(size, device=pos.device) <= pos[:, None, :, None]
        layers = []
        flat = self.states.flatten(0, 1)
        for i in range(len(encoder.base) + 1):
            flat[:, i].index_copy_(0, write, x.flatten(0, 1).index_select(0, take))
            live = self.states[:, :size, i].index_select(0, owners)
            layers.append(live)
            if i < len(encoder.base):
                x = encoder.base[i].public(x, live, allowed)
        return torch.stack(layers, 2)
