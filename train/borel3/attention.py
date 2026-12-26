"""Shared pre-norm layers and exact blockwise attention over a ragged move list."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from train.common import precision
from train.history_attention import masked_sdpa


def split_heads(x: Tensor, heads: int) -> Tensor:
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


@dataclass(frozen=True)
class Candidates:
    # Each block has a flat row index and a mask. Padding never enters a
    # denominator. Reuse these indices for every read in this decision.
    blocks: list[tuple[Tensor, Tensor]]
    counts: Tensor
    total: int
    flat: Tensor | None = None  # valid positions in a single padded block

    def subset(self, rows: Tensor, longest: int) -> Candidates:
        """Attention only. Keep indices into the original flat move bank."""
        blocks = []
        for indices, valid in self.blocks:
            if longest <= 0:
                break
            blocks.append((indices[:, :longest].index_select(0, rows),
                           valid[:, :longest].index_select(0, rows)))
            longest -= indices.size(1)
        return Candidates(blocks, self.counts.index_select(0, rows), self.total)

    @classmethod
    def packed(cls, offsets: Tensor, rows: Tensor, longest: int) -> Candidates:
        """Host-planned complete action lists. Keep extreme tails blockwise."""
        if longest * (len(offsets) - 1) > (4096 if torch.is_grad_enabled() else 16384):
            return cls.layout(offsets, len(rows), 512)
        col = torch.arange(longest, device=offsets.device)
        counts = offsets.diff()
        valid = col < counts[:, None]
        indices = (offsets[:-1, None] + col).masked_fill(~valid, 0)
        flat = rows * longest + torch.arange(len(rows), device=rows.device) - offsets[rows]
        return cls([(indices, valid)], counts, len(rows), flat)

    @classmethod
    def layout(cls, offsets: Tensor, total: int, block_size: int) -> Candidates:
        counts = offsets.diff()
        if (block_size < 1 or int(offsets[0]) != 0 or int(offsets[-1]) != total
                or not len(counts) or int(counts.min()) <= 0):
            raise ValueError("need at least one legal candidate per decision")
        length = int(counts.max())
        blocks = []
        for start in range(0, length, block_size):
            col = torch.arange(start, min(start + block_size, length), device=offsets.device)
            valid = col < counts[:, None]
            indices = (offsets[:-1, None] + col).masked_fill(~valid, 0)
            blocks.append((indices, valid))
        return cls(blocks, counts, total)


@dataclass(frozen=True)
class DenseAttention:
    """Move vectors and per-head bias shared across layers of a learner chunk."""
    moves: Tensor
    bias: Tensor

    @classmethod
    def prepare(cls, x: Tensor, visible: Tensor, moves: Tensor, layout: Candidates,
                heads: int, balance: bool) -> DenseAttention:
        indices, valid = layout.blocks[0]
        board = x.new_full(x.shape[:2], -math.log(x.size(1)) if balance else 0.)
        past = -visible.sum(1, keepdim=True).float().log() if balance else x.new_zeros(len(x), 1)
        weight = -layout.counts[:, None].float().log() if balance else x.new_zeros(len(x), 1)
        mask = torch.cat((board, past.expand_as(visible).masked_fill(~visible, -torch.inf),
                          weight.expand_as(valid).masked_fill(~valid, -torch.inf)), 1)
        return cls(moves[indices], mask.repeat_interleave(heads, 0)[:, None])

    def attend(self, q: Tensor, board: Tensor, history: Tensor) -> Tensor:
        # Every query has at least the whole board. Use explicit math, avoiding
        # masked efficient SDPA backward and its device-dependent dispatch.
        n, heads, slots, width = q.shape
        kv = torch.cat((board, history, self.moves), 1).view(n, -1, 2, heads, width)
        k, v = kv.permute(2, 0, 3, 1, 4).contiguous().view(2, n * heads, -1, width)
        scores = torch.baddbmm(self.bias, q.flatten(0, 1), k.transpose(1, 2), alpha=width ** -0.5)
        return torch.bmm(scores.softmax(-1), v).view(n, heads, slots, width)


def _merge(q: Tensor, k: Tensor, v: Tensor, bias: Tensor, high: Tensor,
           mass: Tensor, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # The first block contains all board positions, so even an empty candidate
    # tail for one row cannot cause -inf - (-inf).
    scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5) + bias
    peak = torch.maximum(high, scores.detach().amax(-1, keepdim=True))
    scale = (high - peak).exp()
    weights = (scores - peak).exp()
    return peak, mass * scale + weights.sum(-1, keepdim=True), value * scale + weights @ v


class Layer(nn.Module):
    """The same parameters process events, summary queries and private slots."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Linear(4 * width, width))

    def _finish(self, x: Tensor, answer: Tensor) -> Tensor:
        x = x + self.out(answer.transpose(1, 2).flatten(2))
        return x + self.ff(x)

    def public(self, queries: Tensor, events: Tensor, allowed: Tensor | None = None,
               *, causal: bool = False) -> Tensor:
        """Queries read only same-round public rows, never summary or private rows."""
        q = split_heads(self.query(self.norm(queries)), self.heads)
        k, v = self.kv(self.norm(events)).chunk(2, -1)
        k, v = split_heads(k, self.heads), split_heads(v, self.heads)
        if allowed is None:
            answer = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        else:
            answer = masked_sdpa(q, k, v, attn_mask=allowed)
        return self._finish(queries, answer)

    def private(self, x: Tensor, history: Tensor, visible: Tensor, moves: Tensor,
                layout: Candidates, balance: bool, *, projected: bool = False,
                dense: DenseAttention | None = None, mode: precision.Precision | None = None) -> Tensor:
        state = self.norm(x)
        q = split_heads(self.query(state), self.heads)
        if dense is not None:
            return self._finish(x, dense.attend(q, self.kv(state), history))
        if projected:
            memory = torch.cat((self.kv(state), history), dim=1)
        else:
            memory = self.kv(self.norm(torch.cat((x, history), dim=1)))
        mode = precision.current() if mode is None else mode
        if (mode.fast_masked_attention and layout.flat is None
                and q.is_cuda and q.size(-1) <= 128):
            from train.common.masked_attention import ragged
            # Subsets keep original flat offsets, even after early exits.
            starts = layout.blocks[0][0][:, 0]
            answer = ragged(q, memory, moves, visible, starts, layout.counts, balance, mode.amp_bf16)
            return self._finish(x, answer)
        board = x.new_zeros(x.shape[:2])
        past = x.new_zeros(visible.shape)
        candidates = x.new_zeros(len(x), 1)
        if balance:
            board = board - math.log(x.size(1))
            past = past - visible.sum(1, keepdim=True).float().log()
            candidates = -layout.counts[:, None].float().log()
        bias = torch.cat((board, past.masked_fill(~visible, -torch.inf)), dim=1)

        def heads(kv: Tensor) -> tuple[Tensor, Tensor]:
            k, v = kv.chunk(2, -1)
            return split_heads(k, self.heads), split_heads(v, self.heads)

        if len(layout.blocks) == 1:
            indices, valid = layout.blocks[0]
            k, v = heads(torch.cat((memory, moves[indices]), dim=1))
            mask = torch.cat((bias, candidates.expand_as(valid).masked_fill(~valid, -torch.inf)), 1)
            return self._finish(x, masked_sdpa(q, k, v, attn_mask=mask[:, None, None, :]))

        high = q.new_full((*q.shape[:-1], 1), -torch.inf)
        high, mass, value = _merge(q, *heads(memory), bias[:, None, None, :], high,
                                   torch.zeros_like(high), torch.zeros_like(q))
        for indices, valid in layout.blocks:
            mask = candidates.expand_as(valid).masked_fill(~valid, -torch.inf)
            args = (q, *heads(moves[indices]), mask[:, None, None, :], high, mass, value)
            if torch.is_grad_enabled():
                # Recompute block scores during backward instead of retaining
                # every [batch, heads, slots, block] softmax activation.
                high, mass, value = checkpoint(_merge, *args, use_reentrant=False,
                                               preserve_rng_state=False)
            else:
                high, mass, value = _merge(*args)
        return self._finish(x, value / mass)


class Readout(nn.Module):
    """Each move reads all positions, independently of the other queries."""

    def __init__(self, width: int, move_width: int, pooled: bool) -> None:
        super().__init__()
        self.pooled = pooled
        if pooled:
            self.answer = nn.Linear(width, move_width)
        else:
            self.query = nn.Linear(move_width, move_width)
            self.kv = nn.Linear(width, 2 * move_width)
        self.combine = nn.Sequential(nn.Linear(2 * move_width, move_width), nn.GELU())
        self.score = nn.Linear(move_width, 1)

    def forward(self, x: Tensor, moves: Tensor, layout: Candidates,
                rows: Tensor | None = None) -> Tensor:
        if self.pooled:
            answer = self.answer(x.mean(1)).repeat_interleave(
                layout.counts, dim=0, output_size=layout.total)
        else:
            q = self.query(moves)
            k, v = self.kv(x).chunk(2, -1)
            k, v = split_heads(k, 4), split_heads(v, 4)
            pieces, order = [], []
            for indices, valid in layout.blocks:
                block = F.scaled_dot_product_attention(split_heads(q[indices], 4), k, v)
                if layout.flat is not None:
                    answer = block.transpose(1, 2).reshape(-1, moves.size(-1)).index_select(
                        0, layout.flat)
                    return self.combine(torch.cat((moves, answer), -1))
                if torch.compiler.is_compiling():
                    pieces.append(block.transpose(1, 2).flatten(2))
                    continue
                pieces.append(block.transpose(1, 2).flatten(2)[valid])
                order.append(indices[valid])
            if torch.compiler.is_compiling():
                # Boolean indexing would produce a data-dependent dimension.
                starts = layout.counts.cumsum(0) - layout.counts
                cols = torch.arange(len(moves), device=moves.device) - starts[rows]
                answer = torch.cat(pieces, 1)[rows, cols]
                return self.combine(torch.cat((moves, answer), -1))
            answer = torch.cat(pieces)
            if len(pieces) > 1:
                answer = torch.empty_like(answer).index_copy(0, torch.cat(order), answer)
        return self.combine(torch.cat((moves, answer), -1))
