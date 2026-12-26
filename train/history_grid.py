"""Borel 2 private belief grid. No decision-local tensor survives the forward call."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from train.history_policy_config import HistoryPolicyConfig


@dataclass(frozen=True)
class GridContext:
    slots: Tensor  # [N, 68, D], player-major cells, players, free slots
    keys: Tensor  # [Ctx, S, D]
    values: Tensor
    positions: Tensor
    match: Tensor
    prefix: Tensor
    seat: Tensor
    ctx_offsets: Tensor  # CSR boundaries in ctx_dec_idx, one span per context
    ctx_dec_idx: Tensor  # original decision order within each context
    identity_match: bool = False

    @property
    def allowed(self) -> Tensor:
        return _reader_mask(self.positions.index_select(0, self.match), self.prefix, self.seat)


def _reader_mask(positions: Tensor, prefix: Tensor, seat: Tensor) -> Tensor:
    step = torch.arange(positions.size(-1), device=positions.device)
    free = (step <= prefix[:, None])[:, None].expand(-1, 4, -1)
    return torch.cat((_seat_mask(positions, prefix, seat), free), dim=1)


def _seat_mask(positions: Tensor, prefix: Tensor, seat: Tensor) -> Tensor:
    step = torch.arange(positions.size(-1), device=positions.device)
    reader = torch.arange(4, device=positions.device)[None, :, None]
    relative = (positions - 1 - seat[:, None]) % 4
    return (step <= prefix[:, None])[:, None] & ((step == 0) | (reader == relative[:, None]))


def _reader_probs(scores: Tensor, positions: Tensor, prefix: Tensor, seat: Tensor) -> Tensor:
    step = torch.arange(positions.size(-1), device=positions.device)
    by_seat = scores[:, :4].masked_fill(~_seat_mask(positions, prefix, seat), -torch.inf)
    free = scores[:, 4:].masked_fill(step > prefix[:, None, None], -torch.inf)
    return torch.cat((by_seat, free), dim=1).softmax(-1)


def _review_probs(scores: Tensor, positions: Tensor, prefix: Tensor, seat: Tensor) -> Tensor:
    allowed = _seat_mask(positions, prefix, seat)
    return scores[:, :, None].masked_fill(~allowed[:, None], -torch.inf).softmax(-1)


def attend(query: Tensor, keys: Tensor, values: Tensor, allowed: Tensor | None = None) -> Tensor:
    scores = (query @ keys.transpose(-1, -2)) * query.size(-1) ** -0.5
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    return scores.softmax(-1) @ values


def _history_attend(query: Tensor, keys: Tensor, values: Tensor, positions: Tensor,
                    match: Tensor, prefix: Tensor, seat: Tensor, ctx_offsets: Tensor,
                    ctx_dec_idx: Tensor, *, review: bool = False,
                    use_triton: bool = False, identity_match: bool = False,
                    four_warps: bool = False, partials: bool = False,
                    shared: bool = False) -> Tensor:
    if use_triton and keys.is_cuda:
        from train.history_grid_kernel import triton_grid_init_attend, triton_grid_review_attend

        args = query, keys, values, positions, match, prefix, seat, ctx_offsets, ctx_dec_idx
        if review:
            return triton_grid_review_attend(*args, four_warps=four_warps, partials=partials,
                                             shared=shared)
        return triton_grid_init_attend(*args, partials=partials)

    # CUDA eager attention stays on device even when decisions share contexts.
    # The CPU can use the host CSR boundaries to avoid repeating history rows.
    if torch.compiler.is_compiling() or keys.is_cuda or not len(query) or identity_match or (
            len(keys) == len(query) and torch.equal(match, torch.arange(len(keys), device=match.device))):
        if not len(query):
            keys, values, positions = keys[:0], values[:0], positions[:0]
        elif (torch.compiler.is_compiling() or keys.is_cuda) and not identity_match:
            keys, values, positions = (tensor.index_select(0, match)
                                      for tensor in (keys, values, positions))
        scores = (query @ keys.transpose(1, 2)) * query.size(-1) ** -0.5
        if not review:
            return _reader_probs(scores, positions, prefix, seat) @ values
        probs = _review_probs(scores, positions, prefix, seat)
        return (probs.flatten(1, 2) @ values).unflatten(1, (8, 4))

    boundaries = ctx_offsets.tolist()
    parts = []
    depth = query.size(-1)
    step = torch.arange(positions.size(1), device=positions.device)
    for c, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if start == end:
            continue
        rows = ctx_dec_idx[start:end]
        q = query.index_select(0, rows)
        p = prefix.index_select(0, rows)
        s = seat.index_select(0, rows)
        scores = ((q.flatten(0, 1) @ keys[c].T) * depth ** -0.5).unflatten(0, (-1, 8))
        if not review:
            probs = _reader_probs(scores, positions[c], p, s)
            parts.append((probs.flatten(0, 1) @ values[c]).reshape_as(q))
        else:
            # Score each event once, then reduce BOS and the events owned by each seat.
            owners = (positions[c] - 1) % 4
            reviews = []
            for absolute in range(4):
                cols = ((step == 0) | (owners == absolute)).nonzero(as_tuple=True)[0]
                masked = scores.index_select(2, cols).masked_fill(
                    cols[None, None, :] > p[:, None, None], -torch.inf)
                reviews.append(masked.softmax(-1) @ values[c].index_select(0, cols))
            order = (s[:, None] + torch.arange(4, device=s.device)) % 4
            parts.append(torch.stack(reviews, dim=2).gather(
                2, order[:, None, :, None].expand(-1, 8, -1, depth)))
    grouped = torch.cat(parts)
    return torch.empty_like(grouped).index_copy(0, ctx_dec_idx, grouped)


class AxisMix(nn.Module):
    """Self-attention along the last slot axis, shared across rows or columns."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        length, depth = x.shape[-2:]
        flat = x.reshape(-1, length, depth)
        qkv = self.qkv(flat).view(-1, length, 3, depth).unbind(2)
        return x + self.out(attend(*qkv)).reshape_as(x)


class GridLayer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.row = AxisMix(width)
        self.column = AxisMix(width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, cells: Tensor) -> Tensor:
        x = self.column(self.row(cells).transpose(1, 2))
        x = x + self.ff(x)
        return x.transpose(1, 2)


class BeliefGrid(nn.Module):
    def __init__(self, config: HistoryPolicyConfig) -> None:
        super().__init__()
        d, b = config.grid_width, config.candidate_router_width
        self.use_triton = False
        self.review_four_warps = False
        self.review_shared = False
        self.review_partials = False
        self.init_partials = False
        self.readers = nn.Linear(config.state_width, 8 * d)
        self.history_kv = nn.Linear(config.width, 2 * d)
        self.rank = nn.Linear(config.private_rank_width, d)
        self.layers = nn.Sequential(*(GridLayer(d) for _ in range(config.grid_layers)))
        self.norm = nn.LayerNorm(d)
        self.to_state = nn.Linear(8 * d, config.state_width)
        self.to_rank = nn.Linear(4 * d, config.private_rank_width)
        self.review_rounds = frozenset(int(i) for i in config.grid_reviews.split(",") if i)
        self.review_query = nn.ModuleDict({
            str(i): nn.Sequential(nn.LayerNorm(b), nn.Linear(b, d))
            for i in sorted(self.review_rounds)})
        self.review_out = nn.Linear(4 * d, b) if self.review_rounds else None
        self.read_query = nn.Sequential(nn.LayerNorm(b), nn.Linear(b, d))
        self.read_out = nn.Linear(d, b)
        self.write_kv = nn.Sequential(nn.LayerNorm(b), nn.Linear(b, 2 * d))
        self.write_gate = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, state: Tensor, ranks: Tensor, memory: Tensor, positions: Tensor,
                match: Tensor, prefix: Tensor, seat: Tensor,
                cached_kv: tuple[Tensor, Tensor] | None = None, *,
                identity_match: bool = False) -> tuple[Tensor, GridContext]:
        # Identical compact BOS / summaries / raw events to the private decoder.
        # Project once per public context and reuse for both subsequent reviews.
        keys, values = self.history_kv(memory).chunk(2, -1) if cached_kv is None else cached_kv
        ctx_offsets = torch.arange(len(keys) + 1, device=match.device)
        if identity_match:
            ctx_dec_idx = ctx_offsets[:-1]
        else:
            ctx_dec_idx = match.argsort(stable=True)
            ctx_offsets = torch.searchsorted(match.index_select(0, ctx_dec_idx), ctx_offsets)
        queries = self.readers(state).unflatten(-1, (8, keys.size(-1)))
        readers = queries + _history_attend(queries, keys, values, positions, match, prefix, seat,
                                           ctx_offsets, ctx_dec_idx, use_triton=self.use_triton,
                                           identity_match=identity_match, partials=self.init_partials)
        cells = self.rank(ranks)[:, None] + readers[:, :4, None] + readers[:, 4:].mean(1)[:, None, None]
        cells = self.layers(cells)
        slots = self.norm(torch.cat((cells.flatten(1, 2), readers), 1))
        # Both pass and play receive a seat-ordered summary before candidate scoring.
        players = slots[:, 60:64] + self.cells(slots).mean(2)
        summary = torch.cat((players, slots[:, 64:]), 1).flatten(1)
        return state + self.to_state(summary), GridContext(
            slots, keys, values, positions, match, prefix, seat, ctx_offsets, ctx_dec_idx,
            identity_match=identity_match)

    @staticmethod
    def cells(slots: Tensor) -> Tensor:
        return slots[:, :60].unflatten(1, (4, 15))

    def rank_tokens(self, slots: Tensor) -> Tensor:
        return self.to_rank(self.cells(slots).transpose(1, 2).flatten(2))

    def exchange(self, index: int, board: Tensor, slots: Tensor,
                 context: GridContext) -> tuple[Tensor, Tensor]:
        """Before round index+1, finish the preceding discussion and read the grid."""
        if index in self.review_rounds:
            query = self.review_query[str(index)](board)
            # Each advisor queries all four seats separately, then combines them.
            reviews = _history_attend(query, context.keys, context.values, context.positions,
                                      context.match, context.prefix, context.seat,
                                      context.ctx_offsets, context.ctx_dec_idx,
                                      review=True, use_triton=self.use_triton,
                                      four_warps=self.review_four_warps,
                                      shared=self.review_shared,
                                      partials=self.review_partials,
                                      identity_match=context.identity_match)
            board = board + self.review_out(reviews.flatten(2))
        if index:
            keys, values = self.write_kv(board).chunk(2, -1)
            slots = slots + self.write_gate * attend(slots, keys, values)
        board = board + self.read_out(attend(self.read_query(board), slots, slots))
        return board, slots


class TeachingHead(nn.Module):
    """Predict 15 rank targets and one global target from the last pre-score grid."""

    def __init__(self, width: int, target: int) -> None:
        super().__init__()
        self.rank = nn.Linear(4 * width, target)
        self.global_slot = nn.Linear(8 * width, target)

    def forward(self, slots: Tensor) -> Tensor:
        ranks = BeliefGrid.cells(slots).transpose(1, 2).flatten(2)
        return torch.cat((self.rank(ranks), self.global_slot(slots[:, 60:].flatten(1))[:, None]), 1)
