"""Index rows, public streams and candidates in one merged snapshot batch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from train.history_transfers import feature_rows

# Order of the uploaded layout fields.
LAYOUT_FIELDS = ("obs", "seat", "prefix", "cand", "row_pad", "seat_pad", "stream",
                 "cand_pad", "cand_state_pad", "cand_row", "cand_table", "uniform_base",
                 "uniform_last")


@dataclass
class MergedLayout:
    """Host-side layout of one merged snapshot call (collector order)."""
    rows: np.ndarray            # batch rows of the merged call, identity order
    group_rows: list[tuple[int, int]]      # [begin, end) of each identity's rows
    group_streams: list[tuple[int, int]]   # [begin, end) of each identity's streams
    arrays: tuple[np.ndarray, ...]         # LAYOUT_FIELDS, uploaded with the step
    draws: list[tuple[int, int]]           # uniform buffer slice of each identity
    slots: int                  # S: highest used slot + 1
    rows_per_slot: int          # M
    cands_per_slot: int         # Cm
    table_width: int            # Kmax
    length: int                 # T: longest public prefix + BOS
    streams: int
    identity_streams: bool      # every row reads its own stream, in row order
    group_cands: list[tuple[int, int]]     # [begin, end) of each identity's real candidates


def merged_layout(groups, slots: list[int], prefix: np.ndarray, obs: np.ndarray,
                  seat: np.ndarray, cand: np.ndarray, offsets: np.ndarray,
                  counts: np.ndarray, env_id: np.ndarray, match_id: np.ndarray,
                  *, padded_candidates: bool = True,
                  context_prefix: np.ndarray | None = None,
                  ) -> MergedLayout:
    """Index arrays placing every snapshot group's rows and candidates into the
    slot-padded layout. ``groups`` are the collector's per-identity groups in
    identity order and ``slots`` their ``SnapshotHeads`` slots.
    ``padded_candidates=False`` omits the legacy ``[S, Cm]`` candidate scatter
    arrays used only by the padded legacy fusion scorer. ``context_prefix``
    (round-summary actors, one entry per step row): the positions each decision
    reads of its compact context; the memory length follows it instead of the
    streams' public prefixes."""
    rows = np.concatenate([g.rows for g in groups])
    n = len(rows)
    row_counts = counts[rows]
    S = max(slots) + 1
    row_numbers = np.arange(n, dtype=np.int64)
    seat_rows = seat[rows]
    cand_row = np.repeat(row_numbers, row_counts)
    candidate_numbers = np.arange(len(cand_row), dtype=np.int64)
    if len(groups) == 1:
        # A single identity needs no group expansion or cumulative boundaries.
        # This is common while the population is first filling.
        slot = slots[0]
        M, Cm = n, len(cand_row)
        K = max(int(groups[0].max_candidates), 1)
        row_pad = slot * M + row_numbers
        seat_pad = np.zeros(S * M, np.int64)
        seat_pad[row_pad] = slot * 4 + seat_rows
        uniform_base = row_numbers * K
        uniform_width = np.full(n, K, np.int64)
        cand_pad = slot * Cm + candidate_numbers if padded_candidates else np.empty(0, np.int64)
        group_rows = [(0, n)]
        group_cands = [(0, len(cand_row))]
        draws = [(0, n * K)]
    else:
        sizes = np.asarray([len(g.rows) for g in groups], np.int64)
        widths = np.asarray([max(int(g.max_candidates), 1) for g in groups], np.int64)
        slot_ids = np.asarray(slots, np.int64)
        row_ends = np.cumsum(sizes)
        row_starts = row_ends - sizes
        M = int(sizes.max())
        group_cands_arr = np.add.reduceat(row_counts, row_starts)
        Cm = int(group_cands_arr.max())
        K = int(widths.max())
        # Build the row/candidate scatter indices once across all identities.
        # The old per-identity repeat/arange calls cost more than this arithmetic
        # when many frozen policies contribute only a few rows each.
        row_local = row_numbers - np.repeat(row_starts, sizes)
        row_pad = np.repeat(slot_ids * M, sizes) + row_local
        seat_pad = np.zeros(S * M, np.int64)
        seat_pad[row_pad] = np.repeat(slot_ids * 4, sizes) + seat_rows
        draws_per_group = sizes * widths
        draw_ends = np.cumsum(draws_per_group)
        draw_starts = draw_ends - draws_per_group
        uniform_width = np.repeat(widths, sizes)
        uniform_base = np.repeat(draw_starts, sizes) + uniform_width * row_local
        cand_starts = np.cumsum(group_cands_arr) - group_cands_arr
        cand_pad = (candidate_numbers + np.repeat(slot_ids * Cm - cand_starts, group_cands_arr)
                    if padded_candidates else np.empty(0, np.int64))
        group_cands = list(zip(cand_starts.tolist(), (cand_starts + group_cands_arr).tolist()))
        group_rows = list(zip(row_starts.tolist(), row_ends.tolist()))
        draws = list(zip(draw_starts.tolist(), draw_ends.tolist()))
    if padded_candidates:
        cand_state_pad = np.zeros(S * Cm, np.int64)
        cand_state_pad[cand_pad] = row_pad[cand_row]
    else:
        cand_state_pad = np.empty(0, np.int64)
    if all(g.one_decision_per_stream for g in groups):
        group_streams = group_rows.copy()
        stream = row_numbers
        stream_base = n
    else:
        group_streams = []
        stream = np.empty(n, np.int64)
        stream_base = 0
        for group, (begin, end) in zip(groups, group_rows):
            size = len(group.rows)
            if group.one_decision_per_stream:
                # Collector keys preserve first-row order, so unique keys already
                # have exactly this stream index; avoid rebuilding their lookup.
                stream[begin:end] = np.arange(stream_base, stream_base + size, dtype=np.int64)
            else:
                keys = zip(env_id[group.rows].tolist(), match_id[group.rows].tolist())
                local = {key: i for i, key in enumerate(group.keys)}
                stream[begin:end] = stream_base + np.fromiter(
                    (local[k] for k in keys), dtype=np.int64, count=size)
            group_streams.append((stream_base, stream_base + len(group.keys)))
            stream_base += len(group.keys)
    local_cand = candidate_numbers - (np.cumsum(row_counts) - row_counts)[cand_row]
    src = offsets[rows][cand_row] + local_cand
    if context_prefix is not None:
        length = int(np.max(context_prefix[rows])) + 1
    else:
        length = max(int(p) for g in groups for p in (s.prefix for s in g.streams)) + 1
    arrays = (feature_rows(obs, rows), seat_rows, prefix[rows],
              feature_rows(cand, src),
              row_pad, seat_pad, stream, cand_pad, cand_state_pad, cand_row,
              cand_row * K + local_cand, uniform_base, uniform_width - 1)
    return MergedLayout(rows, group_rows, group_streams, arrays, draws, S, M, Cm, K, length,
                        stream_base, bool(np.array_equal(stream, row_numbers)), group_cands)


def _pad(values: Tensor, index: Tensor, size: int) -> Tensor:
    out = values.new_zeros((size, *values.shape[1:]))
    return out.index_copy_(0, index, values)


def _slot_layout(slots: Sequence[int]) -> tuple[np.ndarray, int, int]:
    """Row ``i`` of slot ``s`` sits at ``s * M + rank``: ``(padded index, S, M)``."""
    seen: dict[int, int] = {}
    rank = np.empty(len(slots), np.int64)
    for i, slot in enumerate(slots):
        rank[i] = seen.get(int(slot), 0)
        seen[int(slot)] = int(rank[i]) + 1
    M = max(seen.values())
    S = max(int(s) for s in slots) + 1
    return np.asarray(slots, np.int64) * M + rank, S, M


def _stream_padding(layout: MergedLayout, slots: Sequence[int]) -> tuple[np.ndarray, int]:
    """Place each public stream within its slot's padded stream block."""
    if (layout.identity_streams and len(set(slots)) == len(slots)
            and all(layout.arrays[LAYOUT_FIELDS.index("row_pad")][begin] == slot * layout.rows_per_slot
                    for (begin, _), slot in zip(layout.group_rows, slots))):
        return layout.arrays[LAYOUT_FIELDS.index("row_pad")].copy(), layout.rows_per_slot
    stream_slot = np.empty(layout.streams, dtype=np.int64)
    local_idx = np.empty(layout.streams, dtype=np.int64)
    seen: dict[int, int] = {}
    for (first, last), slot in zip(layout.group_streams, slots):
        s = int(slot)
        count = last - first
        start = seen.get(s, 0)
        stream_slot[first:last] = s
        local_idx[first:last] = np.arange(start, start + count, dtype=np.int64)
        seen[s] = start + count
    ms = max(seen.values(), default=1)
    return stream_slot * ms + local_idx, ms


def decoder_extra_arrays(
    layout: MergedLayout,
    slots: Sequence[int],
    round_index: np.ndarray,
    effective: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Build ``(round_rows, stream_pad)`` host arrays for merged decoder inference;
    with ``effective`` (round-summary actors: the context positions every step row
    reads) also ``eff_rows``, last."""
    round_rows = np.ascontiguousarray(round_index[layout.rows], dtype=np.int64)
    stream_pad, _ = _stream_padding(layout, slots)
    if effective is not None:
        return round_rows, stream_pad, np.ascontiguousarray(effective[layout.rows], dtype=np.int64)
    return round_rows, stream_pad


def _resolve_stream_pad(
    layout: MergedLayout,
    group_slots: Sequence[int] | None,
    fields: dict[str, Tensor],
    device: torch.device,
) -> tuple[Tensor, int]:
    """Resolve slot width from the host layout without reading back device scalars."""
    slots_seq = group_slots
    if slots_seq is None:
        row_pad = layout.arrays[LAYOUT_FIELDS.index("row_pad")]
        slots_seq = [int(row_pad[begin]) // layout.rows_per_slot for begin, _ in layout.group_rows]
    if "stream_pad" in fields:
        seen: dict[int, int] = {}
        for (first, last), slot in zip(layout.group_streams, slots_seq):
            s = int(slot)
            seen[s] = seen.get(s, 0) + (last - first)
        return fields["stream_pad"].to(device=device, dtype=torch.long), max(seen.values(), default=1)
    stream_pad, ms = _stream_padding(layout, slots_seq)
    return torch.as_tensor(stream_pad, device=device, dtype=torch.long), ms
