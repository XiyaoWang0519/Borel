"""Paged public KV cache for full-history rollout (opt-in ``rollout_paged_cache``).

``BatchedHistoryCache`` gives every cached match its own K/V and memory
tensors, so each encode call costs a handful of tensor operations per match:
key/value writes, packing copies, memory write-back. On CUDA those are kernel
launches and Python dispatch, and a vector step's encode is host-bound.

``PagedHistoryCache`` keeps the same entries, the same append chunks and the
same attention inputs, but stores every match's public K/V and top-layer
memory in pages of one ``KVPagePool``. Per append it runs a fixed number of
operations whatever the number of matches: one indexed write of the new
tokens' keys and values per layer, one row gather that builds the zero-padded
``[matches, heads, capacity, depth]`` attention operands, one indexed memory
write. The host work per match is list bookkeeping and one token slice.

Exactness. Every floating-point operation (embedding, projections, SDPA,
residuals, norms) is the one ``BatchedHistoryCache._append`` performs, on the
same values: gathered rows past a match's length read the pool's zero page,
exactly the zeros of the per-entry layout. The keys and values reach SDPA as
strided views of the token-major gather rather than contiguous stacks; on CPU
this is bitwise identical (tests/test_history_paged_cache.py). The target
backend must be checked with the same test before a GPU run relies on bitwise
identity; otherwise the difference is reduction-order noise (acceptance tier 2).

``page_span`` (opt-in) pads attention keys and the returned memory only to
the next whole page past the longest stream instead of the next power of two.
Position encodings are unchanged; the SDPA reduction shapes change, so this is
acceptance tier 2 (on CPU most calls stay bitwise, single-token calls do not).

An experimental ``attention_backend="triton"`` directly reads these pages in
FP32 rollout attention. It is OFF by default, has no backward implementation,
and needs target-GPU numerical and throughput acceptance; see
``docs/reports/paged-attention-prototype-2026-10-18.md``. It does not change
learner history recomputation or the private-attention math safeguard.

A pool is shared by the caches built on it: a cache releases its pages on
``clear``/``prune``. Page 0 is never allocated and stays zero. A pool grows by
reallocation and does not shrink on its own; its reserved size is the
high-water mark of live pages. The learner's entries are discarded before
every PPO update. By default the learner has its own pool, so ``KVPagePool.reset``
can return the storage until the next collection. Joint inference uses one
pool and releases just the learner pages, preserving every snapshot cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from train.history_activation import activate
from train.history_attention import finish
from train.history_decoder import compute_stream_pos_arrays
from train.history_inference import BatchedHistoryCache, bucket
from train.history_model import HistoryActor
from train.history_round_summary import RoundStreamView, extend_round_items
from train.history_paged_attention import (
    PagedAttentionLayout, paged_attention, require_triton, resolve_backend,
)
from train.history_transfers import upload_arrays
from train.public_history import TOKEN_DIM, PublicStream

PAGE_TOKENS = 64


def _concrete(device) -> torch.device:
    """``device`` with its index filled in (``cuda`` -> ``cuda:0``), as tensors report it."""
    return torch.empty(0, device=device).device


def _write_positions(tokens, rounds, batch, slot, position, limit):
    """Position metadata in pool write order. A newly appended BOS has no seat or round."""
    seat, round_ = compute_stream_pos_arrays(tokens[batch, slot, :4], rounds[batch, slot], limit)
    bos = position == 0
    seat[bos] = round_[bos] = 0
    return seat, round_


class KVPagePool:
    """Token-major page storage: per layer ``[rows, 2, heads, depth]`` keys and
    values, plus ``[rows, width]`` top-layer memory; ``rows = pages * page_tokens``.
    A pool may additionally store the private decoder's public-memory
    projections (``kv_proj`` and ``k_norm``) in ``[rows, decoder_layers, 2, heads,
    depth]``: the learner's pool with ``rollout_decoder_kv_cache``, the snapshot
    identities' shared pool with ``rollout_snapshot_decoder_kv_cache``. Each page's
    projections are those of the identity whose cache owns the page.
    """

    def __init__(self, layers: int, heads: int, width: int, device, dtype=torch.float32, *,
                 page_tokens: int = PAGE_TOKENS, pages: int = 16,
                 track_pos: bool = False, decoder_layers: int = 0, grid_width: int = 0) -> None:
        if min(layers, heads, width, page_tokens) < 1 or width % heads or pages < 2:
            raise ValueError("positive pool dimensions and at least two pages required")
        self.layers, self.heads, self.width = layers, heads, width
        self.depth = width // heads
        self.page_tokens = page_tokens
        self.device, self.dtype = torch.device(device), dtype
        self.track_pos = bool(track_pos)
        if decoder_layers < 0 or (decoder_layers and not self.track_pos):
            raise ValueError("decoder K/V pages require seat and round metadata")
        if grid_width < 0 or (grid_width and not decoder_layers):
            raise ValueError("belief grid K/V pages require decoder K/V pages")
        self.decoder_layers = decoder_layers
        self.grid_width = grid_width
        self.decoder_kv: Tensor | None = None
        self.grid_kv: Tensor | None = None
        self.kv: list[Tensor] = []
        self.memory = torch.zeros(0, width, device=self.device, dtype=dtype)
        self.pos_seat = torch.zeros(0, device=self.device, dtype=torch.uint8) if self.track_pos else None
        self.pos_round = torch.zeros(0, device=self.device, dtype=torch.uint8) if self.track_pos else None
        self.pages = 0
        self.free: list[int] = []
        self.grows = 0
        self._restore = 0               # pages to restore after a reset
        self._peak_used = 0             # most pages in use since the last reset
        self._grow(pages)

    @classmethod
    def for_actor(cls, actor: HistoryActor, *, device: str | torch.device | None = None,
                  **kwargs) -> "KVPagePool":
        """A pool for ``actor``'s architecture on ``device`` (default: the actor's)."""
        cfg, prototype = actor.config, actor.bos
        if "track_pos" not in kwargs and cfg.private_decoder_layers > 0:
            kwargs["track_pos"] = True
        if kwargs.get("decoder_layers", 0) > 0 and cfg.grid_layers:
            kwargs.setdefault("grid_width", cfg.grid_width)
        return cls(cfg.layers, cfg.heads, cfg.width,
                   _concrete(device) if device is not None else prototype.device,
                   prototype.dtype, **kwargs)

    def check(self, actor: HistoryActor, device: str | torch.device | None = None) -> None:
        cfg, prototype = actor.config, actor.bos
        device = _concrete(device) if device is not None else prototype.device
        if ((cfg.layers, cfg.heads, cfg.width) != (self.layers, self.heads, self.width)
                or device != self.device or prototype.dtype != self.dtype
                or (self.decoder_layers and self.decoder_layers != cfg.private_decoder_layers)
                or (self.grid_width and (not cfg.grid_layers or self.grid_width != cfg.grid_width))
                or (cfg.private_decoder_layers > 0 and not self.track_pos)):
            raise ValueError("a shared KV page pool needs one architecture, device and dtype")

    @property
    def page_bytes(self) -> int:
        element = torch.empty((), dtype=self.dtype).element_size()
        total = self.page_tokens * (2 * (self.layers + self.decoder_layers) + 1) * self.width * element
        total += self.page_tokens * 2 * self.grid_width * element
        if self.track_pos:
            total += 2 * self.page_tokens * torch.empty((), dtype=torch.uint8).element_size()
        return total

    @property
    def reserved_bytes(self) -> int:
        return self.pages * self.page_bytes

    @property
    def used_pages(self) -> int:
        return max(self.pages - 1, 0) - len(self.free)

    def _grow(self, pages: int) -> None:
        rows, old_rows = pages * self.page_tokens, self.pages * self.page_tokens
        kv = [torch.zeros(rows, 2, self.heads, self.depth, device=self.device, dtype=self.dtype)
              for _ in range(self.layers)]
        memory = torch.zeros(rows, self.width, device=self.device, dtype=self.dtype)
        if old_rows:
            for new, old in zip(kv, self.kv):
                new[:old_rows].copy_(old)
            memory[:old_rows].copy_(self.memory)
        self.kv, self.memory = kv, memory
        if self.decoder_layers:
            decoder_kv = memory.new_zeros((rows, self.decoder_layers, 2, self.heads, self.depth))
            if old_rows:
                decoder_kv[:old_rows].copy_(self.decoder_kv)
            self.decoder_kv = decoder_kv
        if self.grid_width:
            grid_kv = memory.new_zeros((rows, 2, self.grid_width))
            if old_rows:
                grid_kv[:old_rows].copy_(self.grid_kv)
            self.grid_kv = grid_kv
        if self.track_pos:
            pos_seat = torch.zeros(rows, device=self.device, dtype=torch.uint8)
            pos_round = torch.zeros(rows, device=self.device, dtype=torch.uint8)
            if old_rows:
                pos_seat[:old_rows].copy_(self.pos_seat)
                pos_round[:old_rows].copy_(self.pos_round)
            self.pos_seat, self.pos_round = pos_seat, pos_round
        # Page 0 stays unallocated: the zero rows every padded gather reads.
        self.free.extend(range(pages - 1, max(self.pages, 1) - 1, -1))
        self.pages = pages
        self.grows += 1

    def reserve(self, count: int) -> None:
        """Make at least ``count`` pages free, growing once if they are not."""
        missing = count - len(self.free)
        if missing > 0:
            # Page 0 is not allocatable, so an empty pool needs one page more.
            pages = max(self.pages, 1) + max(missing, self.pages // 4)
            self._grow(max(pages, self._restore))
            self._restore = 0

    def allocate(self, count: int) -> list[int]:
        if count <= 0:
            return []
        self.reserve(count)
        pages = self.free[-count:]
        del self.free[-count:]
        self._peak_used = max(self._peak_used, self.used_pages)
        return pages

    def reset(self) -> None:
        """Drop the storage. Only valid when no page is in use; the next
        allocation grows straight to the most pages used since the last reset
        (plus an eighth), so a steady workload allocates once per cycle."""
        if self.used_pages > 0:
            raise RuntimeError("resetting a KV page pool with live pages")
        if self._peak_used:
            self._restore = self._peak_used + self._peak_used // 8 + 1
        self._peak_used = 0
        self.kv = []
        self.decoder_kv = None
        self.grid_kv = None
        self.memory = torch.zeros(0, self.width, device=self.device, dtype=self.dtype)
        if self.track_pos:
            self.pos_seat = torch.zeros(0, device=self.device, dtype=torch.uint8)
            self.pos_round = torch.zeros(0, device=self.device, dtype=torch.uint8)
        self.pages = 0
        self.free = []

    def release(self, pages: list[int]) -> None:
        self.free.extend(pages)


class PagedDecoderKV:
    """Lazy per-layer view of a pool's cached private-decoder K/V for some streams.

    ``self[layer]`` gathers that layer's rows only and returns ``(k, v)``, each
    ``[streams, size, heads, depth]`` (``k`` already through ``k_norm``), so the
    merged snapshot decoder holds one layer's projections at a time, as it does
    when it projects them from ``memory`` itself.
    """

    def __init__(self, pool: KVPagePool, rows: Tensor, streams: int, size: int) -> None:
        if pool.decoder_kv is None or rows.numel() != streams * size:
            raise ValueError("decoder K/V rows need a pool that stores them, one per position")
        self.pool, self.rows, self.streams, self.size = pool, rows, int(streams), int(size)

    def __len__(self) -> int:
        return self.pool.decoder_layers

    def __getitem__(self, layer: int) -> tuple[Tensor, Tensor]:
        if not 0 <= layer < self.pool.decoder_layers:
            raise IndexError(layer)
        packed = self.pool.decoder_kv[:, layer].index_select(0, self.rows)
        k, v = packed.view(self.streams, self.size, 2, self.pool.heads,
                           self.pool.depth).unbind(2)
        return k, v


@dataclass
class PagedEntry:
    stream: PublicStream
    generation: int
    length: int = 0                 # encoded positions, BOS included
    pages: list[int] = field(default_factory=list)
    # Round-summary caches: ``pages`` hold only the events of ``round`` (``stream`` is a
    # ``RoundStreamView`` starting at ``start``); ``sum_pages`` hold the finished rounds'
    # summaries, round k in pool slots ``(k % max_rounds) * K ...``, K rows per round.
    round: int = 0
    start: int = 0
    sum_pages: list[int] = field(default_factory=list)

    @property
    def all_pages(self) -> list[int]:
        return self.pages + self.sum_pages


def _context_table(entries: list[PagedEntry], size: int) -> np.ndarray:
    """Pack a bounded public context with a 64-token circular summary page."""
    blocks = (size + 63) // 64
    zeros = [0] * blocks
    table = []
    for e in entries:
        if (e.round < 0 or e.length < 1 or e.length + 4 * min(e.round, 16) > size
                or len(e.pages) * 64 < e.length or (e.round and not e.sum_pages)):
            raise ValueError("incomplete public context or insufficient output width")
        table.append((e.length, e.round, e.sum_pages[0] if e.round else 0,
                      *(e.pages + zeros)[:blocks]))
    return np.asarray(table, dtype=np.int64)


class PagedHistoryCache(BatchedHistoryCache):
    """``BatchedHistoryCache`` over a shared ``KVPagePool`` (see the module notes)."""

    def __init__(self, actor: HistoryActor, pool: KVPagePool | None = None,
                 chunk_size: int = 128, *, page_span: bool = False,
                 attention_backend: str | None = None, compact_context: bool = False,
                 device: str | torch.device | None = None) -> None:
        # ``device`` (default: the actor's) holds the pages. A different device is
        # for merged-encoded snapshot caches only (``merged_encode`` reads stacked
        # weights there); this cache's own ``_append`` needs the actor on it.
        self._attention_backend = resolve_backend(attention_backend)
        super().__init__(actor, chunk_size, device=device)
        device = self._prototype.device
        if self._attention_backend == "triton":
            require_triton(device, actor.bos.dtype, actor.config.width // actor.config.heads)
        self.pool = pool if pool is not None else KVPagePool.for_actor(actor, device=device)
        self.pool.check(actor, device)
        self.page_span = page_span
        self.compact_context = compact_context
        self.compact_context_calls = 0
        if compact_context and not (self.attention_backend == "triton"
                                    and self._summary_tokens == 4 and actor.config.max_rounds == 16):
            raise ValueError("compact_context needs Triton pages and 16 x 4 summaries")
        self.attention_kernel_calls = 0  # cumulative actual prototype dispatches

    @property
    def attention_backend(self) -> str:
        """Fixed for this cache's lifetime; switching requires a new cache."""
        return self._attention_backend

    def _span(self, longest: int) -> int:
        """Attention keys and memory positions to materialize for ``longest``."""
        if not self.page_span:
            return bucket(longest)
        P = self.pool.page_tokens
        return min(bucket(longest), -(-longest // P) * P)

    def _memory_size(self, longest: int) -> int:
        return self._span(longest)

    # -- storage ------------------------------------------------------------

    def clear(self) -> None:
        for entry in self.entries.values():
            self.pool.release(entry.all_pages)
        super().clear()

    def prune(self, active: set[tuple[int, int]]) -> None:
        for key in list(self.entries):
            if key not in active:
                self.pool.release(self.entries.pop(key).all_pages)

    @property
    def bytes(self) -> int:
        pages = sum(len(entry.all_pages) for entry in self.entries.values())
        position_bytes = (sum(t.numel() * t.element_size() for t in self._position_cache[1:])
                          if self._position_cache is not None else 0)
        return pages * self.pool.page_bytes + position_bytes

    def _entry(self, key: tuple[int, int], stream: PublicStream) -> PagedEntry:
        size = stream.prefix + 1
        old = self.entries.get(key)
        # A replaced/reset stream starts from BOS, even if a caller reuses a key.
        if old is not None and (old.stream is not stream or old.generation != stream.generation
                                or old.length > size):
            self.pool.release(old.pages)
            old = None
        if old is not None:
            return old
        entry = PagedEntry(stream, stream.generation)
        self.entries[key] = entry
        self.rebuilds += 1
        return entry

    # -- round summaries ---------------------------------------------------------

    def _fresh_round_entry(self, view: RoundStreamView) -> PagedEntry:
        return PagedEntry(view, view.generation)

    def _drop_entry(self, entry: PagedEntry) -> None:
        self.pool.release(entry.all_pages)

    def _summary_rows(self, entry: PagedEntry, round_index: int) -> np.ndarray:
        """Pool rows of the K summary positions of ``round_index``."""
        K, P = self._summary_tokens, self.pool.page_tokens
        slot = (round_index % self.actor.config.max_rounds) * K + np.arange(K)
        return np.asarray(entry.sum_pages, np.int64)[slot // P] * P + slot % P

    def _reserve_summary_pages(self, entries: list[PagedEntry]) -> None:
        """Finish all pool growth before handing page pointers to CUDA."""
        pool, K, P = self.pool, self._summary_tokens, self.pool.page_tokens
        R = self.actor.config.max_rounds
        requests = []
        for entry in entries:
            count = -(-((entry.round % R + 1) * K) // P) - len(entry.sum_pages)
            if count > 0:
                requests.append((entry, count))
        if requests:
            pool.reserve(sum(count for _, count in requests))
            for entry, count in requests:
                entry.sum_pages.extend(pool.allocate(count))

    def _store_summaries(self, entries: list[PagedEntry], summaries: Tensor,
                         project_kv=None) -> None:
        """Write each entry's finished-round summaries (``[len(entries), K, width]``) into
        its summary pages with their seats, rounds and any cached history projections.
        ``project_kv(rows, memory)`` replaces the actor's own projections (merged
        snapshot identities)."""
        self._reserve_summary_pages(entries)
        pool, K = self.pool, self._summary_tokens
        rows, round_ = upload_arrays((
            np.concatenate([self._summary_rows(e, e.round) for e in entries]),
            np.repeat(np.asarray([e.round + 1 for e in entries], np.uint8), K)), pool.device)
        flat = summaries.reshape(-1, pool.width)
        pool.memory[rows] = flat
        pool.pos_seat[rows] = self._summary_seat.repeat(len(entries))
        pool.pos_round[rows] = round_
        if pool.decoder_kv is not None:
            if project_kv is not None:
                project_kv(rows, flat)
            else:
                self._require_actor_on_device()
                for index, layer in enumerate(self.actor.private_decoder.layers):
                    keys, values = layer.project_kv(flat.unsqueeze(0))
                    pool.decoder_kv[rows, index] = torch.stack(
                        (keys[0].transpose(0, 1), values[0].transpose(0, 1)), dim=1)
                if pool.grid_kv is not None:
                    pool.grid_kv[rows] = self.actor.grid.history_kv(flat).view(-1, 2, pool.grid_width)

    def _advance_entries(self, entries: list[PagedEntry], ends: list[int],
                         nexts: list[PagedEntry | None] | None = None) -> None:
        """Start each entry's next round at ``ends[i]``, recycling the finished round's pages.
        ``nexts[i]``, if given, already holds that round's events (``extend_round_items``):
        its pages and length move into the entry, which keeps its summary pages."""
        for entry, end, nxt in zip(entries, ends, nexts or [None] * len(entries)):
            self.pool.release(entry.pages)
            entry.round += 1
            entry.start = end
            if nxt is not None:
                entry.pages, entry.length, entry.stream = nxt.pages, nxt.length, nxt.stream
                nxt.pages = []
            else:
                entry.pages = []
                entry.length = 0
                entry.stream = RoundStreamView(entry.stream.stream, entry.round, end)

    def _roll_many(self, keys, entries: list[PagedEntry], summaries: Tensor,
                   ends: list[int], nexts: list | None = None) -> list[PagedEntry]:
        self._store_summaries(entries, summaries)
        self._advance_entries(entries, ends, nexts)
        return entries

    def _context_rows(self, entries: list[PagedEntry], size: int) -> Tensor:
        """Pool row of every position of the entries' compact contexts, ``[B * size]``:
        BOS, the finished rounds' summaries (oldest first), the current round's events;
        row 0 (the zero page) past each context."""
        P, K, R = self.pool.page_tokens, self._summary_tokens, self.actor.config.max_rounds
        B = len(entries)
        if self.compact_context and P == 64 and 0 < size <= 1024 and 0 < B <= 65535:
            from train.history_paged_attention_kernel import compose_context

            (table_d,) = upload_arrays((_context_table(entries, size),), self.pool.device)
            rows = compose_context(table_d, size)
            self.compact_context_calls += 1
            return rows
        length = np.fromiter((e.length for e in entries), np.int64, B)
        round_ = np.fromiter((e.round for e in entries), np.int64, B)
        past = np.minimum(round_, R)
        table = np.zeros((B, size), np.int64)
        # Events: position t of the round sits in the entry's own pages.
        longest = int(length.max())
        positions = np.arange(longest)
        pages = self._page_table(entries, longest)
        rows = pages[:, positions // P] * P + positions % P                      # [B, longest]
        table[:, 0] = rows[:, 0]
        local = positions[None, 1:] < length[:, None]                             # [B, longest-1]
        dest = 1 + past[:, None] * K + positions[None, :-1]
        b = np.broadcast_to(np.arange(B)[:, None], local.shape)
        table[b[local], dest[local]] = rows[:, 1:][local]
        # Summaries: round k of the last ``past`` finished rounds sits in slot (k % R) * K + q.
        if past.any():
            j = np.arange(R * K)
            kround = round_[:, None] - past[:, None] + j[None] // K               # [B, R*K]
            slots = (kround % R) * K + j[None] % K
            seen = j[None] < past[:, None] * K
            width = max(len(e.sum_pages) for e in entries)
            sum_pages = np.zeros((B, max(width, 1)), np.int64)
            for i, e in enumerate(entries):
                sum_pages[i, :len(e.sum_pages)] = e.sum_pages
            srows = np.take_along_axis(sum_pages, np.where(seen, slots // P, 0), 1) * P + slots % P
            b = np.broadcast_to(np.arange(B)[:, None], seen.shape)
            table[b[seen], (1 + j[None].repeat(B, 0))[seen]] = srows[seen]
        (rows_d,) = upload_arrays((table,), self.pool.device)
        return rows_d.view(-1)

    def _gather_context(self, entries: list[PagedEntry], size: int, *, decoder_kv: bool = True):
        return self._gather_outputs(entries, size, decoder_kv=decoder_kv, composed=True,
                                    return_grid_kv=True)

    def _extend_rounds(self, keys, streams, rounds) -> list[PagedEntry]:
        def append(items, entries, counts):
            self._append(entries, counts)
            self.appends += 1
        return extend_round_items(
            [self] * len(keys), keys, streams, rounds, self.chunk_size, append,
            lambda items, entries, rds: self._summarize(entries, rds),
            lambda items, entries, z, ends, nexts: self._roll_many(
                [keys[i] for i in items], entries, z, ends, nexts))

    def _page_table(self, entries: list[PagedEntry], capacity: int) -> np.ndarray:
        """``[len(entries), blocks]`` page ids covering ``capacity`` positions; 0 pads."""
        P = self.pool.page_tokens
        table = np.zeros((len(entries), -(-capacity // P)), np.int64)
        for i, entry in enumerate(entries):
            pages = entry.pages[:table.shape[1]]
            table[i, :len(pages)] = pages
        return table

    def _allocate_pages(self, entries: list[PagedEntry], ends: np.ndarray) -> None:
        """Cover an append's known lengths with at most one pool reallocation.

        Reserving entry by entry can repeatedly copy every layer's live KV
        storage during a large prefill. All requested lengths are on the host,
        so reserve their combined shortfall before assigning the pages. Page
        ids are internal; existing entries retain their pages and contents.
        """
        pool, P = self.pool, self.pool.page_tokens
        requests = []
        for entry, end in zip(entries, ends.tolist()):
            count = -(-end // P) - len(entry.pages)
            if count > 0:
                requests.append((entry, count))
        if requests:
            pool.reserve(sum(count for _, count in requests))
            for entry, count in requests:
                entry.pages.extend(pool.allocate(count))

    def _rows(self, table: Tensor, lengths: Tensor, positions: Tensor) -> Tensor:
        """Pool row of every position in ``positions`` (an ``arange``) for each table
        row; row 0 (the zero page) at or past that row's length."""
        P = self.pool.page_tokens
        page = table[:, positions // P]
        rows = page * P + positions % P
        return torch.where(positions[None] < lengths[:, None], rows, torch.zeros_like(rows))

    # -- encoding -----------------------------------------------------------

    def _gather_memory(self, entries: list[PagedEntry], size: int) -> Tensor:
        table, lengths = upload_arrays(
            (self._page_table(entries, size), np.asarray([e.length for e in entries], np.int64)),
            self.pool.device)
        rows = self._rows(table, lengths, torch.arange(size, device=self.pool.device))
        return torch.index_select(self.pool.memory, 0, rows.view(-1)).view(len(entries), size, self.pool.width)

    def _output_rows(self, entries: list[PagedEntry], size: int, composed: bool) -> Tensor:
        if composed:
            return self._context_rows(entries, size)
        table, lengths = upload_arrays(
            (self._page_table(entries, size), np.asarray([e.length for e in entries], np.int64)),
            self.pool.device)
        return self._rows(table, lengths, torch.arange(size, device=self.pool.device)).view(-1)

    def _gather_outputs(self, entries: list[PagedEntry], size: int, *, decoder_kv: bool = True,
                        composed: bool = False, return_grid_kv: bool = False,
                        need_memory: bool = True, lazy_decoder_kv: bool = False):
        """Memory, positions and (optionally) decoder K/V of the entries, ``size`` positions each.
        ``composed``: round-summary contexts (``_context_rows``) instead of each entry's own
        encoded positions. ``return_grid_kv`` appends the grid projections, if stored."""
        rows = self._output_rows(entries, size, composed)
        shape = (len(entries), size)
        pool = self.pool
        memory = pool.memory.index_select(0, rows).view(*shape, pool.width) if need_memory else None
        pos_seat, pos_round = None, None
        if self._track_pos:
            pos_seat = pool.pos_seat.index_select(0, rows).view(shape)
            pos_round = pool.pos_round.index_select(0, rows).view(shape)
        cached = None
        if decoder_kv and pool.decoder_kv is not None:
            if lazy_decoder_kv:
                cached = PagedDecoderKV(pool, rows, *shape)
            else:
                packed = pool.decoder_kv.index_select(0, rows).unflatten(0, shape)
                cached = packed.permute(2, 3, 0, 4, 1, 5)
        outputs = memory, pos_seat, pos_round, cached
        if return_grid_kv:
            grid_kv = None
            if decoder_kv and pool.grid_kv is not None:
                grid_kv = pool.grid_kv.index_select(0, rows).unflatten(0, shape).unbind(2)
            return (*outputs, grid_kv)
        return outputs

    def decoder_kv_rows(self, entries: list[PagedEntry], size: int, *, composed: bool = False
                        ) -> "PagedDecoderKV":
        """The cached decoder K/V of ``entries`` (any caches on this pool), read one
        layer at a time: ``size`` positions per entry, zero rows past its length."""
        if self.pool.decoder_kv is None:
            raise ValueError("this page pool stores no decoder K/V")
        rows = self._output_rows(entries, size, composed)
        return PagedDecoderKV(self.pool, rows, len(entries), size)

    def grid_kv_rows(self, decoder_kv: PagedDecoderKV) -> tuple[Tensor, Tensor]:
        """Gather grid projections using the decoder's public context rows."""
        if self.pool.grid_kv is None or decoder_kv.pool is not self.pool:
            raise ValueError("grid K/V rows need decoder metadata from the same grid page pool")
        return self.pool.grid_kv.index_select(0, decoder_kv.rows).unflatten(
            0, (decoder_kv.streams, decoder_kv.size)).unbind(2)

    def _append(self, entries: list[PagedEntry], counts: list[int]) -> None:
        if self.attention_backend == "triton" and torch.is_grad_enabled():
            raise RuntimeError("experimental paged attention requires torch.no_grad()")
        self._require_actor_on_device()
        actor, cfg, pool = self.actor, self.actor.config, self.pool
        device, dtype = actor.bos.device, actor.bos.dtype
        batch, width = len(entries), max(counts)
        starts = np.asarray([e.length for e in entries], np.int64)
        count_array = np.asarray(counts, np.int64)
        ends = starts + count_array
        capacity = bucket(int(ends.max()))
        span = self._span(int(ends.max()))
        P = pool.page_tokens
        self._allocate_pages(entries, ends)
        # Upload only new raw events, not the complete historical prefix.
        tokens = np.zeros((batch, width, TOKEN_DIM), np.uint8)
        rounds, phases = np.zeros((batch, width), np.int64), np.zeros((batch, width), np.int64)
        for i, (entry, count) in enumerate(zip(entries, counts)):
            begin = max(entry.length - 1, 0)
            offset = int(entry.length == 0)  # first new item is BOS
            count -= offset
            if count:
                end = begin + count
                tokens[i, offset:offset + count] = entry.stream.tokens[begin:end]
                rounds[i, offset:offset + count] = entry.stream.rounds[begin:end]
                phases[i, offset:offset + count] = entry.stream.phases[begin:end]
        table = self._page_table(entries, span)
        # New positions (row b, slot t < count_b) and the pool rows they fill.
        write_batch = np.repeat(np.arange(batch, dtype=np.int64), count_array)
        write_slot = np.arange(len(write_batch), dtype=np.int64) - np.repeat(
            np.cumsum(count_array) - count_array, count_array)
        position = starts[write_batch] + write_slot
        write_rows = table[write_batch, position // P] * P + position % P
        fresh = np.flatnonzero(starts == 0)
        host_arrays = (tokens, rounds, phases, starts, ends, table, write_batch, write_slot,
                       write_rows, fresh)
        if self._track_pos:
            host_arrays += _write_positions(tokens, rounds, write_batch, write_slot, position, self._pos_limit)
        uploaded = upload_arrays(host_arrays, device)
        (t, r, p, start_positions, end_positions, table_d, write_batch_d, write_slot_d,
         write_rows_d, fresh_d) = uploaded[:10]
        state = (actor.public(t.to(dtype)) + actor.round_embedding(r.clamp(0, cfg.max_rounds - 1))
                 + actor.phase_embedding(p.clamp(0, 3)))
        if len(fresh):
            state[fresh_d, 0] = actor.bos[0, 0]
        position_table, key_positions = self._position_buffers(capacity)
        positions = start_positions[:, None] + key_positions[:width]
        state = state + position_table[positions.clamp(max=capacity - 1)]
        key_positions = key_positions[:span]
        layout = None
        if self.attention_backend == "triton":
            layout = PagedAttentionLayout.from_host(
                table, starts, ends, table_d, start_positions, end_positions,
                page_tokens=P, span=span, query_width=width, pool_rows=pool.pages * P)
        else:
            allowed = ((key_positions[None, None] <= positions[:, :, None])
                       & (key_positions[None, None] < end_positions[:, None, None]))
            rows = self._rows(table_d, end_positions, key_positions).view(-1)
        heads, depth = cfg.heads, cfg.width // cfg.heads
        for layer_index, layer in enumerate(actor.stream.layers):
            attention = layer.self_attn
            # train.history_attention.project, keeping the fused q/k/v output.
            qkv = F.linear(layer.norm1(state), attention.in_proj_weight, attention.in_proj_bias)
            qkv = qkv.view(batch, width, 3, heads, depth)
            q = qkv[:, :, 0].transpose(1, 2)
            kv = pool.kv[layer_index]
            kv[write_rows_d] = qkv[write_batch_d, write_slot_d, 1:]
            if layout is not None:
                attended = paged_attention(q, kv, layout)
                self.attention_kernel_calls += 1
            else:
                # Preserve the default path's exact operands and dispatch.
                packed = torch.index_select(kv, 0, rows).view(batch, span, 2, heads, depth).permute(2, 0, 3, 1, 4)
                attended = F.scaled_dot_product_attention(q, packed[0], packed[1],
                                                          attn_mask=allowed[:, None], dropout_p=0.0)
            state = finish(layer, state, attended)
        if actor.stream.norm is not None:
            state = actor.stream.norm(state)
        state = actor.stream_norm(state)
        new_memory = state[write_batch_d, write_slot_d]
        pool.memory[write_rows_d] = new_memory
        if pool.decoder_kv is not None:
            # Only the final public encoder state feeds these projections. Dynamic
            # private queries, relative biases and attention are evaluated per decision.
            for index, layer in enumerate(actor.private_decoder.layers):
                keys, values = layer.project_kv(new_memory.unsqueeze(0))
                pool.decoder_kv[write_rows_d, index] = torch.stack(
                    (keys[0].transpose(0, 1), values[0].transpose(0, 1)), dim=1)
        if pool.grid_kv is not None:
            pool.grid_kv[write_rows_d] = actor.grid.history_kv(new_memory).view(-1, 2, pool.grid_width)
        if self._track_pos:
            pool.pos_seat[write_rows_d] = uploaded[10]
            pool.pos_round[write_rows_d] = uploaded[11]
        for entry, end in zip(entries, ends.tolist()):
            entry.length = end
        self.encoded_tokens += int(count_array.sum())


# ---- merged snapshot encoding ----------------------------------------------------

def merged_encode(parts: list[tuple[PagedHistoryCache, list[tuple[int, int]], list[PublicStream], int]],
                  heads, size: int, *, return_pos: bool = False,
                  return_decoder_kv: bool = False, rounds: list[int] | None = None,
                  grouped: bool = False, return_grid_kv: bool = False,
                  need_memory: bool = True):
    """Encode several frozen identities' streams in ONE append pass per chunk.

    ``parts`` are ``(cache, keys, streams, slot)`` per identity, in identity
    order; ``slot`` indexes ``heads`` (a ``SnapshotHeads`` built with
    ``encoder=True``), whose stacked weights stand in for each identity's
    encoder. Entries, pages, chunking and counters stay per identity cache;
    only the arithmetic is shared. Linear layers normally run as one batched
    matrix multiply over the identities' slots. With grouped projections
    and Triton attention we skip heavily padded work, retaining the original
    ordering and positions of all new events. Returns ``[sum of streams, size, width]`` memory in part order, zero
    past each stream's length (or ``(memory, pos_seat, pos_round)`` when
    ``return_pos=True``). When requested, a ``PagedDecoderKV`` follows positions,
    then a ``(keys, values)`` grid pair with shape ``[streams, size, grid_width]``.
    With ``need_memory=False``, the first field is None and no output memory
    rows are gathered.
    Same function as ``cache.encode`` per part, with FP32 reduction-order
    differences (acceptance tier 2). A pool that stores decoder K/V gets each new
    position's projections from its identity's stacked decoder weights.

    Round-summary actors need ``rounds`` (the 0-based decision round of every stream, in
    part order) and return compact contexts ``[BOS, summaries of the finished rounds,
    events of the decision's round]`` of ``size`` positions (see
    ``train.history_round_summary``); the finished rounds of all identities are
    summarized together by ``merged_summarize``.
    """
    if not parts:
        raise ValueError("nothing to encode")
    pool = parts[0][0].pool
    if pool.decoder_layers and pool.decoder_layers != heads.config.private_decoder_layers:
        raise ValueError("the pool's decoder K/V layers differ from the stacked decoder")
    if pool.grid_width and (not heads.config.grid_layers or pool.grid_width != heads.config.grid_width):
        raise ValueError("the pool's grid K/V width differs from the stacked belief grid")
    if return_decoder_kv and (not return_pos or not pool.decoder_layers):
        raise ValueError("decoder K/V comes with positions, from a pool that stores it")
    if return_grid_kv and (not return_decoder_kv or not pool.grid_width):
        raise ValueError("grid K/V comes with decoder K/V, from a pool that stores it")
    if not need_memory and (not return_decoder_kv or (heads.config.grid_layers and not return_grid_kv)):
        raise ValueError("omitting memory requires all history projections")
    if heads.config.round_summary_tokens > 0:
        return _merged_encode_rounds(parts, heads, size, rounds, return_pos, return_decoder_kv,
                                     grouped, return_grid_kv=return_grid_kv, need_memory=need_memory)
    if rounds is not None:
        raise ValueError("decision rounds belong to a round-summary actor")
    backend = parts[0][0].attention_backend
    if any(cache.attention_backend != backend for cache, _, _, _ in parts):
        raise ValueError("merged encoding needs one attention backend")
    if backend == "triton" and torch.is_grad_enabled():
        raise RuntimeError("experimental merged attention requires torch.no_grad()")
    pool, chunk = parts[0][0].pool, parts[0][0].chunk_size
    entries, targets, slots, owners = [], [], [], []
    for cache, keys, streams, slot in parts:
        if cache.pool is not pool or cache.chunk_size != chunk:
            raise ValueError("merged encoding needs one page pool and one prefill chunk")
        if not keys or len(keys) != len(streams) or len(set(keys)) != len(keys):
            raise ValueError("one distinct match key per public stream required")
        cache.refresh_weights()
        for key, stream in zip(keys, streams):
            entries.append(cache._entry(key, stream))
            targets.append(stream.prefix + 1)
            slots.append(int(slot))
            owners.append(cache)
    while True:
        short = [i for i, (e, n) in enumerate(zip(entries, targets)) if e.length < n]
        if not short:
            break
        counts = [min(chunk, targets[i] - entries[i].length) for i in short]
        _merged_append(parts[0][0], [entries[i] for i in short], counts,
                       [slots[i] for i in short], heads, grouped)
        parts[0][0].appends += 1    # one shared pass, counted once
        for i, count in zip(short, counts):
            owners[i].encoded_tokens += count
    if return_pos:
        outputs = parts[0][0]._gather_outputs(
            entries, size, decoder_kv=return_decoder_kv, lazy_decoder_kv=True,
            return_grid_kv=return_grid_kv, need_memory=need_memory)
        return outputs if return_decoder_kv else outputs[:3]
    return parts[0][0]._gather_memory(entries, size)


def _merged_encode_rounds(parts, heads, size: int, rounds: list[int] | None,
                          return_pos: bool, return_decoder_kv: bool, grouped: bool, *,
                          return_grid_kv: bool = False, need_memory: bool = True):
    """``merged_encode`` for round-summary actors: one shared append pass per chunk, one shared
    summarizer call per wave of finished rounds, summary rows stored in the shared pool."""
    from train.history_snapshot_batch import merged_summarize
    cache0 = parts[0][0]
    pool, chunk = cache0.pool, cache0.chunk_size
    if not return_pos:
        raise ValueError("round-summary contexts come with their positions")
    caches, keys, streams, slots = [], [], [], []
    for cache, part_keys, part_streams, slot in parts:
        if cache.pool is not pool or cache.chunk_size != chunk:
            raise ValueError("merged encoding needs one page pool and one prefill chunk")
        if (not part_keys or len(part_keys) != len(part_streams)
                or len(set(part_keys)) != len(part_keys)):
            raise ValueError("one distinct match key per public stream required")
        if cache._summary_tokens != cache0._summary_tokens:
            raise ValueError("merged encoding needs one round-summary architecture")
        cache.refresh_weights()
        caches += [cache] * len(part_keys)
        keys += part_keys
        streams += part_streams
        slots += [int(slot)] * len(part_keys)
    if rounds is None or len(rounds) != len(keys):
        raise ValueError("a round-summary cache needs the decision round of every stream")
    K = cache0._summary_tokens

    def extend(start: int, stop: int) -> list[PagedEntry]:
        def append(items, entries, counts):
            _merged_append(cache0, entries, counts, [slots[start + i] for i in items], heads, grouped)
            cache0.appends += 1
            for i, count in zip(items, counts):
                caches[start + i].encoded_tokens += count

        page_run = None

        def summarize(items, entries, rds):
            nonlocal page_run
            entry_slots = [slots[start + i] for i in items]
            if heads.summary_pages_enabled:
                from train.history_summary_pages import prepare_pages
                page_run = prepare_pages(cache0, heads, entries, entry_slots)
                if page_run is not None and page_run.verified:
                    return None  # roll writes from graph memory before recycling pages
            size_ = max(e.length for e in entries)
            memory, pos_seat, _, _ = cache0._gather_outputs(entries, size_, decoder_kv=False)
            lengths, ids = upload_arrays((np.asarray([e.length - 1 for e in entries], np.int64),
                                          np.asarray(rds, np.int64)), pool.device)
            return merged_summarize(heads, entry_slots, memory, lengths, pos_seat, ids,
                                    check_pages=page_run is not None)

        def roll(items, entries, summaries, ends, nexts):
            if page_run is not None and page_run.verified:
                page_run.write(pool, heads)
            else:
                entry_slots = [slots[start + i] for i in items]
                cache0._store_summaries(
                    entries, summaries,
                    project_kv=lambda rows, flat: _merged_project_summary_kv(
                        pool, heads, rows, flat, entry_slots, K))
                if page_run is not None:
                    page_run.check(pool, heads, entries)
            cache0._advance_entries(entries, ends, nexts)
            return entries

        return extend_round_items(caches[start:stop], keys[start:stop], streams[start:stop],
                                  rounds[start:stop], chunk, append, summarize, roll)

    # On a cold learner cache the first slot can rebuild many long histories
    # while all the other slots only append a few events. Avoid padding every
    # identity to the product of the largest row count and history length.
    _, first_keys, first_streams, first_slot = parts[0]
    if (first_slot == 0 and len(parts) > 1 and len(first_keys) >= 8
            and any(s.prefix >= 16 and k not in cache0.entries
                    for k, s in zip(first_keys, first_streams))):
        entries = extend(0, len(first_keys)) + extend(len(first_keys), len(keys))
    else:
        entries = extend(0, len(keys))
    need = max(cache0._effective_prefix(e) for e in entries) + 1
    if size < need:
        raise ValueError(f"merged context size {size} is below the longest context {need}")
    outputs = cache0._gather_outputs(
        entries, size, decoder_kv=return_decoder_kv, lazy_decoder_kv=True, composed=True,
        return_grid_kv=return_grid_kv, need_memory=need_memory)
    return outputs if return_decoder_kv else outputs[:3]


def _merged_project_summary_kv(pool, heads, rows: Tensor, flat: Tensor, entry_slots: list[int],
                               tokens: int) -> None:
    """Project summary rows with each entry's own stacked weights, as for new events."""
    from train.history_snapshot_batch import _linear
    from train.history_snapshot_layout import _pad, _slot_layout
    tensors, cfg, eps = heads.tensors, heads.config, heads.eps
    H = cfg.heads
    depth = cfg.width // H
    index_host, S, M = _slot_layout(entry_slots)
    per_row = (np.repeat(index_host, tokens) * tokens + np.tile(np.arange(tokens), len(index_host)))
    index, row_slot = upload_arrays(
        (per_row, np.repeat(np.asarray(entry_slots, np.int64), tokens)), flat.device)
    padded = _pad(flat, index, S * M * tokens).view(S, M * tokens, cfg.width)
    for layer_index in range(pool.decoder_layers):
        kv = _linear(padded, heads, f"d{layer_index}_kv", S).view(S * M * tokens, 2, H, depth)[index]
        k_raw, v = kv.unbind(1)
        k = torch.addcmul(tensors[f"d{layer_index}_kn_b"][row_slot],
                          F.layer_norm(k_raw, (depth,), eps=eps),
                          tensors[f"d{layer_index}_kn_w"][row_slot])
        pool.decoder_kv[rows, layer_index] = torch.stack((k, v), dim=1)
    if pool.grid_kv is not None:
        kv = _linear(padded, heads, "bg.history_kv", S).view(S * M * tokens, 2, pool.grid_width)
        pool.grid_kv[rows] = kv[index]


def _merged_append(cache: PagedHistoryCache, entries: list[PagedEntry], counts: list[int],
                   slots: list[int], heads, grouped: bool) -> None:
    """``PagedHistoryCache._append`` for entries of several identities.

    The padded path puts a slot's streams at consecutive rows starting
    at slot * M. The compact path projects only the actual new events.
    Both attend over the real streams and write the same page locations.
    """
    from train.history_snapshot_batch import _linear, _norm
    if cache.attention_backend == "triton" and torch.is_grad_enabled():
        raise RuntimeError("experimental merged attention requires torch.no_grad()")
    pool, tensors, cfg, eps = cache.pool, heads.tensors, heads.config, heads.eps
    device = pool.device
    track_pos = cache._track_pos
    batch, width = len(entries), max(counts)
    S = max(slots) + 1
    rank = np.zeros(batch, np.int64)
    seen: dict[int, int] = {}
    for i, slot in enumerate(slots):
        rank[i] = seen.get(slot, 0)
        seen[slot] = rank[i] + 1
    M = max(seen.values())
    R = S * M
    # A busy policy and many sparse policies can multiply work both in
    # stream count and in prefix length. Keep small/dense batches on bmm.
    compact = (grouped and cache.attention_backend == "triton" and len(seen) > 1
               and R * width >= max(384, 5 * sum(counts)))
    if compact:
        R = batch
        pad = np.arange(batch, dtype=np.int64)
    else:
        pad = np.asarray(slots, np.int64) * M + rank
    starts = np.asarray([e.length for e in entries], np.int64)
    count_array = np.asarray(counts, np.int64)
    ends = starts + count_array
    capacity = bucket(int(ends.max()))
    span = cache._span(int(ends.max()))
    P = pool.page_tokens
    cache._allocate_pages(entries, ends)
    tokens = np.zeros((R, width, TOKEN_DIM), np.uint8)
    rounds, phases = np.zeros((R, width), np.int64), np.zeros((R, width), np.int64)
    starts_pad = np.zeros(R, np.int64)
    starts_pad[pad] = starts
    for i, (entry, count) in enumerate(zip(entries, counts)):
        begin = max(entry.length - 1, 0)
        offset = int(entry.length == 0)  # first new item is BOS
        count -= offset
        if count:
            end = begin + count
            tokens[pad[i], offset:offset + count] = entry.stream.tokens[begin:end]
            rounds[pad[i], offset:offset + count] = entry.stream.rounds[begin:end]
            phases[pad[i], offset:offset + count] = entry.stream.phases[begin:end]
    table = cache._page_table(entries, span)
    write_batch = np.repeat(np.arange(batch, dtype=np.int64), count_array)
    write_slot = np.arange(len(write_batch), dtype=np.int64) - np.repeat(
        np.cumsum(count_array) - count_array, count_array)
    position = starts[write_batch] + write_slot
    write_rows = table[write_batch, position // P] * P + position % P
    fresh = np.flatnonzero(starts == 0)
    write_pad = pad[write_batch]
    host_arrays = (tokens, rounds, phases, starts_pad, starts, ends, table, pad,
                   write_pad, write_slot, write_rows, pad[fresh],
                   np.asarray(slots, np.int64)[fresh])
    if track_pos:
        host_arrays += _write_positions(tokens, rounds, write_pad, write_slot, position, cache._pos_limit)
    if compact and heads.append_graph_enabled:
        from train.history_append_graph import replay_append
        if replay_append(heads, cache, slots, counts, capacity, span, tokens, rounds, phases,
                         table, starts, ends, write_pad, write_slot, write_rows, position,
                         host_arrays[13:15]):
            cache.attention_kernel_calls += cfg.layers
            for entry, end in zip(entries, ends.tolist()):
                entry.length = end
            return
    if compact:
        # One slot and one absolute position per event, plus each new BOS row.
        host_arrays += (np.asarray(slots, np.int64)[write_batch], position,
                        (np.cumsum(count_array) - count_array)[fresh])
    uploaded = upload_arrays(host_arrays, device)
    (t, r, p, starts_pad_d, start_positions, end_positions, table_d, pad_d, write_pad_d,
     write_slot_d, write_rows_d, fresh_pad_d, fresh_slot_d) = uploaded[:13]
    W, H = cfg.width, cfg.heads
    depth = W // H
    position_table, key_positions = cache._position_buffers(capacity)
    new = write_pad_d, write_slot_d
    if compact:
        from train.history_grouped_router import _Projection, _norm as grouped_norm
        owners, pos, bos = uploaded[-3:]
        # Only consecutive streams with the same owner share projection tiles.
        ids, bounds = [], []
        end = 0
        for slot, count in zip(slots, counts):
            if ids and ids[-1] == slot:
                bounds[-1] = (bounds[-1][0], end + count)
            else:
                ids.append(slot)
                bounds.append((end, end + count))
            end += count
        project = _Projection(ids, bounds, device, 32)

        def linear(x, key, slope=None):
            return project(x, tensors[key + "_w"].transpose(1, 2), tensors[key + "_b"][:, 0],
                           -1. if slope is None else slope)

        def norm(x, key):
            return grouped_norm(x, tensors[key + "_w"], tensors[key + "_b"], owners, eps)

        state = (linear(t[new].float(), "e_pub")
                 + tensors["e_round"][owners, r[new].clamp(0, cfg.max_rounds - 1)]
                 + tensors["e_phase"][owners, p[new].clamp(0, 3)])
        if len(fresh):
            state[bos] = tensors["e_bos"][fresh_slot_d]
        state = state + position_table.index_select(0, pos)
        queries = state.new_zeros(batch, width, H, depth)
    else:
        def linear(x, key, slope=None):
            y = _linear(x, heads, key, S)
            return y if slope is None else activate(y, slope)

        def norm(x, key):
            return _norm(x, heads, key, S, eps)

        state = linear(t.float().view(S, M * width, -1), "e_pub").view(R, width, W)
        slot_of = (torch.arange(R, device=device) // M)[:, None]
        state = (state + tensors["e_round"][slot_of, r.clamp(0, cfg.max_rounds - 1)]
                 + tensors["e_phase"][slot_of, p.clamp(0, 3)])
        if len(fresh):
            state[fresh_pad_d, 0] = tensors["e_bos"][fresh_slot_d]
        pos = (starts_pad_d[:, None] + key_positions[:width]).clamp(max=capacity - 1)
        state = (state + position_table[pos]).view(S, M * width, W)
    positions = start_positions[:, None] + key_positions[:width]
    key_positions = key_positions[:span]
    layout = None
    if cache.attention_backend == "triton":
        layout = PagedAttentionLayout.from_host(
            table, starts, ends, table_d, start_positions, end_positions,
            page_tokens=P, span=span, query_width=width, pool_rows=pool.pages * P)
    else:
        allowed = ((key_positions[None, None] <= positions[:, :, None])
                   & (key_positions[None, None] < end_positions[:, None, None]))
        rows = cache._rows(table_d, end_positions, key_positions).view(-1)
    for index in range(cfg.layers):
        hidden = norm(state, f"e{index}_n1")
        qkv = linear(hidden, f"e{index}_in")
        kv = pool.kv[index]
        if compact:
            qkv = qkv.view(-1, 3, H, depth)
            kv[write_rows_d] = qkv[:, 1:]
            queries[new] = qkv[:, 0]
            q = queries.transpose(1, 2)
        else:
            qkv = qkv.view(R, width, 3, H, depth)
            kv[write_rows_d] = qkv[write_pad_d, write_slot_d, 1:]
            q = qkv[pad_d][:, :, 0].transpose(1, 2)
        if layout is not None:
            attended = paged_attention(q, kv, layout)
            cache.attention_kernel_calls += 1
        else:
            packed = torch.index_select(kv, 0, rows).view(batch, span, 2, H, depth).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(q, packed[0], packed[1],
                                                      attn_mask=allowed[:, None], dropout_p=0.0)
        if compact:
            attended = attended.transpose(1, 2)[new].reshape(-1, W)
        else:
            attended = state.new_zeros(R, width, W).index_copy_(
                0, pad_d, attended.transpose(1, 2).reshape(batch, width, W)).view(S, M * width, W)
        state = state + linear(attended, f"e{index}_o")
        hidden = norm(state, f"e{index}_n2")
        hidden = linear(hidden, f"e{index}_l1", cfg.negative_slope)
        state = state + linear(hidden, f"e{index}_l2")
    state = norm(state, "e_out")
    pool.memory[write_rows_d] = state if compact else state.view(R, width, W)[new]
    if pool.decoder_kv is not None:
        # PrivateDecoderLayer.project_kv of just the new positions in each slot.
        if not compact:
            row_slot = write_pad_d // M
        for index in range(pool.decoder_layers):
            kv = linear(state, f"d{index}_kv")
            if compact:
                k, v = kv.view(-1, 2, H, depth).unbind(1)
                k = norm(k, f"d{index}_kn")
            else:
                k, v = kv.view(R, width, 2, H, depth)[new].unbind(1)
                k = torch.addcmul(tensors[f"d{index}_kn_b"][row_slot],
                                  F.layer_norm(k, (depth,), eps=eps),
                                  tensors[f"d{index}_kn_w"][row_slot])
            pool.decoder_kv[write_rows_d, index] = torch.stack((k, v), dim=1)
    if pool.grid_kv is not None:
        grid = linear(state, "bg.history_kv").view(-1, 2, pool.grid_width)
        pool.grid_kv[write_rows_d] = grid if compact else grid.view(R, width, 2, pool.grid_width)[new]
    if track_pos:
        pool.pos_seat[write_rows_d] = uploaded[13]
        pool.pos_round[write_rows_d] = uploaded[14]
    for entry, end in zip(entries, ends.tolist()):
        entry.length = end
