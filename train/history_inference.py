"""Batched, public-only, per-policy match KV cache for frozen rollout intervals.

Every entry belongs to one policy object and one (environment, match). Raw
histories remain authoritative. Ordinary optimizer/load_state_dict changes
invalidate the whole policy cache and the next query rebuilds from raw events.
Private observations never enter the cache. PPO recomputation never uses it.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from train.history_attention import finish, project, validate
from train.history_decoder import POS_ROUND_LIMIT
from train.common.inputs import StreamBatch, sinusoidal
from train.history_model import HistoryActor, require_history_actor
from train.history_round_summary import RoundStreamView, extend_round_items, summarize_stacked
from train.history_transfers import upload_arrays
from train.public_history import TOKEN_DIM, PublicStream, append_events


def bucket(length: int) -> int:
    return max(32, 1 << (max(length, 1) - 1).bit_length())


@dataclass
class Entry:
    stream: PublicStream
    generation: int
    length: int                    # includes BOS
    capacity: int
    keys: list[Tensor]
    values: list[Tensor]
    memory: Tensor
    pos_seat: Tensor | None = None
    pos_round: Tensor | None = None
    # Round-summary caches (``round_summary_tokens > 0``): the entry holds only the
    # events of ``round``, which start at ``start`` in the match; ``stream`` is then a
    # ``RoundStreamView``. ``sums`` ``[max_rounds * K, width]`` are the summaries of the
    # finished rounds (round k in slot ``k % max_rounds``), ``sum_round`` their 1-based round.
    round: int = 0
    start: int = 0
    sums: Tensor | None = None
    sum_round: Tensor | None = None


class BatchedHistoryCache:
    def __init__(self, actor: HistoryActor, chunk_size: int = 128, *,
                 device: str | torch.device | None = None) -> None:
        if chunk_size < 1:
            raise ValueError("KV cache requires a positive prefill chunk")
        require_history_actor(actor)
        validate(actor.stream)
        self.actor = actor
        # Device and dtype of everything the cache stores. ``device`` differs from the
        # actor's only for a merged-encoded snapshot cache (``merged_encode``), whose
        # actor may stay on the CPU while stacked weights encode on ``device``.
        self._prototype = actor.bos
        if device is not None:
            prototype = torch.empty(0, dtype=actor.bos.dtype, device=device)  # concrete index
            if prototype.device != actor.bos.device:
                self._prototype = prototype
        self._track_pos = actor.config.private_decoder_layers > 0
        # Round summaries (train/history_round_summary.py): entries span one round.
        self._summary_tokens = actor.config.round_summary_tokens
        self._pos_limit = POS_ROUND_LIMIT if self._summary_tokens else actor.config.max_rounds
        if self._summary_tokens:
            tokens = self._summary_tokens
            self._summary_seat = (torch.arange(tokens, device=self._prototype.device)
                                  // (tokens // 4) + 1).to(torch.uint8)
        self.chunk_size = chunk_size
        self.entries: dict[tuple[int, int], Entry] = {}
        # Stacked round-summarizer weights (views of the parameters, built once per weight
        # signature: ``clear`` drops them with the entries).
        self._summary_values: dict[str, Tensor] | None = None
        self.signature = self._signature()
        self._frozen_signature: tuple | None = None
        self.encoded_tokens = 0
        self.rebuilds = 0
        self.appends = 0               # append passes (one batched encoder pass each)
        # Keep only the last exact shape. Rebuilding after a bucket change avoids
        # assuming that differently sized sin/cos kernels are bitwise identical.
        self._position_cache: tuple[tuple, Tensor, Tensor] | None = None

    def _signature(self) -> tuple:
        # .data mutation is unsupported, as with PyTorch autograd versioning.
        # Walk live registries in parameters() order without constructing module
        # names. Re-reading them still detects replaced parameters/submodules.
        modules, parameters, stack, result = set(), set(), [self.actor], []
        while stack:
            module = stack.pop()
            if module is None or id(module) in modules:
                continue
            modules.add(id(module))
            for parameter in module._parameters.values():
                if parameter is not None and id(parameter) not in parameters:
                    parameters.add(id(parameter))
                    result.append((id(parameter), parameter._version,
                                   parameter.device, parameter.dtype))
            stack.extend(reversed(tuple(module._modules.values())))
        return tuple(result)

    def _require_actor_on_device(self) -> None:
        """The cache's own encoder passes run the actor; it must sit on the cache device."""
        if self._prototype is not self.actor.bos and self.actor.bos.device != self._prototype.device:
            raise RuntimeError("this cache stores on another device than its actor; only "
                               "merged_encode over stacked weights may extend it")

    def clear(self) -> None:
        self.entries.clear()
        self._position_cache = None
        self._summary_values = None
        self.signature = self._signature()

    def refresh_weights(self) -> None:
        """Check live parameters unless the caller owns a frozen interval."""
        if self._frozen_signature is None and self._signature() != self.signature:
            self.clear()

    @contextmanager
    def frozen_weights(self):
        """Validate at both ends of an explicitly frozen collection interval.

        The trainer owns its actor weights while collecting. Standalone encode
        calls keep their per-call mutation checks. A mutation inside this scope
        raises and clears stale cache state on exit. The caller must discard
        that failed rollout; the trainer propagates the error before learning.
        """
        if self._frozen_signature is not None:
            raise RuntimeError("nested frozen-weight intervals are unsupported")
        self.refresh_weights()
        self._frozen_signature = self.signature
        try:
            yield self
        finally:
            expected = self._frozen_signature
            self._frozen_signature = None
            if self._signature() != expected:
                self.clear()
                raise RuntimeError("actor weights changed during frozen collection")

    def prune(self, active: set[tuple[int, int]]) -> None:
        for key in list(self.entries):
            if key not in active:
                del self.entries[key]

    @property
    def bytes(self) -> int:
        entry_bytes = sum(t.numel() * t.element_size() for e in self.entries.values()
                          for t in (*e.keys, *e.values, e.memory, e.pos_seat, e.pos_round,
                                    e.sums, e.sum_round)
                          if t is not None)
        position_bytes = (sum(t.numel() * t.element_size() for t in self._position_cache[1:])
                          if self._position_cache is not None else 0)
        return entry_bytes + position_bytes

    def _position_buffers(self, capacity: int) -> tuple[Tensor, Tensor]:
        prototype = self._prototype
        key = (capacity, self.actor.config.width, prototype.device, prototype.dtype)
        cached = self._position_cache
        if cached is None or cached[0] != key:
            cached = (key, sinusoidal(*key), torch.arange(capacity, device=prototype.device))
            self._position_cache = cached
        return cached[1], cached[2]

    def _entry(self, key: tuple[int, int], stream: PublicStream) -> Entry:
        size = stream.prefix + 1
        old = self.entries.get(key)
        # A replaced/reset stream starts from BOS, even if a caller reuses a key.
        if old is not None and (old.stream is not stream or old.generation != stream.generation
                                or old.length > size):
            old = None
        if old is not None and old.capacity >= size:
            return old
        result = self._allocate(stream, bucket(size))
        if old is not None:
            result.length = old.length
            for target, source in zip(result.keys + result.values, old.keys + old.values):
                target[:, :old.length].copy_(source[:, :old.length])
            result.memory[:old.length].copy_(old.memory[:old.length])
            if self._track_pos:
                result.pos_seat[:old.length].copy_(old.pos_seat[:old.length])
                result.pos_round[:old.length].copy_(old.pos_round[:old.length])
        else:
            self.rebuilds += 1
        self.entries[key] = result
        return result

    def _allocate(self, stream, capacity: int) -> Entry:
        """An empty entry (no BOS yet) of ``capacity`` positions for ``stream``."""
        cfg, prototype = self.actor.config, self._prototype
        shape = (cfg.heads, capacity, cfg.width // cfg.heads)
        pos_seat = (torch.zeros(capacity, dtype=torch.uint8, device=prototype.device)
                    if self._track_pos else None)
        pos_round = (torch.zeros(capacity, dtype=torch.uint8, device=prototype.device)
                     if self._track_pos else None)
        return Entry(stream, stream.generation, 0, capacity,
                     [prototype.new_zeros(shape) for _ in range(cfg.layers)],
                     [prototype.new_zeros(shape) for _ in range(cfg.layers)],
                     prototype.new_zeros(capacity, cfg.width),
                     pos_seat=pos_seat, pos_round=pos_round)

    def _grow_entry(self, entry: Entry, capacity: int) -> None:
        """Reallocate ``entry`` (in place) to ``capacity`` positions, keeping what it holds."""
        bigger = self._allocate(entry.stream, capacity)
        n = entry.length
        for target, source in zip(bigger.keys + bigger.values, entry.keys + entry.values):
            target[:, :n].copy_(source[:, :n])
        bigger.memory[:n].copy_(entry.memory[:n])
        if self._track_pos:
            bigger.pos_seat[:n].copy_(entry.pos_seat[:n])
            bigger.pos_round[:n].copy_(entry.pos_round[:n])
        entry.capacity, entry.keys, entry.values = capacity, bigger.keys, bigger.values
        entry.memory, entry.pos_seat, entry.pos_round = bigger.memory, bigger.pos_seat, bigger.pos_round

    # -- round summaries ---------------------------------------------------------

    def _drop_entry(self, entry) -> None:
        """Release what an entry owns outside itself (nothing here; pages in the paged cache)."""

    def _round_entry(self, key: tuple[int, int], stream: PublicStream, round_index: int):
        """The match's entry if it can continue to ``round_index``, else a fresh round 0."""
        old = self.entries.get(key)
        if old is not None:
            usable = (old.stream.stream is stream and old.generation == stream.generation
                      and old.round <= round_index and old.start <= stream.prefix
                      and (old.round < round_index
                           or old.length <= stream.prefix - old.start + 1))
            if usable:
                return old
            self._drop_entry(old)
        entry = self._fresh_round_entry(RoundStreamView(stream, 0, 0))
        self.entries[key] = entry
        self.rebuilds += 1
        return entry

    def _fresh_round_entry(self, view: RoundStreamView) -> Entry:
        return self._allocate(view, bucket(1))

    def _roll_many(self, keys: list[tuple[int, int]], entries: list[Entry], summaries: Tensor,
                   ends: list[int], nexts: list[Entry | None] | None = None) -> list[Entry]:
        """Store the summaries of the entries' finished rounds and start their next
        rounds (``ends[i]``: first event of the next round). The old round's K/V is dropped.
        ``nexts[i]``, if given, already holds the next round's events and becomes the entry."""
        cfg, K, R = self.actor.config, self._summary_tokens, self.actor.config.max_rounds
        rolled = []
        for key, entry, z, end, nxt in zip(keys, entries, summaries, ends,
                                           nexts or [None] * len(entries)):
            fresh = nxt if nxt is not None else self._allocate(
                RoundStreamView(entry.stream.stream, entry.round + 1, end), bucket(1))
            fresh.round, fresh.start = entry.round + 1, end
            fresh.sums = (entry.sums if entry.sums is not None
                          else self._prototype.new_zeros(R * K, cfg.width))
            fresh.sum_round = (entry.sum_round if entry.sum_round is not None
                               else torch.zeros(R * K, dtype=torch.uint8,
                                                device=self._prototype.device))
            slot = (entry.round % R) * K
            fresh.sums[slot:slot + K] = z
            fresh.sum_round[slot:slot + K] = entry.round + 1
            self.entries[key] = fresh
            rolled.append(fresh)
        return rolled

    def _summarize(self, entries: list[Entry], rounds: list[int]) -> Tensor:
        """``[len(entries), K, width]`` summaries of the entries' fully encoded rounds."""
        self._require_actor_on_device()
        size = max(e.length for e in entries)
        memory, pos_seat, _, _ = self._gather_outputs(entries, size, decoder_kv=False)
        lengths, ids = upload_arrays((np.asarray([e.length - 1 for e in entries], np.int64),
                                      np.asarray(rounds, np.int64)), memory.device)
        summarizer = self.actor.round_summarizer
        if self._summary_values is None:
            # The same weights RoundSummarizer.forward stacks on every call.
            self._summary_values = {name: value[None] for name, value in summarizer.values().items()}
        return summarize_stacked(self._summary_values, memory[None], lengths[None],
                                 pos_seat.long()[None], ids[None], heads=summarizer.heads,
                                 tokens=summarizer.tokens, layers=len(summarizer.layers),
                                 slope=summarizer.negative_slope)[0]

    def _extend_rounds(self, keys, streams, rounds) -> list[Entry]:
        def append(items, entries, counts):
            self._append(entries, counts)
            self.appends += 1
        return extend_round_items(
            [self] * len(keys), keys, streams, rounds, self.chunk_size, append,
            lambda items, entries, rds: self._summarize(entries, rds),
            lambda items, entries, z, ends, nexts: self._roll_many(
                [keys[i] for i in items], entries, z, ends, nexts))

    def _effective_prefix(self, entry) -> int:
        """Positions of the entry's compact context a decision reads: its summaries, then the
        events of the current round it has seen."""
        return min(entry.round, self.actor.config.max_rounds) * self._summary_tokens + entry.length - 1

    def _gather_context(self, entries: list[Entry], size: int, *, decoder_kv: bool = True
                        ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        """Compact contexts ``[BOS, summaries of the finished rounds (oldest first),
        events of the current round]`` of the entries, zero-padded to ``size``."""
        cfg, K, R = self.actor.config, self._summary_tokens, self.actor.config.max_rounds
        device = self._prototype.device
        memory = self._prototype.new_zeros(len(entries), size, cfg.width)
        pos_seat = torch.zeros((len(entries), size), dtype=torch.uint8, device=device)
        pos_round = torch.zeros_like(pos_seat)
        for i, entry in enumerate(entries):
            past, local = min(entry.round, R) * K, entry.length - 1
            memory[i, :1] = entry.memory[:1]
            if past:
                # Slot of round k is k % R; after R rounds the oldest comes first by rotation.
                shift = ((entry.round - R) % R) * K if entry.round > R else 0
                order = ((lambda t: torch.cat((t[shift:], t[:shift]))) if shift else (lambda t: t[:past]))
                memory[i, 1:1 + past] = order(entry.sums)
                pos_seat[i, 1:1 + past] = self._summary_seat.repeat(past // K)
                pos_round[i, 1:1 + past] = order(entry.sum_round)
            memory[i, 1 + past:1 + past + local] = entry.memory[1:entry.length]
            pos_seat[i, 1 + past:1 + past + local] = entry.pos_seat[1:entry.length]
            pos_round[i, 1 + past:1 + past + local] = entry.pos_round[1:entry.length]
        return memory, pos_seat, pos_round, None, None

    @torch.no_grad()
    def encode(self, keys: list[tuple[int, int]], streams: list[PublicStream], *,
               preuploaded_lengths: Tensor | None = None,
               host_lengths: tuple[int, ...] | None = None,
               decoder_kv: bool = True,
               decision_rounds: list[int] | None = None
               ) -> tuple[StreamBatch, Tensor]:
        """Encode streams, optionally reusing an already uploaded lengths tensor.

        The caller must have uploaded ``host_lengths`` unchanged, in stream
        order. Host values and tensor metadata are checked without a CUDA read;
        the returned metadata shares the supplied tensor's storage.
        ``decoder_kv=False`` skips gathering cached private-decoder K/V (paged
        pools that store it) for a caller that reads it straight from the pages.

        A round-summary actor needs ``decision_rounds`` (the 0-based round of each
        stream's next decision) and returns compact contexts instead: each memory row is
        ``[BOS, summaries of the finished rounds, events of the decision's round]`` and
        ``StreamBatch.context_prefix`` the positions the decision reads (see
        ``train.history_round_summary``). Uploaded lengths do not apply to it.
        """
        if not keys or len(keys) != len(streams) or len(set(keys)) != len(keys):
            raise ValueError("one distinct match key per public stream required")
        if self._summary_tokens:
            return self._encode_rounds(keys, streams, decision_rounds, preuploaded_lengths,
                                       host_lengths, decoder_kv)
        if decision_rounds is not None:
            raise ValueError("decision rounds belong to a round-summary actor")
        targets = [s.prefix + 1 for s in streams]
        if preuploaded_lengths is not None:
            if host_lengths != tuple(n - 1 for n in targets):
                raise ValueError("uploaded host lengths must match stream order and prefixes")
            if (preuploaded_lengths.shape != (len(streams),)
                    or preuploaded_lengths.dtype != torch.long
                    or preuploaded_lengths.device != self._prototype.device):
                raise ValueError("uploaded lengths must be int64 [streams] on the actor device")
        elif host_lengths is not None:
            raise ValueError("host lengths require an uploaded lengths tensor")
        entries = self._extend(keys, streams, targets)
        # Power-of-two shapes reduce allocator churn without truncating history.
        size = self._memory_size(max(targets))
        memory, pos_seat, pos_round, decoder_kv = self._gather_outputs(
            entries, size, decoder_kv=decoder_kv)
        device = memory.device
        metadata = StreamBatch(torch.empty(len(entries), 0, TOKEN_DIM, dtype=torch.uint8, device=device),
                               torch.empty(len(entries), 0, dtype=torch.long, device=device),
                               torch.empty(len(entries), 0, dtype=torch.long, device=device),
                               preuploaded_lengths if preuploaded_lengths is not None else
                               torch.tensor([n - 1 for n in targets], device=device),
                               pos_seat=pos_seat, pos_round=pos_round, decoder_kv=decoder_kv)
        return metadata, memory

    def _encode_rounds(self, keys, streams, rounds, preuploaded_lengths, host_lengths,
                       decoder_kv: bool) -> tuple[StreamBatch, Tensor]:
        if rounds is None or len(rounds) != len(keys):
            raise ValueError("a round-summary cache needs the decision round of every stream")
        if preuploaded_lengths is not None or host_lengths is not None:
            raise ValueError("round-summary contexts have their own lengths; none can be supplied")
        self.refresh_weights()
        entries = self._extend_rounds(keys, streams, rounds)
        effective = np.asarray([self._effective_prefix(e) for e in entries], np.int64)
        memory, pos_seat, pos_round, kv, grid_kv = self._gather_context(
            entries, self._memory_size(int(effective.max()) + 1), decoder_kv=decoder_kv)
        device = memory.device
        (context_prefix,) = upload_arrays((effective,), device)
        empty = torch.empty(len(entries), 0, dtype=torch.long, device=device)
        return StreamBatch(torch.empty(len(entries), 0, TOKEN_DIM, dtype=torch.uint8, device=device),
                           empty, empty.clone(), context_prefix, pos_seat=pos_seat,
                           pos_round=pos_round, decoder_kv=kv,
                           context_prefix=context_prefix, grid_kv=grid_kv), memory

    def _extend(self, keys: list[tuple[int, int]], streams: list[PublicStream],
                targets: list[int]) -> list[Entry]:
        """The streams' entries, encoded up to ``targets`` positions (BOS included)."""
        self.refresh_weights()
        entries = [self._entry(key, stream) for key, stream in zip(keys, streams)]
        while any(e.length < n for e, n in zip(entries, targets)):
            indices = [i for i, (e, n) in enumerate(zip(entries, targets)) if e.length < n]
            self._append([entries[i] for i in indices],
                         [min(self.chunk_size, targets[i] - entries[i].length) for i in indices])
            self.appends += 1
        return entries

    @torch.no_grad()
    def prefill(self, keys: list[tuple[int, int]], streams: list[PublicStream],
                decision_rounds: list[int] | None = None) -> int:
        """Bring the streams' entries up to date without building the padded
        memory ``encode`` returns. Returns the number of append passes.

        After a weight change every entry is rebuilt from BOS. Doing that for
        all streams here takes one pass per prefill chunk; left to ``encode``,
        each later call would run its own chunk passes for the streams it is
        the first to touch. The entries hold the same function of the same
        tokens either way; only the batch each token is encoded in differs.
        """
        if len(keys) != len(streams) or len(set(keys)) != len(keys):
            raise ValueError("one distinct match key per public stream required")
        if not keys:
            return 0
        before = self.appends
        if self._summary_tokens:
            if decision_rounds is None or len(decision_rounds) != len(keys):
                raise ValueError("a round-summary cache needs the decision round of every stream")
            self.refresh_weights()
            self._extend_rounds(keys, streams, decision_rounds)
        else:
            self._extend(keys, streams, [s.prefix + 1 for s in streams])
        return self.appends - before

    def _memory_size(self, longest: int) -> int:
        """Padded length of the memory ``encode`` returns for ``longest`` positions."""
        return bucket(longest)

    def _gather_memory(self, entries: list[Entry], size: int) -> Tensor:
        """``[len(entries), size, width]`` top-layer memory, zero past each length,
        in storage independent of the cache."""
        if all(entry.capacity >= size for entry in entries):
            # Padding in each cache stays zero. stack also keeps the returned
            # snapshot independent of later appends, including a single stream.
            return torch.stack([entry.memory[:size] for entry in entries])
        memory = self._prototype.new_zeros(len(entries), size, self.actor.config.width)
        for i, entry in enumerate(entries):
            memory[i, :entry.length].copy_(entry.memory[:entry.length])
        return memory

    def _gather_pos(self, entries: list[Entry], size: int) -> tuple[Tensor, Tensor]:
        """``([len(entries), size], [len(entries), size])`` uint8 position arrays."""
        if all(entry.capacity >= size for entry in entries):
            return (
                torch.stack([entry.pos_seat[:size] for entry in entries]),
                torch.stack([entry.pos_round[:size] for entry in entries]),
            )
        device = self._prototype.device
        pos_seat = torch.zeros((len(entries), size), dtype=torch.uint8, device=device)
        pos_round = torch.zeros((len(entries), size), dtype=torch.uint8, device=device)
        for i, entry in enumerate(entries):
            pos_seat[i, :entry.length].copy_(entry.pos_seat[:entry.length])
            pos_round[i, :entry.length].copy_(entry.pos_round[:entry.length])
        return pos_seat, pos_round

    def _gather_outputs(self, entries: list[Entry], size: int, *, decoder_kv: bool = True
                        ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
        memory = self._gather_memory(entries, size)
        if not self._track_pos:
            return memory, None, None, None
        pos_seat, pos_round = self._gather_pos(entries, size)
        return memory, pos_seat, pos_round, None

    def _pack_keys_values(self, entries: list[Entry], counts: list[int], layer_index: int,
                          new_k: Tensor, new_v: Tensor, capacity: int
                          ) -> tuple[Tensor, Tensor]:
        if all(entry.capacity >= capacity for entry in entries):
            for i, (entry, count) in enumerate(zip(entries, counts)):
                start, end = entry.length, entry.length + count
                entry.keys[layer_index][:, start:end].copy_(new_k[i, :, :count])
                entry.values[layer_index][:, start:end].copy_(new_v[i, :, :count])
            # Unwritten cache positions stay zero, so stacking these views gives
            # exactly the old zero-filled packing without per-entry copy calls.
            keys = [entry.keys[layer_index][:, :capacity] for entry in entries]
            values = [entry.values[layer_index][:, :capacity] for entry in entries]
            if len(entries) == 1 and entries[0].capacity == capacity:
                return keys[0].unsqueeze(0), values[0].unsqueeze(0)
            return torch.stack(keys), torch.stack(values)
        cfg = self.actor.config
        packed_k = new_k.new_zeros(len(entries), cfg.heads, capacity, cfg.width // cfg.heads)
        packed_v = torch.zeros_like(packed_k)
        for i, (entry, count) in enumerate(zip(entries, counts)):
            start, end = entry.length, entry.length + count
            entry.keys[layer_index][:, start:end].copy_(new_k[i, :, :count])
            entry.values[layer_index][:, start:end].copy_(new_v[i, :, :count])
            packed_k[i, :, :end].copy_(entry.keys[layer_index][:, :end])
            packed_v[i, :, :end].copy_(entry.values[layer_index][:, :end])
        return packed_k, packed_v

    def _append(self, entries: list[Entry], counts: list[int]) -> None:
        self._require_actor_on_device()
        actor, cfg = self.actor, self.actor.config
        device, dtype = actor.bos.device, actor.bos.dtype
        width = max(counts)
        starts = [e.length for e in entries]
        ends = [s + n for s, n in zip(starts, counts)]
        for entry, end in zip(entries, ends):
            if entry.capacity < end:       # round-summary entries start small and grow
                self._grow_entry(entry, bucket(end))
        capacity = bucket(max(ends))
        events = append_events((entry.stream for entry in entries), starts, counts, width)
        start_rows = np.asarray(starts, np.int64)
        host_arrays = (*events, start_rows, np.asarray(ends, np.int64))
        if self._track_pos:
            host_arrays += events.positions(start_rows, counts, self._pos_limit)
        uploaded = upload_arrays(host_arrays, device)
        t, r, p, start_positions, end_positions = uploaded[:5]
        state = (actor.public(t.to(dtype)) + actor.round_embedding(r.clamp(0, cfg.max_rounds-1))
                 + actor.phase_embedding(p.clamp(0, 3)))
        for i, start in enumerate(starts):
            if start == 0:
                state[i, 0] = actor.bos[0, 0]
        position_table, key_positions = self._position_buffers(capacity)
        positions = start_positions[:, None] + key_positions[:width]
        state = state + position_table[positions.clamp(max=capacity-1)]
        allowed = ((key_positions[None, None] <= positions[:, :, None])
                   & (key_positions[None, None] < end_positions[:, None, None]))
        for layer_index, layer in enumerate(actor.stream.layers):
            q, new_k, new_v = project(layer, state)
            packed_k, packed_v = self._pack_keys_values(entries, counts, layer_index,
                                                       new_k, new_v, capacity)
            attended = F.scaled_dot_product_attention(q, packed_k, packed_v,
                                                      attn_mask=allowed[:, None], dropout_p=0.0)
            state = finish(layer, state, attended)
        if actor.stream.norm is not None:
            state = actor.stream.norm(state)
        state = actor.stream_norm(state)
        for i, (entry, count) in enumerate(zip(entries, counts)):
            entry.memory[entry.length:entry.length+count].copy_(state[i, :count])
            if self._track_pos:
                entry.pos_seat[entry.length:entry.length+count].copy_(uploaded[5][i, :count])
                entry.pos_round[entry.length:entry.length+count].copy_(uploaded[6][i, :count])
            entry.length += count
        self.encoded_tokens += sum(counts)


class ForkedHistoryCache:
    """Public KV cache for search branches that all extend one encoded root.

    The rows share one zero-padded ``[rows, heads, capacity, depth]`` store per
    layer (and one ``[rows, capacity, width]`` memory), so a step's append is one
    batched write per layer instead of per-row copies. Row ``i`` belongs to
    ``streams[i]``; each stream must begin with the root's encoded events. The
    attention inputs match ``BatchedHistoryCache`` exactly: positions past a
    row's length are zero and masked, and shapes use the same buckets.

    With round summaries, each row encodes only the root round. The completed
    rounds are read once from the root and shared until the search ends.
    """

    def __init__(self, root: BatchedHistoryCache, root_key: tuple[int, int],
                 streams: list[PublicStream]) -> None:
        source = root.entries[root_key]
        if source.length < 1:
            raise ValueError("the root entry must hold at least BOS")
        history = source.stream.stream if root._summary_tokens else source.stream
        events = source.start + source.length - 1
        if root._summary_tokens and history.generation != source.generation:
            raise ValueError("the root stream was reset after prefill")
        prefix = [a[:events] for a in history.arrays()]
        for stream in streams:
            if stream.prefix < events or any(
                    not np.array_equal(a[:events], b) for a, b in zip(stream.arrays(), prefix)):
                raise ValueError("a forked stream must extend the root's encoded events")
        self.root = root
        self._track_pos = root._track_pos
        self.streams = list(streams)
        self.lengths = np.full(len(streams), source.length, dtype=np.int64)
        self._past = 0
        if root._summary_tokens:
            self._signature = root.signature
            self._generations = [s.generation for s in streams]
            self.streams = [RoundStreamView(s, source.round, source.start) for s in streams]
            self._check_round(range(len(streams)))
            if source.round:
                # Snapshot BOS and the ordered summary ring before the live root
                # can reuse its slots. Only the decoder reads this shared prefix.
                bos = replace(source, length=1)
                self._past = root._effective_prefix(bos)
                self._prefix = root._gather_context([bos], self._past + 1)[:3]
        self.capacity = 0
        self.keys: list[Tensor] = []
        self.values: list[Tensor] = []
        self.memory: Tensor | None = None
        self.pos_seat: Tensor | None = None
        self.pos_round: Tensor | None = None
        self._grow(bucket(max(s.prefix + 1 for s in self.streams)), source)

    def _check_round(self, rows) -> None:
        for i in rows:
            view = self.streams[i]
            if view.generation != self._generations[i]:
                raise ValueError("a forked stream cannot be reset")
            if (view.rounds[self.lengths[i] - 1:] != view.round).any():
                raise ValueError("a forked stream must stay in the root round")

    def _grow(self, capacity: int, source: Entry | None = None) -> None:
        cfg, prototype = self.root.actor.config, self.root.actor.bos
        rows, depth = len(self.streams), cfg.width // cfg.heads
        keys = [prototype.new_zeros(rows, cfg.heads, capacity, depth) for _ in range(cfg.layers)]
        values = [prototype.new_zeros(rows, cfg.heads, capacity, depth) for _ in range(cfg.layers)]
        memory = prototype.new_zeros(rows, capacity, cfg.width)
        pos_seat = (torch.zeros((rows, capacity), dtype=torch.uint8, device=prototype.device)
                    if self._track_pos else None)
        pos_round = (torch.zeros((rows, capacity), dtype=torch.uint8, device=prototype.device)
                     if self._track_pos else None)
        if source is not None:
            n = source.length
            for target, part in zip(keys + values, source.keys + source.values):
                target[:, :, :n].copy_(part[:, :n].unsqueeze(0).expand(rows, -1, -1, -1))
            memory[:, :n].copy_(source.memory[:n].unsqueeze(0).expand(rows, -1, -1))
            if self._track_pos:
                pos_seat[:, :n].copy_(source.pos_seat[:n].unsqueeze(0).expand(rows, -1))
                pos_round[:, :n].copy_(source.pos_round[:n].unsqueeze(0).expand(rows, -1))
        else:
            n = self.capacity
            for target, part in zip(keys + values, self.keys + self.values):
                target[:, :, :n].copy_(part)
            memory[:, :n].copy_(self.memory)
            if self._track_pos:
                pos_seat[:, :n].copy_(self.pos_seat)
                pos_round[:, :n].copy_(self.pos_round)
        self.capacity, self.keys, self.values, self.memory = capacity, keys, values, memory
        self.pos_seat, self.pos_round = pos_seat, pos_round

    @torch.no_grad()
    def encode(self, rows: list[int]) -> tuple[StreamBatch, Tensor]:
        """``(metadata, memory)`` for ``rows`` in order, as ``BatchedHistoryCache.encode``."""
        self.root.refresh_weights()
        work = rows
        if self.root._summary_tokens:
            if self.root.signature != self._signature:
                raise RuntimeError("actor weights changed after the fork")
            # Advance each branch once even if it is read more than once.
            work = list(dict.fromkeys(rows))
            self._check_round(work)
        targets = np.asarray([self.streams[i].prefix + 1 for i in work], dtype=np.int64)
        longest = int(targets.max())
        if longest > self.capacity:
            self._grow(bucket(longest))
        index = np.asarray(work, dtype=np.int64)
        while True:
            pending = self.lengths[index] < targets
            if not pending.any():
                break
            chosen = index[pending]
            counts = np.minimum(self.root.chunk_size, targets[pending] - self.lengths[chosen])
            self._append(chosen, counts)
            self.root.appends += 1
        device = self.memory.device
        if self.root._summary_tokens:
            index = np.asarray(rows, dtype=np.int64)
            targets = self.lengths[index] + self._past
        selected = torch.as_tensor(index, device=device)
        size = bucket(longest + self._past)
        if self._past:
            def gather(local, prefix):
                out = local.new_zeros(len(rows), size, *local.shape[2:])
                out[:, :self._past + 1] = prefix
                out[:, self._past + 1:self._past + longest] = local[:, 1:longest].index_select(
                    0, selected)
                return out
            memory = gather(self.memory, self._prefix[0])
            pos_seat = gather(self.pos_seat, self._prefix[1])
            pos_round = gather(self.pos_round, self._prefix[2])
        else:
            memory = self.memory.index_select(0, selected)[:, :size]
            pos_seat = self.pos_seat.index_select(0, selected)[:, :size] if self._track_pos else None
            pos_round = self.pos_round.index_select(0, selected)[:, :size] if self._track_pos else None
        lengths = torch.as_tensor(targets - 1, device=device)
        metadata = StreamBatch(torch.empty(len(rows), 0, TOKEN_DIM, dtype=torch.uint8, device=device),
                               torch.empty(len(rows), 0, dtype=torch.long, device=device),
                               torch.empty(len(rows), 0, dtype=torch.long, device=device),
                               lengths, pos_seat=pos_seat, pos_round=pos_round,
                               context_prefix=lengths if self.root._summary_tokens else None)
        return metadata, memory

    def _append(self, rows: np.ndarray, counts: np.ndarray) -> None:
        actor, cfg = self.root.actor, self.root.actor.config
        device, dtype = actor.bos.device, actor.bos.dtype
        batch, width = len(rows), int(counts.max())
        starts = self.lengths[rows]
        ends = starts + counts
        capacity = bucket(int(ends.max()))
        events = append_events((self.streams[row] for row in rows), starts, counts, width)
        valid = np.arange(width)[None] < counts[:, None]
        write_rows = np.broadcast_to(rows[:, None], valid.shape)[valid]
        write_positions = (starts[:, None] + np.arange(width)[None])[valid]
        host_arrays = (*events, starts, ends, rows, write_rows,
                       write_positions, np.flatnonzero(valid))
        if self._track_pos:
            host_arrays += events.positions(starts, counts, self.root._pos_limit)
        uploaded = upload_arrays(host_arrays, device,
                                 packed=torch.device(device).type != "cpu")
        t, r, p, start_positions, end_positions, row_index, write_row, write_position, flat = uploaded[:9]
        state = (actor.public(t.to(dtype)) + actor.round_embedding(r.clamp(0, cfg.max_rounds-1))
                 + actor.phase_embedding(p.clamp(0, 3)))
        position_table, key_positions = self.root._position_buffers(capacity)
        positions = start_positions[:, None] + key_positions[:width]
        state = state + position_table[positions.clamp(max=capacity-1)]
        allowed = ((key_positions[None, None] <= positions[:, :, None])
                   & (key_positions[None, None] < end_positions[:, None, None]))
        for layer_index, layer in enumerate(actor.stream.layers):
            q, new_k, new_v = project(layer, state)
            for store, new in ((self.keys[layer_index], new_k), (self.values[layer_index], new_v)):
                store[write_row, :, write_position] = new.transpose(1, 2).reshape(
                    batch * width, cfg.heads, -1).index_select(0, flat)
            packed_k = self.keys[layer_index].index_select(0, row_index)[:, :, :capacity]
            packed_v = self.values[layer_index].index_select(0, row_index)[:, :, :capacity]
            attended = F.scaled_dot_product_attention(q, packed_k, packed_v,
                                                      attn_mask=allowed[:, None], dropout_p=0.0)
            state = finish(layer, state, attended)
        if actor.stream.norm is not None:
            state = actor.stream.norm(state)
        state = actor.stream_norm(state)
        self.memory[write_row, write_position] = state.reshape(batch * width, -1).index_select(0, flat)
        if self._track_pos:
            self.pos_seat[write_row, write_position] = uploaded[9].reshape(batch * width).index_select(0, flat)
            self.pos_round[write_row, write_position] = uploaded[10].reshape(batch * width).index_select(0, flat)
        self.lengths[rows] = ends
        self.root.encoded_tokens += int(counts.sum())
