"""Batched DanLM duplicate evaluation: many lockstep rounds per process, models on MPS.

    PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python -m eval.danlm.batched_arena \\
      duplicate --checkpoint CKPT.pt --deals 20000 --seed 2026111001 --tribute-fraction 0.5 \\
      --workers 4 --device mps --output out.json

Same deal set, seats, referee, mirror, divergence accounting and output layout
as ``eval.danlm.arena duplicate`` (its ``LockstepRound`` plays every round,
unchanged). What changes is only where the two networks run:

* Each worker process plays ``--slots`` rounds at once, one Python thread per
  round. A thread blocks at each network call. Threads run one at a time in
  slot order (baton passing, no GIL contention); once every unfinished round
  is blocked, all pending DanLM calls run as one batch and all of our
  policy's calls as another, on ``--device``.
* DanLM's ``TransformerQNetwork`` is evaluated with a per-agent key/value
  cache: its token history is append-only within a round and its attention is
  causal, so only new tokens are encoded. The computation calls DanLM's own
  submodules (embedding, norms, projections, MLPs); only their composition
  (pre-norm blocks, half-split RoPE, seat-token remapping, last-token readout,
  per-play hand MLP and Q head) is written here, measured against the
  original forward (``tests/test_danlm_batched_arena.py``). DanLM's code is
  not copied or modified.
* Our history policy uses ``SlabHistoryCache``: the computation of
  ``train.history_inference.BatchedHistoryCache`` with one storage slab per
  layer instead of per-stream tensors (far fewer device kernels per batch).
* Host-to-device copies are packed and non-blocking (``Uploader``); a
  blocking MPS upload would wait for all queued kernels.
* Exactness: a batched device result is used only when its best and second
  best scores differ by more than ``--tie-tolerance`` (relative to the best's
  magnitude, at least 1). Every closer decision is recomputed exactly as the
  scalar arena computes it (CPU, batch of one, DanLM's own forward or our
  full-prefix ``HistoryPolicy.act``) and that result is used. The counts are
  reported under ``evaluator``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any, Sequence

import numpy as np

# -- DanLM model on a device, with a per-agent key/value cache ---------------------


def _bucket(n: int, step: int = 64) -> int:
    return max(step, -(-n // step) * step)


class Uploader:
    """Host-to-device copies that do not wait for queued device work.

    A blocking MPS upload waits until every queued kernel has finished, so a
    batch that interleaves uploads and kernels runs serialized. Arrays are
    packed into one staging buffer (each field 8-byte aligned, dtypes and
    shapes kept) and copied with ``non_blocking=True``; the staging buffers
    stay referenced until ``release`` after the batch's results are read.
    """

    def __init__(self, device) -> None:
        import torch

        self.device = torch.device(device)
        self.keep: list = []

    def __call__(self, arrays: Sequence[np.ndarray], device=None, **_: Any) -> tuple:
        import torch

        device = torch.device(device) if device is not None else self.device
        tensors = [torch.from_numpy(np.ascontiguousarray(a)) for a in arrays]
        if device.type == "cpu":
            return tuple(tensors)
        layout, total = [], 0
        for t in tensors:
            start = (total + 7) // 8 * 8
            total = start + t.numel() * t.element_size()
            layout.append((start, total))
        host = torch.zeros(max(total, 8), dtype=torch.uint8)
        for t, (start, end) in zip(tensors, layout):
            if end > start:
                host[start:end].copy_(t.reshape(-1).view(torch.uint8))
        self.keep.append(host)
        uploaded = host.to(device, non_blocking=True)
        return tuple(uploaded[start:end].view(t.dtype).reshape(t.shape)
                     for t, (start, end) in zip(tensors, layout))

    def release(self) -> None:
        self.keep.clear()


class DanLMBatchedModel:
    """Batched, cached evaluation of a DanLM ``TransformerQNetwork``.

    ``forward(requests)`` takes ``(slot, tokens, lengths, hand, legal, self_abs)``
    tuples as DanLM's agent passes them to its model (batch of one each) and
    returns the requests' Q values concatenated on the device, with the sizes. ``slot`` names the
    calling agent's cache entry. An entry is reused only as far as the new
    token sequence (after DanLM's own seat remapping) extends the cached one.
    """

    def __init__(self, model: Any, device: str, slots: int, capacity: int = 512,
                 upload: "Uploader | None" = None) -> None:
        import torch

        cfg = model.cfg
        if cfg.n_query_heads != cfg.n_kv_heads:
            raise ValueError("grouped key/value heads are not supported")
        self.device = torch.device(device)
        self.upload = upload or Uploader(device)
        self.model = copy.deepcopy(model).to(self.device).eval()
        self.cfg = cfg
        self.heads, self.qk, self.vd = cfg.n_query_heads, cfg.qk_dim, cfg.v_dim
        self.layers = len(self.model.blocks)
        self.slots = slots
        self.capacity = 0
        self.keys: list = []
        self.values: list = []
        self.cached = [np.zeros(0, np.int64) for _ in range(slots)]
        self.encoded_tokens = 0
        self.requested_tokens = 0
        self._grow(capacity)

    def _grow(self, capacity: int) -> None:
        import torch

        keys = [torch.zeros(self.slots, self.heads, capacity, self.qk, device=self.device)
                for _ in range(self.layers)]
        values = [torch.zeros(self.slots, self.heads, capacity, self.vd, device=self.device)
                  for _ in range(self.layers)]
        if self.capacity:
            for new, old in zip(keys + values, self.keys + self.values):
                new[:, :, :self.capacity].copy_(old)
        self.keys, self.values, self.capacity = keys, values, capacity

    def forward(self, requests: Sequence[tuple]) -> tuple:
        import torch

        model, dev = self.model, self.device
        batch = len(requests)
        starts, counts, slot_ids, new_tokens = [], [], [], []
        for slot, tokens, lengths, hand, legal, self_abs in requests:
            length = int(lengths[0])
            seq = tokens[0, :length].numpy().astype(np.int64)
            # DanLM's forward turns absolute seat tokens 1..4 into seat tokens
            # relative to self_abs (measured: check-danlm compares the result).
            seat = (seq >= 1) & (seq <= 4)
            seq = np.where(seat, (seq - 1 - int(self_abs[0])) % 4 + 1, seq)
            old = self.cached[slot]
            start = 0
            if len(old) <= len(seq) and np.array_equal(old, seq[:len(old)]):
                start = len(old)
            start = min(start, length - 1)          # always encode the last token
            self.cached[slot] = seq
            starts.append(start)
            counts.append(length - start)
            slot_ids.append(slot)
            new_tokens.append(seq[start:])
        width = max(counts)
        ends = [s + n for s, n in zip(starts, counts)]
        longest = max(ends)
        if longest > self.capacity:
            self._grow(_bucket(longest, 512))
        if longest > self.model.rope_cos.shape[0]:
            raise ValueError("DanLM token sequence longer than its RoPE table")
        tok = np.zeros((batch, width), np.int64)
        pos = np.zeros((batch, width), np.int64)
        for b, (start, n, seq) in enumerate(zip(starts, counts, new_tokens)):
            tok[b, :n] = seq
            pos[b, :n] = start + np.arange(n)
            pos[b, n:] = start + n - 1          # padded queries repeat the last position
        valid = np.arange(width)[None] < np.asarray(counts)[:, None]
        flat_b = np.repeat(np.arange(batch), counts)
        flat_i = np.concatenate([np.arange(n) for n in counts])
        span = _bucket(longest)
        sizes = [int(r[4].shape[1]) for r in requests]
        legal_host = torch.cat([r[4][0] for r in requests]).numpy()
        hand_host = torch.cat([r[3] for r in requests]).numpy()
        (tok_t, pos_t, slots_t, flat_slot, flat_pos, flat_bt, flat_it, last, owner, legal,
         hand) = self.upload([tok, pos, np.asarray(slot_ids, np.int64),
                              np.asarray(slot_ids, np.int64)[flat_b], pos[valid], flat_b,
                              flat_i, np.asarray(counts, np.int64) - 1,
                              np.repeat(np.arange(batch), sizes), legal_host, hand_host])
        key_pos = torch.arange(span, device=dev)
        allowed = (key_pos[None, None] <= pos_t[:, :, None])[:, None]      # [B,1,W,span]
        cos = model.rope_cos[pos_t][:, None]                              # [B,1,W,half]
        sin = model.rope_sin[pos_t][:, None]
        half = self.qk // 2
        x = model.token_emb(tok_t)
        for index, block in enumerate(model.blocks):
            att = block.attn
            xn = block.attn_norm(x)
            q = att.q_proj(xn).view(batch, width, self.heads, self.qk).transpose(1, 2)
            k = att.k_proj(xn).view(batch, width, self.heads, self.qk).transpose(1, 2)
            v = att.v_proj(xn).view(batch, width, self.heads, self.vd).transpose(1, 2)
            q, k = att.q_norm(q), att.k_norm(k)
            q = torch.cat((q[..., :half] * cos - q[..., half:] * sin,
                           q[..., half:] * cos + q[..., :half] * sin), -1)
            k = torch.cat((k[..., :half] * cos - k[..., half:] * sin,
                           k[..., half:] * cos + k[..., :half] * sin), -1)
            store_k, store_v = self.keys[index], self.values[index]
            store_k[flat_slot, :, flat_pos] = k[flat_bt, :, flat_it]
            store_v[flat_slot, :, flat_pos] = v[flat_bt, :, flat_it]
            keys = store_k[:, :, :span].index_select(0, slots_t)
            values = store_v[:, :, :span].index_select(0, slots_t)
            scores = torch.matmul(q, keys.transpose(-1, -2)) * (1.0 / math.sqrt(self.qk))
            scores = scores.masked_fill(~allowed, float("-inf"))
            attended = torch.matmul(scores.softmax(-1), values)
            out = att.out_proj(attended.transpose(1, 2).reshape(batch, width, self.heads * self.vd))
            h = x + out
            x = h + block.ffn(block.ffn_norm(h))
        state = model.final_norm(x[torch.arange(batch, device=dev), last])      # [B,128]
        hand_emb = model.hand_mlp(torch.cat((hand[owner], legal), -1))
        q_values = model.q_head(torch.cat((state[owner], hand_emb), -1))[:, 0]
        self.encoded_tokens += int(sum(counts))
        self.requested_tokens += int(sum(int(r[2][0]) for r in requests))
        return q_values, sizes


# -- our history policy: public-stream key/value cache in one slab -----------------


class SlabHistoryCache:
    """``train.history_inference.BatchedHistoryCache`` with one storage slab per layer.

    Same computation as ``BatchedHistoryCache._append`` (the actor's own
    ``project``/``finish``, positions, masks and norms), but every slot's keys,
    values, memory and position ids live in ``[slots, ...]`` tensors, so an
    append pass costs a fixed number of kernels instead of several per stream.
    Slot ``i`` serves one public stream at a time; a new stream or a new
    generation of it (``PublicStream.reset``) clears the slot.
    """

    def __init__(self, actor: Any, slots: int, upload: Uploader, capacity: int = 256) -> None:
        from train.history_attention import validate

        validate(actor.stream)
        self.actor, self.slots, self.upload = actor, slots, upload
        cfg = actor.config
        self.track_pos = cfg.private_decoder_layers > 0
        # A round-summary actor (route A) is served for round 0 only: its context there is
        # BOS and the round's own events, exactly the whole-stream encoding this cache
        # keeps (``encode`` marks the contexts; later rounds raise in ``_queue_ours``).
        self.summary = cfg.round_summary_tokens > 0
        self.lengths = np.zeros(slots, np.int64)          # encoded positions, BOS included
        self.owner: list = [None] * slots
        self.capacity = 0
        self.keys: list = []
        self.values: list = []
        self.memory = None
        self.pos_seat = self.pos_round = None
        self._tables: dict[int, Any] = {}
        self.encoded_tokens = 0
        self._grow(capacity)

    def _grow(self, capacity: int) -> None:
        import torch

        cfg, proto = self.actor.config, self.actor.bos
        shape = (self.slots, cfg.heads, capacity, cfg.width // cfg.heads)
        keys = [proto.new_zeros(shape) for _ in range(cfg.layers)]
        values = [proto.new_zeros(shape) for _ in range(cfg.layers)]
        memory = proto.new_zeros(self.slots, capacity, cfg.width)
        pos = [torch.zeros(self.slots, capacity, dtype=torch.uint8, device=proto.device)
               for _ in range(2)] if self.track_pos else [None, None]
        n = self.capacity
        if n:
            for new, old in zip(keys + values, self.keys + self.values):
                new[:, :, :n].copy_(old)
            memory[:, :n].copy_(self.memory)
            if self.track_pos:
                pos[0][:, :n].copy_(self.pos_seat)
                pos[1][:, :n].copy_(self.pos_round)
        self.keys, self.values, self.memory = keys, values, memory
        self.pos_seat, self.pos_round = pos
        self.capacity = capacity

    def _table(self, span: int):
        from train.history_model import sinusoidal

        if span not in self._tables:
            proto = self.actor.bos
            self._tables[span] = sinusoidal(span, self.actor.config.width, proto.device, proto.dtype)
        return self._tables[span]

    def encode(self, slots: Sequence[int], streams: Sequence[Any], slots_t: Any,
               lengths_t: Any) -> tuple[Any, Any]:
        """``(StreamBatch, memory)`` as ``BatchedHistoryCache.encode`` returns them.

        ``slots_t`` and ``lengths_t`` are the slot ids and stream prefixes,
        already on the device (int64 ``[B]``).
        """
        import torch
        from train.history_inference import bucket
        from train.history_model import StreamBatch
        from train.public_history import TOKEN_DIM

        targets = np.asarray([s.prefix + 1 for s in streams], np.int64)
        reset = []
        for slot, stream, target in zip(slots, streams, targets):
            key = (id(stream), stream.generation)
            if self.owner[slot] != key or self.lengths[slot] > target:
                self.owner[slot] = key
                self.lengths[slot] = 0
                reset.append(slot)
        size = bucket(int(targets.max()))
        if size > self.capacity:
            self._grow(size)
        if reset:
            (index,) = self.upload([np.asarray(reset, np.int64)])
            for t in (*self.keys, *self.values, self.memory, self.pos_seat, self.pos_round):
                if t is not None:
                    t.index_fill_(0, index, 0)
        pending = [i for i, (slot, target) in enumerate(zip(slots, targets))
                   if self.lengths[slot] < target]
        if pending:
            self._append([slots[i] for i in pending], [streams[i] for i in pending],
                         [int(targets[i]) for i in pending])
        memory = self.memory[:, :size].index_select(0, slots_t)
        pos_seat = pos_round = None
        if self.track_pos:
            pos_seat = self.pos_seat[:, :size].index_select(0, slots_t)
            pos_round = self.pos_round[:, :size].index_select(0, slots_t)
        device = memory.device
        meta = StreamBatch(torch.empty(len(slots), 0, TOKEN_DIM, dtype=torch.uint8, device=device),
                           torch.empty(len(slots), 0, dtype=torch.long, device=device),
                           torch.empty(len(slots), 0, dtype=torch.long, device=device),
                           lengths_t, pos_seat=pos_seat, pos_round=pos_round,
                           context_prefix=lengths_t if self.summary else None)
        return meta, memory

    def _append(self, slots: list[int], streams: list[Any], targets: list[int]) -> None:
        import torch
        import torch.nn.functional as F
        from train.history_attention import finish, project
        from train.history_decoder import POS_ROUND_LIMIT, compute_stream_pos_arrays
        from train.history_inference import bucket
        from train.public_history import TOKEN_DIM

        actor, cfg = self.actor, self.actor.config
        dtype = actor.bos.dtype
        n = len(slots)
        starts = self.lengths[slots].copy()
        counts = np.asarray(targets, np.int64) - starts
        width = int(counts.max())
        ends = starts + counts
        span = bucket(int(ends.max()))
        if span > self.capacity:
            self._grow(span)
        tokens = np.zeros((n, width, TOKEN_DIM), np.uint8)
        rounds = np.zeros((n, width), np.int64)
        phases = np.zeros((n, width), np.int64)
        ps_arr = np.zeros((n, width), np.uint8)
        pr_arr = np.zeros((n, width), np.uint8)
        for i, (stream, start, count) in enumerate(zip(streams, starts, counts)):
            begin = max(int(start) - 1, 0)
            offset = int(start == 0)              # the first new item is BOS
            count = int(count) - offset
            if count:
                end = begin + count
                tokens[i, offset:offset + count] = stream.tokens[begin:end]
                rounds[i, offset:offset + count] = stream.rounds[begin:end]
                phases[i, offset:offset + count] = stream.phases[begin:end]
                if self.track_pos:
                    ps, pr = compute_stream_pos_arrays(
                        tokens[i, offset:offset + count], rounds[i, offset:offset + count],
                        POS_ROUND_LIMIT if self.summary else cfg.max_rounds)
                    ps_arr[i, offset:offset + count] = ps
                    pr_arr[i, offset:offset + count] = pr
        valid = np.arange(width)[None] < counts[:, None]
        slot_arr = np.asarray(slots, np.int64)
        bos_rows = np.flatnonzero(starts == 0)
        (t, r, p, start_t, end_t, slot_t, write_slot, write_pos, flat, bos_t, ps_t,
         pr_t) = self.upload([tokens, rounds, phases, starts, ends, slot_arr,
                              np.broadcast_to(slot_arr[:, None], valid.shape)[valid],
                              (starts[:, None] + np.arange(width)[None])[valid],
                              np.flatnonzero(valid), bos_rows, ps_arr, pr_arr])
        state = (actor.public(t.to(dtype)) + actor.round_embedding(r.clamp(0, cfg.max_rounds - 1))
                 + actor.phase_embedding(p.clamp(0, 3)))
        if len(bos_rows):
            state[bos_t, 0] = actor.bos[0, 0]
        table = self._table(span)
        key_positions = torch.arange(span, device=state.device)
        positions = start_t[:, None] + key_positions[:width]
        state = state + table[positions.clamp(max=span - 1)]
        allowed = ((key_positions[None, None] <= positions[:, :, None])
                   & (key_positions[None, None] < end_t[:, None, None]))
        heads = cfg.heads
        for layer_index, layer in enumerate(actor.stream.layers):
            q, new_k, new_v = project(layer, state)
            for store, new in ((self.keys[layer_index], new_k), (self.values[layer_index], new_v)):
                store[write_slot, :, write_pos] = new.transpose(1, 2).reshape(
                    n * width, heads, -1).index_select(0, flat)
            packed_k = self.keys[layer_index][:, :, :span].index_select(0, slot_t)
            packed_v = self.values[layer_index][:, :, :span].index_select(0, slot_t)
            attended = F.scaled_dot_product_attention(q, packed_k, packed_v,
                                                      attn_mask=allowed[:, None], dropout_p=0.0)
            state = finish(layer, state, attended)
        if actor.stream.norm is not None:
            state = actor.stream.norm(state)
        state = actor.stream_norm(state)
        self.memory[write_slot, write_pos] = state.reshape(n * width, -1).index_select(0, flat)
        if self.track_pos:
            self.pos_seat[write_slot, write_pos] = ps_t.reshape(-1).index_select(0, flat)
            self.pos_round[write_slot, write_pos] = pr_t.reshape(-1).index_select(0, flat)
        self.lengths[slots] = ends
        self.encoded_tokens += int(counts.sum())


# -- per-group coordination ---------------------------------------------------------


class _Request:
    __slots__ = ("kind", "payload", "result")

    def __init__(self, kind: str, payload: Any) -> None:
        self.kind, self.payload, self.result = kind, payload, None


class Group:
    """Round threads that block at network calls; the coordinator runs the batches.

    Exactly one thread runs at a time (baton passing, so no thread waits on the
    GIL): ``release`` wakes the listed slots one after another, each running
    until it blocks in ``submit`` or finishes, and returns when all have. A
    batch therefore holds exactly one pending call per unfinished round, and
    the order of execution is fixed by the slot order.
    """

    def __init__(self, slots: int) -> None:
        self.events = [threading.Event() for _ in range(slots)]
        self.done = threading.Event()
        self.queue: list[int] = []
        self.pending: dict[int, _Request] = {}
        self.errors: list[BaseException] = []

    def _next(self) -> None:
        if self.queue:
            self.events[self.queue.pop()].set()
        else:
            self.done.set()

    def wait_turn(self, slot: int) -> None:
        event = self.events[slot]
        event.wait()
        event.clear()

    def submit(self, slot: int, kind: str, payload: Any) -> Any:
        request = _Request(kind, payload)
        self.pending[slot] = request
        self._next()
        self.wait_turn(slot)
        if isinstance(request.result, BaseException):
            raise request.result
        return request.result

    def finished(self) -> None:
        self._next()

    def release(self, slots: Sequence[int]) -> dict[int, _Request]:
        """Run ``slots`` (in order) to their next call; returns the new pending calls."""
        self.queue = list(reversed(slots))
        self.done.clear()
        self._next()
        self.done.wait()
        pending, self.pending = self.pending, {}
        return pending


# -- seat proxies -------------------------------------------------------------------


class DanLMModelProxy:
    """Stands in for ``agent._model``: play-shaped calls go to the group batch."""

    def __init__(self, model: Any, group: Group, slot: int, cache_slot: int) -> None:
        self._model, self._group, self._slot, self._cache_slot = model, group, slot, cache_slot

    def __call__(self, *args, **kwargs):
        if len(args) == 4 and set(kwargs) == {"self_abs"} and args[0].dim() == 2 \
                and args[0].shape[0] == 1 and args[3].dim() == 3 and args[3].shape[1] > 0:
            return self._group.submit(self._slot, "danlm",
                                      (self._cache_slot, *args, kwargs["self_abs"]))
        return self._model(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._model, name)


def _make_slot_policy(base_cls):
    class SlotHistoryPolicy(base_cls):
        """One round slot's ``HistoryPolicy``: own public stream, batched play decisions."""

        def __init__(self, actor, group: Group, slot: int, **kwargs) -> None:
            super().__init__(actor, **kwargs)
            self.group, self.slot = group, slot

        def select(self, engine, state, actions, rng) -> int:
            if not self.started:
                raise RuntimeError(f"{self.name}: select() before start_match()")
            self.verify_stream(state)
            self.decisions += 1
            if int(state.phase) != PLAY:
                if self.heuristic_tribute:
                    return engine.greedy(state)
                if len(actions) == 1:
                    return 0
            seat = int(state.to_move)
            obs = np.asarray(state.observation(seat), dtype=np.float32)
            cand = np.stack([engine.encode_action(a, state, seat) for a in actions])
            # For a move log: the candidates, and (set by the batch step when the actor is
            # steered) the index the unsteered model would have picked.
            self.last_actions, self.last_base = actions, None
            return self.group.submit(self.slot, "ours", (self, engine, state, actions, seat, obs,
                                                         cand, int(state.round_index)))
    return SlotHistoryPolicy


PLAY = None  # set by _worker_init (gd.Phase.Play)


# -- worker -------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _first_argmax_margin(values: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per segment: first index of the maximum and (best - second) / max(1, |best|).

    A one-candidate segment has margin inf (nothing to choose).
    """
    best = np.zeros(len(offsets) - 1, np.int64)
    margin = np.full(len(offsets) - 1, np.inf)
    for i in range(len(offsets) - 1):
        seg = values[offsets[i]:offsets[i + 1]]
        j = int(seg.argmax())
        best[i] = j
        if len(seg) > 1:
            top = float(seg[j])
            second = float(np.partition(seg, -2)[-2]) if np.isfinite(top) else top
            margin[i] = (top - second) / max(1.0, abs(top))
    return best, margin


def _worker_init(checkpoint: str, danlm_spec: str, device: str, slots: int,
                 tie_danlm: float, tie_ours: float, torch_threads: int,
                 wild_usage: str = "all", steer: tuple | None = None,
                 round_cls: type | None = None) -> None:
    import torch

    global PLAY
    import gd
    from eval.danlm import arena
    from eval.history_policy import HistoryPolicy
    from eval.policies import load_policy

    PLAY = int(gd.Phase.Play)
    torch.set_num_threads(torch_threads)
    cards, game, tribute, agents = arena.import_danzero()
    seats = arena.DanLMSeats(danlm_spec)
    base_model = seats.agents[0]._model
    max_seq_len = seats.agents[0]._max_seq_len
    policy = load_policy(checkpoint)                       # CPU: the scalar reference
    if not isinstance(policy, HistoryPolicy) or policy.sample:
        raise ValueError("the batched arena supports greedy history_ppo checkpoints only")
    group = Group(slots)
    cls = _make_slot_policy(HistoryPolicy)
    slot_policies, slot_danlm = [], []
    for slot in range(slots):
        p = cls(policy.actor, group, slot, name=policy.name,
                heuristic_tribute=policy.heuristic_tribute)
        slot_policies.append(p)
        holder = type("SlotDanLM", (), {})()
        holder.agents = []
        for seat in range(4):
            agent = agents.create_agent_from_model(base_model, "transformer", device="cpu",
                                                   max_seq_len=max_seq_len)
            # DanLM seats are 1/3 in leg a and 0/2 in leg b: two cache entries per slot.
            agent._model = DanLMModelProxy(base_model, group, slot, 2 * slot + seat // 2)
            holder.agents.append(agent)
        slot_danlm.append({"danlm": holder})
    upload = Uploader(device)
    # Deepcopy preserves the actor's evaluation loop-depth override as well as its weights.
    actor_dev = copy.deepcopy(policy.actor).to(device).eval()
    actor_dev.batched_private_attention = True
    if steer is not None:
        # (direction file, name, alpha): eval.steering. Both copies, so the exact CPU replay
        # of a near tie is steered like the batch.
        from eval.steering import load_direction, steer_actor

        direction = load_direction(steer[0], steer[1])
        steer_actor(policy.actor, direction, float(steer[2]))
        steer_actor(actor_dev, direction, float(steer[2]))
    policy_dev = HistoryPolicy(actor_dev, name=policy.name, device=device)
    cache = SlabHistoryCache(actor_dev, slots, upload)
    _W.update(arena=arena, group=group, policy=policy, slot_policies=slot_policies,
              slot_danlm=slot_danlm, danlm_model=base_model,
              danlm_dev=DanLMBatchedModel(base_model, device, 2 * slots, upload=upload),
              upload=upload, tie_danlm=tie_danlm, tie_ours=tie_ours,
              actor_dev=actor_dev, policy_dev=policy_dev, cache=cache, device=device,
              wild_usage=wild_usage, round_cls=round_cls or arena.LockstepRound,
              play_cache={},
              stats=dict(danlm_calls=0, danlm_replayed=0, danlm_batches=0, ours_calls=0,
                         ours_replayed=0, ours_batches=0, step_seconds=0.0,
                         step_cpu_seconds=0.0))


def _queue_ours(requests: list[_Request]):
    """Queue our batched device logits (no host wait).

    Returns ``(logits, offsets, base)``; ``base`` is the unsteered model's logits for the same
    candidates when the actor is steered (``eval.steering``), else None.
    """
    import torch

    cache, actor, upload = _W["cache"], _W["actor_dev"], _W["upload"]
    from train.history_model import DecisionInputs

    policies = [r.payload[0] for r in requests]
    if actor.config.round_summary_tokens > 0 and any(r.payload[7] for r in requests):
        raise ValueError("the DanLM arena serves a round-summary actor in round 0 only; "
                         "a decision of a later round needs the summaries of the finished rounds")
    streams = [p.stream for p in policies]
    slots = [p.slot for p in policies]
    sizes = [len(r.payload[3]) for r in requests]
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    prefix = np.asarray([s.prefix for s in streams], np.int64)
    # The arrays HistoryPolicy.batch_inputs would build, uploaded in one copy.
    match_index, prefix_t, seat, obs, cand, offsets_t, round_index, slots_t = upload([
        np.arange(len(requests), dtype=np.int64), prefix,
        np.asarray([r.payload[4] for r in requests], np.int64),
        np.stack([r.payload[5] for r in requests]),
        np.concatenate([r.payload[6] for r in requests]), offsets,
        np.asarray([r.payload[7] for r in requests], np.int64), np.asarray(slots, np.int64)])
    with torch.inference_mode():
        stream_batch, encoded = cache.encode(slots, streams, slots_t, prefix_t)
        inputs = DecisionInputs(streams=stream_batch, match_index=match_index, prefix=prefix_t,
                                obs=obs, seat=seat, cand=cand, offsets=offsets_t,
                                one_decision_per_stream=True, round_index=round_index)
        rank_out = actor.rank_out()
        state = actor.decision_states(encoded, inputs, rank_out=rank_out)
        rank_tokens = actor.rank_tokens(rank_out)
        logits = actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                        obs=inputs.obs, rank_tokens=rank_tokens)
        base = None
        if getattr(actor, "unsteered_state_fn", None) is not None:
            # Steering moves the decision state only; the rank tokens are unchanged.
            base = actor.candidate_logits(actor.unsteered_state, inputs.cand, inputs.offsets,
                                          rows=inputs.rows, obs=inputs.obs,
                                          rank_tokens=rank_tokens)
    return logits, offsets, base


def _run_step(danlm: list[_Request], ours: list[_Request]) -> None:
    """One batch per network for the pending calls; near ties replayed on the CPU."""
    import torch
    from eval.history_policy import HistoryPolicy

    stats = _W["stats"]
    t, c = time.perf_counter(), time.thread_time()
    with torch.no_grad():
        dq = _W["danlm_dev"].forward([r.payload for r in danlm]) if danlm else None
    ol = _queue_ours(ours) if ours else None
    if dq is not None:
        q_values, sizes = dq
        flat = q_values.cpu()
        offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        _, margin = _first_argmax_margin(flat.numpy(), offsets)
        for i, request in enumerate(danlm):
            if margin[i] <= _W["tie_danlm"]:
                _, tokens, lengths, hand, legal, self_abs = request.payload
                with torch.no_grad():
                    request.result = _W["danlm_model"](tokens, lengths, hand, legal,
                                                       self_abs=self_abs)
                stats["danlm_replayed"] += 1
            else:
                request.result = flat[offsets[i]:offsets[i + 1]].clone()[None]
        stats["danlm_calls"] += len(danlm)
        stats["danlm_batches"] += 1
    if ol is not None:
        logits, offsets, base = ol
        host = logits.cpu().numpy()
        if not np.isfinite(host).all():
            raise ValueError("policy must produce finite logits")
        best, margin = _first_argmax_margin(host, offsets)
        if base is not None:
            # What the unsteered model would play here; a statistic, so no exact tie replay.
            base_best, _ = _first_argmax_margin(base.cpu().numpy(), offsets)
            for i, request in enumerate(ours):
                request.payload[0].last_base = int(base_best[i])
        for i, request in enumerate(ours):
            if margin[i] <= _W["tie_ours"]:
                policy, engine, state, actions = request.payload[:4]
                inputs = HistoryPolicy.decision_inputs(policy, engine, state, actions)
                request.result = int(HistoryPolicy.act(policy, inputs)[0])
                stats["ours_replayed"] += 1
            else:
                request.result = int(best[i])
        stats["ours_calls"] += len(ours)
        stats["ours_batches"] += 1
    _W["upload"].release()
    stats["step_seconds"] += time.perf_counter() - t
    stats["step_cpu_seconds"] += time.thread_time() - c


def _record(item: dict, record) -> dict:
    return {"id": item["id"], "status": record.status, "seats": list(record.seats),
            "finish_order": record.finish_order, "rewards": record.rewards,
            "our_order": record.our_order, "our_returns": record.our_returns,
            "decisions": record.decisions, "tribute": record.tribute,
            "finish_snapshots": record.finish_snapshots, "failure": record.failure,
            "divergences": {"counts": record.divergences.counts,
                            "samples": record.divergences.samples}}


def _slot_thread(slot: int, items: list[dict], out: list) -> None:
    arena, group = _W["arena"], _W["group"]
    group.wait_turn(slot)
    try:
        for item in items:
            deal = arena.deal_from_json(item["deal"])
            rng = random.Random(item["seed"])
            rnd = _W["round_cls"](deal, tuple(item["seats"]), _W["slot_policies"][slot],
                                  _W["slot_danlm"][slot], rng, round_id=item["id"],
                                  wild_usage=_W["wild_usage"])
            # decode_play is a pure function of (level, row bytes): share decodes across rounds.
            rnd._play_cache = _W["play_cache"]
            row = _record(item, rnd.play())
            extra = getattr(rnd, "extra_record", None)   # a LockstepRound subclass may add fields
            if extra is not None:
                row.update(extra())
            out.append(row)
    except BaseException as error:  # surfaced by the coordinator
        group.errors.append(error)
    finally:
        group.finished()


def _run_items(items: list[dict]) -> tuple[list[dict], dict]:
    """Play ``items`` (arena round items) in this worker; returns records and stats."""
    group = _W["group"]
    slots = len(_W["slot_policies"])
    per_slot = [items[k::slots] for k in range(slots)]
    out: list[dict] = []
    live = [k for k in range(slots) if per_slot[k]]
    threads = [threading.Thread(target=_slot_thread, args=(k, per_slot[k], out), daemon=True)
               for k in live]
    for thread in threads:
        thread.start()
    pending = group.release(live)
    while pending:
        if group.errors:
            raise group.errors[0]
        order = sorted(pending)
        danlm = [pending[s] for s in order if pending[s].kind == "danlm"]
        ours = [pending[s] for s in order if pending[s].kind == "ours"]
        try:
            _run_step(danlm, ours)
        except BaseException as error:
            for request in pending.values():
                request.result = error
            group.release(order)
            raise
        pending = group.release(order)
    for thread in threads:
        thread.join()
    if group.errors:
        raise group.errors[0]
    stats = dict(_W["stats"])
    model = _W["danlm_dev"]
    stats.update(danlm_encoded_tokens=model.encoded_tokens,
                 danlm_requested_tokens=model.requested_tokens)
    return out, stats


# -- driver -------------------------------------------------------------------------


def run_duplicate(checkpoint: str, deals: int, seed: int, danlm_spec: str, workers: int,
                  tribute_fraction: float, *, device: str = "mps", slots: int = 64,
                  tie_danlm: float = 1e-4, tie_ours: float = 1e-4, torch_threads: int = 1,
                  bootstrap_samples: int = 2000, deal_offset: int = 0,
                  wild_usage: str = "all", steer: tuple | None = None,
                  round_cls: type | None = None, records_out: list | None = None) -> dict:
    """``eval.danlm.arena.run_duplicate`` with batched device inference (same report).

    ``steer`` is ``(direction file, name, alpha)`` for ``eval.steering`` (our seats play the
    steered actor); ``round_cls`` replaces ``LockstepRound`` with a subclass (it must be
    importable by the worker processes); ``records_out`` receives the per-round records.
    The standard evaluation passes none of them.
    """
    if wild_usage not in ("all", "minimal"):
        raise ValueError("wild_usage must be 'all' or 'minimal'")
    from eval.danlm import arena
    from eval.duplicate import deal_set_sha256
    from eval.inputs import danlm_inputs
    from infra.history_artifacts import engine_digest, sha256, source_identity

    if deals < 1 or deal_offset < 0:
        raise ValueError("positive deal count and nonnegative offset required")
    files = danlm_inputs(checkpoint, arena.danlm_root() / danlm_spec)
    deal_specs = arena.generate_deals(deal_offset + deals, seed, tribute_fraction)[deal_offset:]
    items = []
    for j, deal in enumerate(deal_specs):
        i = deal_offset + j
        payload = arena.deal_to_json(deal)
        items.append({"id": f"deal-{j}/a", "deal": payload, "seed": seed + i,
                      "seats": ["ours", "danlm", "ours", "danlm"]})
        items.append({"id": f"deal-{j}/b", "deal": payload, "seed": seed + i,
                      "seats": ["danlm", "ours", "danlm", "ours"]})
    started = time.monotonic()
    args = (checkpoint, danlm_spec, device, slots, tie_danlm, tie_ours, torch_threads, wild_usage,
            steer, round_cls)
    if workers <= 1:
        _worker_init(*args)
        records, stats = _run_items(items)
        stats_list = [stats]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # Stride across interleaved legs; with two workers all A and B legs split apart.
        chunks = [items[w::workers] for w in range(workers)]
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker_init,
                                 initargs=args) as pool:
            results = list(pool.map(_run_items, chunks))
        records = [r for part, _ in results for r in part]
        stats_list = [s for _, s in results]
    elapsed = time.monotonic() - started
    if records_out is not None:
        records_out.extend(records)
    scores = arena.score_duplicate(records, len(deal_specs), seed, bootstrap_samples)
    from eval.policies import load_policy

    policy = load_policy(checkpoint)
    totals = {k: sum(s[k] for s in stats_list) for k in stats_list[0]}
    summary = {"mode": "duplicate", "checkpoint": checkpoint, "checkpoint_name": policy.name,
               "checkpoint_id": getattr(policy, "checkpoint_id", None),
               "policy_id": policy.policy_id, "referee": "DanLM", "engine_digest": engine_digest(),
               **{key: file.digest() for key, file in files.items()},
               "danlm": danlm_spec, "deals": deals, "seed": seed,
               "tribute_fraction": tribute_fraction,
               "wild_usage": wild_usage,
               "deal_set_sha256": deal_set_sha256(deal_specs),
               "source_sha256": source_identity()["source_sha256"],
               "elapsed_seconds": elapsed, **scores,
               "divergences": arena.merge_divergences(records),
               "reading": "levels_per_round is our team's mean net level gain per round over "
                          "both legs of each deal (DanLM's engine scores); round_win_rate is "
                          "the fraction of legs whose first finisher is on our team, DanLM's "
                          "single-round metric; per_deal holds both legs of every deal, "
                          "excluded ones included, for eval.paired",
               "evaluator": {"backend": "eval.danlm.batched_arena", "device": device,
                             "workers": workers, "slots_per_worker": slots,
                             "tie_tolerance_danlm": tie_danlm, "tie_tolerance_ours": tie_ours,
                             "torch_threads": torch_threads,
                             "deal_offset": deal_offset, **totals,
                             "note": "decisions whose relative top-two margin is within the "
                                     "tie tolerance "
                                     "are recomputed exactly as eval.danlm.arena does (CPU, "
                                     "batch of one); the replayed counts are listed here"}}
    if steer is not None:
        summary["steer"] = {"directions": str(steer[0]), "name": steer[1], "alpha": float(steer[2]),
                            "directions_sha256": sha256(Path(steer[0]))}
    if deal_offset:
        summary["deal_set_note"] = (f"deals {deal_offset}..{deal_offset + deals - 1} of the "
                                    "seed's sequence; per_deal 'deal' indices are relative")
    return summary


def main(argv: list[str] | None = None) -> None:
    from eval.danlm import arena

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("duplicate")
    p.add_argument("--checkpoint", required=True, help="a greedy history_ppo checkpoint")
    p.add_argument("--danlm", default=arena.DEFAULT_DANLM_CHECKPOINT)
    p.add_argument("--deals", type=int, default=400)
    p.add_argument("--seed", type=int, default=20260928)
    p.add_argument("--tribute-fraction", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--slots", type=int, default=64, help="concurrent rounds per worker")
    p.add_argument("--device", default="mps")
    p.add_argument("--tie-tolerance", type=float, default=1e-4,
                   help="relative top-two margin at or below which a decision (either "
                        "network) is replayed exactly on the CPU")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--wild-usage", choices=("all", "minimal"), default="all",
                   help="canonical wild-card enumeration for our seats")
    p.add_argument("--deal-offset", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.device == "mps":
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")
    report = run_duplicate(args.checkpoint, args.deals, args.seed, args.danlm, args.workers,
                           args.tribute_fraction, device=args.device, slots=args.slots,
                           tie_danlm=args.tie_tolerance, tie_ours=args.tie_tolerance,
                           torch_threads=args.torch_threads,
                           deal_offset=args.deal_offset,
                           wild_usage=args.wild_usage)
    report["danlm_root"] = str(arena.danlm_root())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("divergences", "per_deal", "excluded_deal_ids")}, indent=2))
    print("divergence counts:", json.dumps(report["divergences"]["counts"], indent=2))
    print("written", output)


if __name__ == "__main__":
    main()
