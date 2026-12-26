"""Share frozen router projections or the full snapshot stack within one device.

Router-only mode remaps matrix lookups. Full mode uses physical slots in
each private layout. The learner has a distinct
position for each rank and every learner rewrite is local. No KV, activation,
history, observation, assignment or optimizer storage is exchanged here.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, TYPE_CHECKING
import weakref

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor

from train.population.weights import snapshot_weights, weights_digest
from train.history_shared_reduce import _ipc_buffer, _open

if TYPE_CHECKING:
    from train.history_shared_reduce import SharedGpuReducer
    from train.history_snapshot_weights import SnapshotHeads

Key = tuple[int, str]


def _matrices(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Only tiled linears. Keep scales, biases and the final dot product local."""
    return {k: v for k, v in values.items() if k.startswith("cr.") and k.endswith(".weight")
            and v.ndim == 2 and v.size(0) > 1}


def _plan(previous: dict[Key, int], owned: list[list[Key]], local: list[int]
          ) -> tuple[dict[Key, int], dict[Key, int]]:
    writers: dict[Key, int] = {}
    for rank in local:
        for key in owned[rank]:
            writers.setdefault(key, rank)
    # Positions [0, number of ranks) belong to the current learners. No
    # existing device slot can move while another rank still caches its index.
    slots = {k: v for k, v in previous.items() if k in writers}
    used = set(slots.values())
    available = (i for i in range(len(local), len(local) + len(writers)) if i not in used)
    for key in sorted(writers):
        if key not in slots:
            slots[key] = next(available)
    return slots, writers


def _signature(model, full: bool = False) -> tuple:
    if full:
        return tuple((id(p), p._version, p.data_ptr(), p.dtype, p.device, p.requires_grad)
                     for p in (*model.parameters(), *model.buffers()))
    return tuple((id(p), p._version, p.data_ptr(), p.dtype, p.device)
                 for p in model.candidate_router.parameters())


def _layout(matrices: dict[str, torch.Tensor], capacity: int,
            flat: torch.Tensor | None = None) -> tuple[int, dict[str, torch.Tensor]]:
    """One IPC allocation per GPU with the same strides as router_columns."""
    offset = 0
    table = {}
    for name, value in sorted(matrices.items()):
        if value.dtype != torch.float32:
            raise ValueError("shared projections require FP32 tensors")
        size = capacity * value.numel()
        if flat is not None:
            data = flat.narrow(0, offset, size)
            if (name.startswith("cr.") and name.endswith(".weight")
                    and value.shape in ((384, 384), (768, 384), (1536, 384), (384, 1536))):
                n, k = value.shape
                table[name] = data.view(capacity, k, n).transpose(1, 2)
            else:
                table[name] = data.view(capacity, *value.shape)
        offset += (size + 63) // 64 * 64
    if not offset or (flat is not None and flat.numel() != offset):
        raise ValueError("invalid shared projection storage")
    return offset, table


class SharedRouter:
    """An IPC allocation and the current rank's private control information."""

    def __init__(self, reducer: SharedGpuReducer, *, reserve_slots: bool = False,
                 full: bool = False, decoder_graph: bool = False) -> None:
        self.full = full
        self.decoder_graph = decoder_graph
        self.current = None
        self.reducer = reducer
        self.reserve_slots = reserve_slots
        self.learner = reducer.local.index(reducer.rank)
        self.capacity = 0
        self.flat: torch.Tensor | None = None
        self.table: dict[str, torch.Tensor] = {}
        self.index: torch.Tensor | None = None
        self.slots: dict[Key, int] = {}
        self.seen: dict[int, tuple] = {}
        self.writes = self.allocations = 0
        self.prepare_seconds: dict[str, float] = {}

    def _check(self, population) -> list[Key]:
        live = {}
        for identity, actor in population.models.items():
            sha = population.metadata[identity]["sha256"]
            signature = _signature(actor, self.full)
            previous = self.seen.get(identity)
            if previous is None or previous[0]() is not actor:
                tensors = (*actor.parameters(), *actor.buffers()) if self.full else actor.parameters()
                if (identity <= 0 or any(p.device.type != "cpu" or p.requires_grad for p in tensors)
                        or weights_digest(snapshot_weights(actor)) != sha):
                    raise RuntimeError("expected a verified frozen CPU policy")
            elif previous[1:] != (sha, signature):
                raise RuntimeError("a frozen shared router was changed")
            live[identity] = weakref.ref(actor), sha, signature
        self.seen = live
        return [(i, value[1]) for i, value in live.items()]

    def _release(self, heads: SnapshotHeads | None) -> None:
        if self.flat is None:
            return
        torch.cuda.synchronize(self.reducer.device)
        if heads is not None:
            if self.full:
                heads._invalidate()  # drop every borrowed span before IPC teardown
            else:
                heads._drop_graphs()
        self.table.clear()
        if not self.reducer.is_leader:
            self.flat = None
        dist.barrier()
        self.flat = None
        torch.cuda.ipc_collect()

    def _allocate(self, heads, matrices, capacity: int) -> None:
        self._release(heads)
        r = self.reducer
        size, _ = _layout(matrices, capacity)
        handles: list[Any] = [None] * r.world_size
        exports = {}
        if r.is_leader:
            self.flat = _ipc_buffer(size, r.device)
            torch.cuda.synchronize(r.device)
            exports = {peer: reduce_tensor(self.flat) for peer in r.local[1:]}
        dist.all_gather_object(handles, exports)
        if not r.is_leader:
            self.flat = _open(handles[r.leader][r.rank])
        if self.flat.device != r.device or self.flat.dtype != torch.float32:
            raise RuntimeError("unexpected device or dtype for shared router")
        _, self.table = _layout(matrices, capacity, self.flat)
        if not self.full:
            mapping = torch.zeros(capacity, device=r.device, dtype=torch.int32)
            if self.index is not None:
                mapping[:self.capacity].copy_(self.index)
            self.index = mapping
        self.capacity = capacity
        self.allocations += 1

    def _write(self, slot: int, values: dict[str, torch.Tensor]) -> None:
        for name, target in self.table.items():
            value = values[name]
            if value.dtype != target.dtype or value.shape != target.shape[1:]:
                raise ValueError("shared projection shape or dtype mismatch")
            # Frozen CPU weights stay immutable through the final device
            # fence in prepare. Avoid a host wait after every H2D copy.
            target[slot].copy_(value, non_blocking=True)
        self.writes += 1

    def _values(self, actor):
        from train.history_snapshot_weights import _stack_values, _router_values
        if self.full:
            return _stack_values(actor, encoder=True, decoder_graph=self.decoder_graph)
        return _router_values(actor)

    @torch.no_grad()
    def prepare(self, population, heads: SnapshotHeads | None) -> None:
        """Collectively install the resident history before the first decision."""
        from train.history_snapshot_weights import RESERVED_SLOTS

        r = self.reducer
        # No peer can overwrite a previously exported projection until every
        # consumer is done with its old stream. All devices resize together.
        start = perf_counter()
        local = self._check(population)
        checked = perf_counter()
        owned: list[Any] = [None] * r.world_size
        torch.cuda.synchronize(r.device)
        dist.all_gather_object(owned, local)
        need = max(len(group) + len({k for rank in group for k in owned[rank]})
                   for group in r.groups.values())
        slots, writers = _plan(self.slots, owned, r.local)
        growing = need > self.capacity
        planned = perf_counter()
        if growing:
            matrices = self._values(population.actor)
            if not self.full:
                matrices = _matrices(matrices)
            if self.reserve_slots:
                need = max(need, RESERVED_SLOTS)
            self._allocate(heads, matrices, ((need + 7) // 8) * 8)
            # The collector normally evicts its learner before PPO. Consecutive
            # collections can also keep an unchanged, trusted logical slot.
            # A new allocation has no copy of that rank's matrix yet.
            if not self.full and heads is not None and 0 in heads.slots:
                self._write(self.learner, matrices)
        allocated = perf_counter()
        if self.full:
            # Dense fallback kernels may read padding. Finish all rank-owned
            # learner writes before releasing any reader, even on other streams.
            current = _signature(population.actor, True)
            if growing or heads is None or 0 not in heads.slots or current != self.current:
                self._write(self.learner, matrices if growing else self._values(population.actor))
            self.current = current
            if heads is not None:
                # A replacement model may reuse an identity with a different
                # digest. Never let its predecessor hit the local slot cache.
                for identity, record in list(heads.slots.items()):
                    if identity and (identity not in population.models
                                     or record.actor() is not population.models[identity]):
                        del heads.slots[identity]
        for key, rank in writers.items():
            if rank == r.rank and (growing or key not in self.slots):
                self._write(slots[key], self._values(population.models[key[0]]))
        self.slots = slots
        torch.cuda.synchronize(r.device)
        written = perf_counter()
        dist.barrier()
        self.prepare_seconds = dict(check=checked - start, plan=planned - checked,
                                    allocate=allocated - planned if growing else 0.,
                                    write=written - allocated, wait=perf_counter() - written)

    def _slot(self, identity: int, actor) -> int:
        if identity == 0:
            if self.full and _signature(actor, True) != self.current:
                raise RuntimeError("learner changed after shared snapshot preparation")
            return self.learner
        live = self.seen.get(identity)
        if live is None or live[0]() is not actor or _signature(actor, self.full) != live[2]:
            raise RuntimeError("unexpected frozen router during collection")
        return self.slots[identity, live[1]]

    def bind(self, index: int, identity: int, actor, values: dict[str, torch.Tensor]) -> None:
        """Bind one logical slot. Called under the ordinary slot invalidation guard."""
        slot = self._slot(identity, actor)
        if identity == 0:
            self._write(slot, values)
        self.index[index].fill_(slot)

    def close(self, heads: SnapshotHeads | None) -> None:
        self._release(heads)
        self.index = None
        self.slots.clear()
        self.seen.clear()
        self.current = None
        self.capacity = 0
