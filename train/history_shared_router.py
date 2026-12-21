"""Share immutable router projections within one device during collection.

Ranks still build their ordinary local slot and candidate layout. Only matrix
lookups in the grouped router use the second index. By default each rank has
its own learner position. Sharing it requires rechecking all projections at
every collection. No KV, activation, history, observation, assignment or
optimizer storage is exchanged here.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
import weakref

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor

from train.history_population import snapshot_weights, weights_digest
from train.history_shared_reduce import _ipc_buffer, _open

if TYPE_CHECKING:
    from train.history_shared_reduce import SharedGpuReducer
    from train.history_snapshot_batch import SnapshotHeads

Key = tuple[int, str]


HEAD_WEIGHTS = frozenset({"t0_w", "t1_w", "bg.readers_w", "bg.to_state_w", "rk.op_w"} | {
    f"rk.{i}_{name}_w" for i in range(4) for name in ("qkv", "ao", "f0", "f1")})


def _head_weights(actor) -> dict[str, torch.Tensor]:
    """Non-router matrix views in the existing [input, output] stacked format."""
    rank = actor.rank_encoder
    values = {"t0_w": actor.trunk[0].weight.t(), "t1_w": actor.trunk[2].weight.t(),
              "bg.readers_w": actor.grid.readers.weight.t(), "bg.to_state_w": actor.grid.to_state.weight.t(),
              "rk.op_w": rank.out_proj.weight.t()}
    for i, layer in enumerate(rank.layers):
        for name, linear in (("qkv", layer.qkv), ("ao", layer.attn_out),
                             ("f0", layer.ffn[0]), ("f1", layer.ffn[2])):
            values[f"rk.{i}_{name}_w"] = linear.weight.t()
    if values.keys() != HEAD_WEIGHTS:
        raise ValueError("unexpected shared head projections")
    return values


def _matrices(values: dict[str, torch.Tensor], *, heads: bool = False) -> dict[str, torch.Tensor]:
    """Only tiled linears. Keep scales, biases and the final dot product local."""
    return {k: v for k, v in values.items()
            if (k.startswith("cr.") and k.endswith(".weight") and v.ndim == 2 and v.size(0) > 1)
            or (heads and k in HEAD_WEIGHTS)}


def _plan(previous: dict[Key, int], owned: list[list[Key]], local: list[int], *,
          share_learner: bool = False
          ) -> tuple[dict[Key, int], dict[Key, int]]:
    writers: dict[Key, int] = {}
    for rank in local:
        for key in owned[rank]:
            writers.setdefault(key, rank)
    # No existing device slot can move while another rank caches its index.
    start = 1 if share_learner else len(local)
    slots = {k: v for k, v in previous.items() if k in writers}
    used = set(slots.values())
    available = (i for i in range(start, start + len(writers)) if i not in used)
    for key in sorted(writers):
        if key not in slots:
            slots[key] = next(available)
    return slots, writers


def _signature(model) -> tuple:
    return tuple((id(p), p._version, p.data_ptr(), p.dtype, p.device)
                 for p in model.candidate_router.parameters())


def _layout(matrices: dict[str, torch.Tensor], capacity: int,
            flat: torch.Tensor | None = None) -> tuple[int, dict[str, torch.Tensor]]:
    """One IPC allocation per GPU with the same strides as router_columns."""
    offset = 0
    table = {}
    for name, value in sorted(matrices.items()):
        if value.ndim != 2 or value.dtype != torch.float32:
            raise ValueError("shared projections require FP32 matrices")
        n, k = value.shape
        size = capacity * n * k
        if flat is not None:
            data = flat.narrow(0, offset, size)
            if (n, k) in ((384, 384), (768, 384), (1536, 384), (384, 1536)):
                table[name] = data.view(capacity, k, n).transpose(1, 2)
            else:
                table[name] = data.view(capacity, n, k)
        offset += (size + 63) // 64 * 64
    if not offset or (flat is not None and flat.numel() != offset):
        raise ValueError("invalid shared projection storage")
    return offset, table


class SharedRouter:
    """An IPC allocation and the current rank's private control information."""

    def __init__(self, reducer: SharedGpuReducer, *, reserve_slots: bool = False,
                 trim_growth: bool = False, share_learner: bool = False,
                 head_weights: bool = False) -> None:
        self.reducer = reducer
        self.reserve_slots = reserve_slots
        self.trim_growth = trim_growth
        self.growth_trims = 0
        self.share_learner = share_learner
        self.head_weights = head_weights
        self.learner = 0 if share_learner else reducer.local.index(reducer.rank)
        self.learner_checks = 0
        self._verified_actor = None
        self.capacity = 0
        self.flat: torch.Tensor | None = None
        self.table: dict[str, torch.Tensor] = {}
        self.index: torch.Tensor | None = None
        self.slots: dict[Key, int] = {}
        self.seen: dict[int, tuple] = {}
        self.writes = self.allocations = 0

    def _check(self, population) -> list[Key]:
        live = {}
        for identity, actor in population.models.items():
            sha = population.metadata[identity]["sha256"]
            signature = _signature(actor)
            previous = self.seen.get(identity)
            if previous is None or previous[0]() is not actor:
                if (identity <= 0 or any(p.device.type != "cpu" or p.requires_grad
                                        for p in actor.parameters())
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
            heads._drop_graphs()
        self.table.clear()
        if not self.reducer.is_leader:
            self.flat = None
        dist.barrier()
        self.flat = None
        torch.cuda.ipc_collect()

    def _allocate(self, heads, matrices, capacity: int) -> None:
        r = self.reducer
        trim = self.trim_growth and r.is_leader and self.flat is not None
        self._release(heads)
        if trim:
            # Peers released their imports before the barrier. Only the exporter
            # can return the old block. A larger table cannot reuse it, and a
            # smaller allocation may split it and pin the remainder until exit.
            torch.cuda.empty_cache()
            torch.cuda.synchronize(r.device)
            self.growth_trims += 1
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
            target[slot].copy_(value)
        self.writes += 1

    def _projections(self, actor) -> dict[str, torch.Tensor]:
        from train.history_snapshot_batch import _router_values

        values = _matrices(_router_values(actor))
        if self.head_weights:
            values.update(_head_weights(actor))
        return values

    def dense_weight(self, name: str, span: int) -> torch.Tensor:
        """Materialize one original dense baddbmm operand on a fallback path."""
        if name not in HEAD_WEIGHTS or not self.head_weights:
            raise ValueError("expected a shared dense head matrix")
        indices = self.index[:span]
        if len(indices) < span:
            # A fixed-size dense graph can include unused trailing rows.
            indices = torch.nn.functional.pad(indices, (0, span - len(indices)), value=self.learner)
        return self.table[name].index_select(0, indices)

    def project_head(self, plan, name: str, x: torch.Tensor, bias: torch.Tensor,
                     slope: float = -1.) -> torch.Tensor:
        """Translate only the matrix index. Bias and tile order stay logical."""
        return plan(x, self.table[name].transpose(1, 2), bias, slope, weight_slots=self.index)

    def _required_capacity(self, owned: list[list[Key]]) -> int:
        """All devices grow together, even with disjoint local populations."""
        return max((1 if self.share_learner else len(group))
                   + len({k for rank in group for k in owned[rank]})
                   for group in self.reducer.groups.values())

    def _matches_learner(self, matrices: dict[str, torch.Tensor]) -> bool:
        """Check actual FP32 bits, including signed zero, on this rank's GPU."""
        if not self.table or self.table.keys() != matrices.keys():
            return False
        checks = []
        for name, table in self.table.items():
            src = matrices[name]
            if (src.dtype != torch.float32 or table.dtype != src.dtype
                    or table.device != src.device or table.shape[1:] != src.shape):
                return False
            checks.append(torch.eq(src.view(torch.int32), table[0].view(torch.int32)).all())
            checks.append(torch.isfinite(src).all())
        return bool(torch.stack(checks).all().item())

    @torch.no_grad()
    def prepare(self, population, heads: SnapshotHeads | None) -> None:
        """Collectively install the resident history before the first decision."""
        from train.history_snapshot_batch import RESERVED_SLOTS

        r = self.reducer
        self._verified_actor = None
        # No peer can overwrite a previously exported projection until every
        # consumer is done with its old stream. All devices resize together.
        local = self._check(population)
        retained = heads is not None and 0 in heads.slots
        if self.share_learner:
            matrices = self._projections(population.actor)
            # Do not mask a missed invalidation by overwriting the old weights.
            previous_ok = not retained or self._matches_learner(matrices)
        owned: list[Any] = [None] * r.world_size
        torch.cuda.synchronize(r.device)
        dist.all_gather_object(owned, local)
        need = self._required_capacity(owned)
        slots, writers = _plan(self.slots, owned, r.local, share_learner=self.share_learner)
        growing = need > self.capacity
        if growing:
            if not self.share_learner:
                matrices = self._projections(population.actor)
            if self.reserve_slots:
                need = max(need, RESERVED_SLOTS)
            self._allocate(heads, matrices, ((need + 7) // 8) * 8)
            # The collector normally evicts its learner before PPO. Consecutive
            # collections can also keep an unchanged, trusted logical slot.
            # A new allocation has no copy of that rank's matrix yet.
            if retained and not self.share_learner:
                self._write(self.learner, matrices)
        if self.share_learner and r.is_leader:
            self._write(0, matrices)
        for key, rank in writers.items():
            if rank == r.rank and (growing or key not in self.slots):
                self._write(slots[key], self._projections(population.models[key[0]]))
        self.slots = slots
        torch.cuda.synchronize(r.device)
        dist.barrier()
        if self.share_learner:
            # Gloo vote over the whole job. Every rank must see exactly its
            # own current policy before any of them can start sampling.
            valid = self._matches_learner(matrices) and previous_ok
            vote = torch.tensor(int(valid), device="cpu", dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN)
            if not vote.item():
                raise RuntimeError("stale, divergent or nonfinite shared learner projections")
            self.learner_checks += 1
            self._verified_actor = weakref.ref(population.actor)

    def _slot(self, identity: int, actor) -> int:
        if identity == 0:
            return self.learner
        live = self.seen.get(identity)
        if live is None or live[0]() is not actor or _signature(actor) != live[2]:
            raise RuntimeError("unexpected frozen router during collection")
        return self.slots[identity, live[1]]

    def bind(self, index: int, identity: int, actor, values: dict[str, torch.Tensor]) -> None:
        """Bind one logical slot. Called under the ordinary slot invalidation guard."""
        slot = self._slot(identity, actor)
        if identity == 0 and self.share_learner:
            if (self._verified_actor is None or self._verified_actor() is not actor
                    or not self._matches_learner(_matrices(values, heads=self.head_weights))):
                raise RuntimeError("unverified shared learner during collection")
        elif identity == 0:
            self._write(slot, values)
        self.index[index].fill_(slot)

    def close(self, heads: SnapshotHeads | None) -> None:
        self._verified_actor = None
        self._release(heads)
        self.index = None
        self.slots.clear()
        self.seen.clear()
        self.capacity = 0
