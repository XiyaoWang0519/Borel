"""Intra-device sharing must preserve every private layout and current learner."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import distributed as dist

from scripts.velocity.borel2_run import recipe
from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_population import snapshot_weights, weights_digest
from train.history_shared_router import SharedRouter, _layout, _matrices, _plan


def test_slot_reservation_is_a_runtime_switch():
    base = recipe(21, 12, 4)
    assert "rollout_reserve_slots" not in config_dict(base)
    opts = parse_resume_overrides(["rollout_grouped_graph=true", "rollout_reserve_slots=true"])
    target = replace(base, **opts)
    assert target.policy_config() == base.policy_config()
    assert config_dict(target)["rollout_reserve_slots"]
    with pytest.raises(ValueError, match="rollout_reserve_slots"):
        replace(target, rollout_grouped_graph=False)


def test_shared_router_requires_explicit_grouped_inference():
    assert "ddp_shared_router" not in config_dict(HistoryPPOConfig())
    assert parse_resume_overrides(["ddp_shared_router=true"]) == {"ddp_shared_router": True}
    base = recipe(21, 12, 4)
    with pytest.raises(ValueError, match="ddp_shared_router"):
        replace(base, ddp_shared_router=True)
    enabled = replace(base, rollout_router_columns=True, ddp_shared_router=True)
    assert enabled.policy_config() == base.policy_config()
    with pytest.raises(ValueError, match="ddp_shared_router"):
        replace(enabled, rollout_router_columns=False)


def test_stable_indices_with_holes_and_disjoint_cards():
    a, b, c, d, e = [(i, str(j)) for i, j in [(2, 0), (3, 0), (3, 1), (4, 4), (5, 5)]]
    local = [0, 2]
    # The same label with different weights is never shared.
    first, writers = _plan({}, [[a, b], [e], [b, c], [a]], local)
    assert first == {a: 2, b: 3, c: 4} and writers == {a: 0, b: 0, c: 2}
    second, writers = _plan(first, [[d], [e], [b, c], [d]], local)
    assert second == {b: 3, c: 4, d: 2} and writers[b] == 2
    third, _ = _plan(second, [[c], [], [], []], local)
    assert third == {c: 4}
    fourth, _ = _plan(third, [[c, a, d, b], [], [e], []], local)
    assert fourth[c] == 4 and sorted(fourth.values()) == list(range(2, 7))


def test_layout_private_scalars_and_distinct_physical_rows():
    w = {"cr.a.weight": torch.empty(384, 384), "cr.b.weight": torch.empty(7, 9),
         "other.weight": torch.empty(8, 8), "cr.f.bias": torch.empty(5),
         "cr.score_head.2.weight": torch.empty(1, 384), "cr.norm.weight": torch.empty(384)}
    mats = _matrices(w)
    assert set(mats) == {"cr.a.weight", "cr.b.weight"}
    numel, _ = _layout(mats, 3)
    flat = torch.zeros(numel)
    _, views = _layout(mats, 3, flat)
    assert views["cr.a.weight"].stride() == (384 * 384, 1, 384)
    assert views["cr.b.weight"].is_contiguous()
    for name, v in views.items():
        assert v.data_ptr() % 64 == 0
        for i in range(3):
            v[i].fill_(i + 1)
    for v in views.values():
        for i in range(3):
            assert v[i].eq(i + 1).all()
    with pytest.raises(ValueError, match="FP32"):
        _layout({"x": torch.ones(2, 3, dtype=torch.float64)}, 2)
    with pytest.raises(ValueError, match="storage"):
        _layout(mats, 3, torch.zeros(numel + 1))


def _population(learner, models):
    return SimpleNamespace(actor=learner, models=models, metadata={
        i: {"sha256": weights_digest(snapshot_weights(m))} for i, m in models.items()})


def test_verify_before_sharing_and_detect_changes():
    model = torch.nn.Module()
    model.candidate_router = torch.nn.Linear(3, 4).requires_grad_(False)
    model.auxiliary_parameter_names = lambda: set()
    shared = SharedRouter(SimpleNamespace(rank=0, local=[0, 1]))
    pop = _population(None, {3: model})
    good = pop.metadata[3]["sha256"]
    pop.metadata[3]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="verified frozen"):
        shared._check(pop)
    pop.metadata[3]["sha256"] = good
    assert shared._check(pop) == [(3, good)]
    model.candidate_router.weight.add_(1.)
    with pytest.raises(RuntimeError, match="frozen shared"):
        shared._check(pop)
    with pytest.raises(RuntimeError, match="unexpected frozen"):
        shared._slot(3, model)



@torch.no_grad()
def _worker(rank, rendezvous, reserve, full):
    from train.history_grouped_router import _TileProjection
    from train.history_model import HistoryActor
    from train.history_shared_reduce import SharedGpuReducer
    from train.history_snapshot_batch import SnapshotHeads

    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = recipe(1, 3, 4).policy_config()

    def actor(seed):
        torch.manual_seed(seed)
        return HistoryActor(cfg).requires_grad_(False)

    def check(heads, expected, pairs):
        for i, (identity, model) in enumerate(pairs):
            physical = heads.slot(identity, model)
            assert expected.slot(identity, model) == i
            assert physical == (shared._slot(identity, model) if full else i)
            mismatch = heads.stale(identity, model)
            assert not mismatch, (rank, identity, shared.capacity, mismatch[:4])
        name = "cr.rounds.0.board_ffn.0"
        key = name + ".weight"
        if full:
            assert heads.tensors is shared.table and heads.bytes == 0
            assert heads.slots[0].index == rank
            assert heads.slots[1].index == 2
            for identity, _ in pairs:
                for k, t in heads.tensors.items():
                    assert torch.equal(t[heads.slots[identity].index],
                                       expected.tensors[k][expected.slots[identity].index])
            return
        assert key not in heads.tensors
        saved = sum(w[0].numel() * w.element_size() for w in shared.table.values())
        assert expected.bytes - heads.bytes == heads.capacity * saved
        # The logical ordering deliberately differs from the physical ordering.
        assert shared.index[:3].tolist() != list(range(3))
        tiles = torch.tensor([[0, 0, 3], [2, 3, 9], [1, 9, 13], [0, 0, 0]],
                             device=device, dtype=torch.int32)
        project = _TileProjection(tiles, 16, False, padded=True)
        x = torch.randn(13, 384, device=device)

        def apply():
            return project(x, shared.table[key], heads.tensors[name + ".bias"],
                           weight_slots=shared.index)

        def reference():
            return project(x, expected.tensors[key], expected.tensors[name + ".bias"])

        assert torch.equal(apply(), reference())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = apply()
        for _ in range(2):
            graph.replay()
            assert torch.equal(y, reference())
            x.add_(0.125)
        assert heads.metrics()["shared_matrix_capacity"] == shared.capacity

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=240))
    try:
        learner = actor(811 + rank).to(device)
        # Identity 1 agrees across ranks. Identity 2 intentionally does not.
        models = {1: actor(541), 2: actor(542 + rank)}
        pop = _population(learner, models)
        reducer = SharedGpuReducer(1047, device, rank, 2)
        shared = SharedRouter(reducer, reserve_slots=reserve, full=full)
        heads = SnapshotHeads(encoder=True, router_columns=True, device=device, shared_router=shared,
                              reserve_slots=reserve)
        ref = SnapshotHeads(encoder=True, router_columns=True, device=device, reserve_slots=reserve)
        pairs = [(2, models[2]), (0, learner), (1, models[1])]
        shared.prepare(pop, heads)
        assert (len(shared.table) > 52 if full else len(shared.table) == 52)
        assert shared.capacity == (24 if reserve else 8)
        assert len(shared.slots) == 3
        check(heads, ref, pairs)
        dist.barrier()
        writes = shared.writes
        shared.prepare(pop, heads)
        assert shared.writes == writes
        # Simulate the post-collection learner invalidation before the next PPO update.
        for h in (heads, ref):
            h.slots.pop(0)
        for p in learner.candidate_router.parameters():
            p.add_(0.25 + rank)
        if full:
            shared.prepare(pop, heads)
        check(heads, ref, pairs)
        # Only one local rank acquires more identities. A reservation can
        # keep the original address and the graphs on both ranks.
        if rank == 1:
            pop = _population(learner, {**models, **{i: models[1] for i in range(3, 8)}})
        token = heads.router_graph = object()
        shared.prepare(pop, heads)
        assert (shared.capacity, shared.allocations) == ((24, 1) if reserve else (16, 2))
        assert heads.router_graph is (token if reserve else None)
        # Both paths must see the current copy of their own learner.
        assert not heads.stale(0, learner)
        check(heads, ref, pairs)
        if rank == 1:
            assert heads.slot(7, models[1]) == (9 if full else 3)
            assert not heads.stale(7, models[1])
        shared.close(heads)
        assert not shared.table and shared.flat is None and shared.index is None
        reducer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux" or not torch.cuda.is_available(), reason="Linux CUDA IPC")
@pytest.mark.parametrize("reserve,full", [(False, False), (True, False), (False, True)])
def test_ipc_projection_growth_private_slots_and_graphs(tmp_path, capfd, reserve, full):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), reserve, full), nprocs=2)
    assert "Producer process has been terminated" not in capfd.readouterr().err


@torch.no_grad()
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_stack_uses_physical_slots_and_invalidates_borrowed_views(monkeypatch, device):
    from tests.support.grid import config
    from train.history_model import HistoryActor
    from train.history_snapshot_weights import SnapshotHeads

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cfg = config().policy_config()
    learner = HistoryActor(cfg).to(device)
    frozen = HistoryActor(cfg).requires_grad_(False)
    pop = _population(learner, {3: frozen})
    reducer = SimpleNamespace(device=torch.device(device if device == "cpu" else "cuda:0"),
                              rank=0, local=[0], groups={0: [0]}, world_size=1, is_leader=True)
    shared = SharedRouter(reducer, full=True, decoder_graph=True)
    heads = SnapshotHeads(encoder=True, decoder_graph=True, shared_router=shared, device=device)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "all_gather_object", lambda result, obj: result.__setitem__(0, obj))
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
        monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
        monkeypatch.setattr("train.history_shared_router._ipc_buffer", lambda n, d: torch.zeros(n))
    shared.prepare(pop, None)
    assert heads.slot(3, frozen) == 1 and heads.slot(0, learner) == 0
    assert heads.tensors is shared.table and heads.bytes == 0
    assert not heads.stale(3, frozen) and not heads.stale(0, learner)
    assert heads.tensors.keys() == heads._values(frozen).keys()
    assert all(t.untyped_storage().data_ptr() == shared.flat.data_ptr()
               for t in heads.by_span[2].values())
    heads.slots.pop(0)
    learner.public.weight.add_(1.)
    with pytest.raises(RuntimeError, match="learner changed"):
        heads.slot(0, learner)
    shared.prepare(pop, heads)
    assert heads.slot(0, learner) == 0 and not heads.stale(0, learner)
    assert not heads.stale(3, frozen)
    heads.retain([3])
    assert heads.tensors is shared.table
    replacement = HistoryActor(cfg).requires_grad_(False)
    pop = _population(learner, {3: replacement})
    shared.prepare(pop, heads)
    assert 3 not in heads.slots
    with pytest.raises(RuntimeError, match="unexpected frozen"):
        heads.slot(3, frozen)
    frozen = replacement
    assert heads.slot(3, frozen) == 1 and not heads.stale(3, frozen)
    frozen.public.weight.add_(1.)
    with pytest.raises(RuntimeError, match="frozen shared"):
        shared.prepare(pop, heads)
    with pytest.raises(RuntimeError, match="unexpected frozen"):
        heads.slot(3, frozen)
    heads.router_graph = object()
    shared.close(heads)
    assert not heads.slots and not heads.by_span and heads.tensors is heads.router_graph is None


@torch.no_grad()
def test_full_recipe_single_export_and_incremental_publish(monkeypatch):
    from train.history_model import HistoryActor
    from train.history_snapshot_weights import SnapshotHeads

    cfg = recipe(1, 3, 2).policy_config()
    learner = HistoryActor(cfg)
    frozen = HistoryActor(cfg).requires_grad_(False)
    pop = _population(learner, {1: frozen})
    reducer = SimpleNamespace(device=torch.device("cpu"), rank=0, local=[0, 1],
                              groups={0: [0, 1]}, world_size=2, is_leader=True)
    shared = SharedRouter(reducer, full=True, decoder_graph=True)
    heads = SnapshotHeads(encoder=True, decoder_graph=True, shared_router=shared, device="cpu")
    exports = []

    def aligned(size, device):
        # Emulate cudaMalloc alignment on a CPU allocator with weaker guarantees.
        storage = torch.zeros(size + 63, device=device)
        return storage.narrow(0, (-storage.data_ptr() % 256) // 4, size)

    def gather(result, obj):
        result[:] = [obj, {} if isinstance(obj, dict) else obj]

    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr("train.history_shared_router._ipc_buffer", aligned)
    monkeypatch.setattr("train.history_shared_router.reduce_tensor", lambda t: exports.append(t.data_ptr()))
    shared.prepare(pop, heads)
    assert len(shared.table) == 605
    assert heads.slot(0, learner) == 0 and heads.slot(1, frozen) == 2
    addresses = {k: t.data_ptr() for k, t in shared.table.items()}
    end = shared.flat.data_ptr()
    for tensor in shared.table.values():
        assert tensor.untyped_storage().data_ptr() == shared.flat.untyped_storage().data_ptr()
        assert tensor.data_ptr() % 256 == 0 and tensor.data_ptr() >= end
        end = tensor.data_ptr() + tensor.numel() * tensor.element_size()
    assert end <= shared.flat.data_ptr() + shared.flat.nbytes
    assert shared.writes == 2
    shared.prepare(pop, heads)
    assert shared.writes == 2
    replacement = HistoryActor(cfg).requires_grad_(False)
    shared.prepare(_population(learner, {2: replacement}), heads)
    assert shared.writes == 3 and heads.slot(2, replacement) == 2
    assert exports == [shared.flat.data_ptr()] and shared.allocations == 1
    assert addresses == {k: t.data_ptr() for k, t in shared.table.items()}
    assert not heads.stale(0, learner) and not heads.stale(2, replacement)
    assert all(t[1].count_nonzero() == 0 for t in shared.table.values())
    assert heads.metrics()["shared_allocate_seconds"] == 0
