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
        replace(enabled, tf32=True)


def test_shared_capacity_counts_distinct_versions_on_the_fullest_device():
    from types import SimpleNamespace
    from train.history_shared_router import SharedRouter

    reducer = SimpleNamespace(groups={0: [0, 2], 1: [1, 3]}, rank=0, local=[0, 2])
    router = SharedRouter(reducer)
    first, second, changed = (1, "a"), (2, "b"), (2, "c")
    assert router._required_capacity([[], [], [], []]) == 2
    assert router._required_capacity([[first], [first, second], [first], [first, changed]]) == 5


def test_shared_learner_is_an_independent_runtime_switch():
    base = recipe(21, 12, 4)
    opts = parse_resume_overrides(["ddp_shared_learner_router=true"])
    assert opts == {"ddp_shared_learner_router": True}
    assert "ddp_shared_learner_router" not in config_dict(base)
    with pytest.raises(ValueError, match="ddp_shared_learner_router requires"):
        replace(base, **opts)
    active = replace(base, ddp_shared_router=True, rollout_router_columns=True, **opts)
    assert active.policy_config() == base.policy_config()
    assert config_dict(active)["ddp_shared_learner_router"]
    assert HistoryPPOConfig.from_payload(config_dict(active)) == active


def test_one_current_position_keeps_frozen_slots_stable_and_counts_other_card():
    reducer = SimpleNamespace(groups={0: [0, 2], 1: [1, 3]}, rank=2, local=[0, 2])
    a, b, c, d = (1, "a"), (2, "b"), (2, "c"), (3, "d")
    router = SharedRouter(reducer, share_learner=True)
    owned = [[a, b], [a, b, c], [b, c], [a, d]]
    assert router.learner == 0 and router._required_capacity(owned) == 5
    first, writers = _plan({}, owned, reducer.local, share_learner=True)
    assert first == {a: 1, b: 2, c: 3} and writers == {a: 0, b: 0, c: 2}
    second, _ = _plan(first, [[], [], [b, c, d], []], reducer.local, share_learner=True)
    assert second == {d: 1, b: 2, c: 3}


def test_learner_vote_and_bind_require_finite_bitwise_copies(monkeypatch):
    import train.history_snapshot_batch as batch

    learner = torch.nn.Linear(3, 2).requires_grad_(False)
    pop = _population(learner, {})
    key = "cr.a.weight"
    values = {key: learner.weight, "cr.a.bias": learner.bias}
    learner.weight.zero_()
    reducer = SimpleNamespace(groups={0: [0, 1]}, rank=0, local=[0, 1], is_leader=True,
                              world_size=2, device=torch.device("cpu"))
    shared = SharedRouter(reducer, share_learner=True)
    shared.capacity = 8
    shared.table = {key: torch.empty(8, 3, 2).transpose(1, 2)}
    shared.index = torch.full((8,), -1, dtype=torch.int32)
    heads = SimpleNamespace(slots={})
    votes = []

    def vote(tensor, op):
        assert op == dist.ReduceOp.MIN
        votes.append(tensor.item())
        if len(votes) == 3:  # A remote rank voted against the local match.
            tensor.zero_()

    def gather(rows, obj):
        rows[:] = [obj, []]

    monkeypatch.setattr(batch, "_router_values", lambda actor: values)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "all_reduce", vote)
    with pytest.raises(RuntimeError, match="unverified"):
        shared.bind(3, 0, learner, values)
    shared.prepare(pop, heads)
    learner.bias.add_(1)  # biases stay private
    shared.bind(3, 0, learner, values)
    assert int(shared.index[3]) == 0 and shared.writes == shared.learner_checks == 1
    other = torch.nn.Linear(3, 2)
    with pytest.raises(RuntimeError, match="unverified"):
        shared.bind(4, 0, other, values)
    for bad in ({}, {key: learner.weight.double()}, {key: torch.ones(3, 2)}):
        assert not shared._matches_learner(bad)
    version = learner.weight._version
    learner.weight.data[1, 0] = -0.0
    assert version == learner.weight._version and torch.equal(learner.weight, shared.table[key][0])
    with pytest.raises(RuntimeError, match="unverified"):
        shared.bind(4, 0, learner, values)
    assert shared.index[4] == -1
    heads.slots[0] = object()
    with pytest.raises(RuntimeError, match="stale"):
        shared.prepare(pop, heads)
    heads.slots.clear()
    with pytest.raises(RuntimeError, match="divergent"):
        shared.prepare(pop, heads)
    with pytest.raises(RuntimeError, match="unverified"):
        shared.bind(4, 0, learner, values)
    for value in (float("inf"), float("-inf"), float("nan")):
        learner.weight.fill_(value)
        with pytest.raises(RuntimeError, match="nonfinite"):
            shared.prepare(pop, heads)
    assert votes == [1, 0, 1, 0, 0, 0] and shared.learner_checks == 1


def test_growth_trim_is_an_independent_storage_switch():
    base = recipe(21, 12, 4)
    opts = parse_resume_overrides(["ddp_trim_router_growth=true"])
    assert opts == {"ddp_trim_router_growth": True}
    assert "ddp_trim_router_growth" not in config_dict(base)
    with pytest.raises(ValueError, match="ddp_trim_router_growth requires"):
        replace(base, **opts)
    active = replace(base, ddp_shared_router=True, rollout_router_columns=True, **opts)
    assert active.policy_config() == base.policy_config()
    assert config_dict(active)["ddp_trim_router_growth"]
    assert HistoryPPOConfig.from_payload(config_dict(active)) == active


@pytest.mark.parametrize("enabled,leader,previous", [
    (False, True, True), (True, True, True), (True, True, False), (True, False, True)])
def test_trim_only_on_exporter_after_ipc_collection(monkeypatch, enabled, leader, previous):
    import train.history_shared_router as router

    class EndOfRelease(Exception):
        pass

    calls = []
    reducer = SimpleNamespace(rank=0 if leader else 1, local=[0, 1], is_leader=leader,
                              device=torch.device("cuda", 1))
    shared = SharedRouter(reducer, trim_growth=enabled)
    if previous:
        shared.flat = torch.empty(1)
        shared.table["weight"] = shared.flat

    def barrier():
        assert (shared.flat is not None) == leader
        assert not shared.table
        calls.append("barrier")

    def collect():
        assert shared.flat is None
        calls.append("collect")

    def stop(matrices, capacity):
        assert capacity == 32
        calls.append("layout")
        raise EndOfRelease

    heads = SimpleNamespace(_drop_graphs=lambda: calls.append("invalidate"))
    monkeypatch.setattr(dist, "barrier", barrier)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: calls.append(d))
    monkeypatch.setattr(torch.cuda, "ipc_collect", collect)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("trim"))
    monkeypatch.setattr(router, "_layout", stop)
    with pytest.raises(EndOfRelease):
        shared._allocate(heads, {}, 32)
    events = [reducer.device, "invalidate", "barrier", "collect"] if previous else []
    trim = enabled and leader and previous
    if trim:
        events.extend(["trim", reducer.device])
    assert calls == [*events, "layout"]
    assert shared.growth_trims == int(trim)
    shared.close(heads)
    assert calls == [*events, "layout"]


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
def _worker(rank, rendezvous, reserve, trim, share=False, more=False):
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
            assert heads.slot(identity, model) == expected.slot(identity, model) == i
            mismatch = heads.stale(identity, model)
            assert not mismatch, (rank, identity, shared.capacity, mismatch[:4])
        name = "cr.rounds.0.board_ffn.0"
        key = name + ".weight"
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
        learner = actor(811 if share else 811 + rank).to(device)
        # Identity 1 agrees across ranks. Identity 2 intentionally does not.
        models = {1: actor(541), 2: actor(542 + rank)}
        pop = _population(learner, models)
        reducer = SharedGpuReducer(1047, device, rank, 2)
        shared = SharedRouter(reducer, reserve_slots=reserve, trim_growth=trim, share_learner=share,
                              head_weights=more)
        heads = SnapshotHeads(encoder=True, router_columns=True, device=device, shared_router=shared,
                              reserve_slots=reserve)
        ref = SnapshotHeads(encoder=True, router_columns=True, device=device, reserve_slots=reserve)
        pairs = [(2, models[2]), (0, learner), (1, models[1])]
        shared.prepare(pop, heads)
        assert len(shared.table) == (73 if more else 52) and shared.capacity == (24 if reserve else 8)
        assert shared.growth_trims == 0
        assert len(shared.slots) == 3
        check(heads, ref, pairs)
        dist.barrier()
        writes = shared.writes
        shared.prepare(pop, heads)
        assert shared.writes == writes + int(share and rank == 0)
        # Simulate the post-collection learner invalidation before the next PPO update.
        for h in (heads, ref):
            h.slots.pop(0)
        for p in learner.candidate_router.parameters():
            p.add_(0.25 if share else 0.25 + rank)
        if share:
            shared.prepare(pop, heads)
        writes = shared.writes
        check(heads, ref, pairs)
        assert shared.writes == writes + int(not share)
        # Only one local rank acquires more identities. A reservation can
        # keep the original address and the graphs on both ranks.
        if rank == 1:
            pop = _population(learner, {**models, **{i: models[1] for i in range(3, 8)}})
        token = heads.router_graph = object()
        shared.prepare(pop, heads)
        assert (shared.capacity, shared.allocations) == ((24, 1) if reserve else (16, 2))
        assert shared.growth_trims == int(trim and not reserve and rank == 0)
        assert heads.router_graph is (token if reserve else None)
        # Both paths must see the current copy of their own learner.
        assert not heads.stale(0, learner)
        check(heads, ref, pairs)
        if rank == 1:
            assert heads.slot(7, models[1]) == 3
            assert not heads.stale(7, models[1])
        if share:
            assert heads.metrics()["shared_matrix_learner_checks"] == 4
            assert shared.index[1].item() == 0
            # A missed invalidation on both ranks must fail even if they
            # still agree with each other. No rank may sample after a veto.
            p = learner.trunk[0].weight if more else learner.candidate_router.rounds[0].board_ffn[0].weight
            p.data[0, 0] += 0.5
            with pytest.raises(RuntimeError, match="stale"):
                shared.prepare(pop, heads)
            heads.slots.pop(0)
            if rank == 1:
                p.data[0, 1] += 1
            with pytest.raises(RuntimeError, match="divergent"):
                shared.prepare(pop, heads)
            assert shared.learner_checks == 4
        shared.close(heads)
        assert not shared.table and shared.flat is None and shared.index is None
        reducer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux" or not torch.cuda.is_available(), reason="Linux CUDA IPC")
@pytest.mark.parametrize("reserve,trim", [(False, False), (True, False), (False, True), (True, True)])
def test_ipc_projection_growth_private_slots_and_graphs(tmp_path, capfd, reserve, trim):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), reserve, trim), nprocs=2)
    assert "Producer process has been terminated" not in capfd.readouterr().err


@pytest.mark.skipif(sys.platform != "linux" or not torch.cuda.is_available(), reason="Linux CUDA IPC")
def test_ipc_collective_learner_vote_and_graphs(tmp_path, capfd):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "store").as_uri(), False, True, True), nprocs=2)
    assert "Producer process has been terminated" not in capfd.readouterr().err


@pytest.mark.skipif(sys.platform != "linux" or not torch.cuda.is_available(), reason="Linux CUDA IPC")
@pytest.mark.parametrize("share", [False, True])
def test_ipc_shared_head_weights(tmp_path, capfd, share):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "store").as_uri(), False, True, share, True), nprocs=2)
    assert "Producer process has been terminated" not in capfd.readouterr().err
