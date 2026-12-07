"""Snapshot weights kept once on the GPU when snapshot inference is fully merged.

With ``batch_snapshot_policies`` and ``batch_snapshot_encoder`` every snapshot
forward of the rollout reads the collector's stacked copy (``SnapshotHeads``),
so the trainer keeps ``HistoryPopulation`` snapshots on the CPU
(``snapshot_device``). Placement only: the stacked values are the same, so
rollouts, fingerprints and checkpoints match the on-device population exactly.
Also the stacked capacity: linear growth in steps of four slots, resized one
tensor at a time, and a long unused tail given back on ``retain``.

The cross-device cases (CPU snapshots, CUDA stacked weights) run on CUDA only;
on a CPU host the same code paths run with both sides on the CPU.
"""
from __future__ import annotations

import weakref

import numpy as np
import pytest
import torch

from train import history_rollout as rollout
from train import history_snapshot_batch as hsb
from train.history_model import HistoryPolicyConfig, fresh_player
from train.history_paged_cache import KVPagePool, PagedHistoryCache
from train.history_population import HistoryPopulation, copy_actor, weights_digest
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_snapshot_batch import SHRINK_SLACK, SLOT_STEP, SnapshotHeads, _head_values
from test_history_rollout import make_env
from test_history_snapshot_batch import TIMING_KEYS, assert_same_collection

ROUTE_A = dict(width=32, layers=1, heads=4, action_width=16, fusion_width=24, critic_width=16,
               critic_layers=1, max_rounds=4, private_decoder_layers=1, round_summary_tokens=4,
               candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
               candidate_router_slots=4)
MERGED = dict(kv_cache=True, paged_cache=True, batch_snapshot_policies=True,
              batch_snapshot_encoder=True, decoder_kv_cache=True, snapshot_decoder_kv_cache=True)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CPU snapshots with CUDA stacked weights")
    return request.param


@pytest.fixture(autouse=True)
def strict_fp32():
    previous = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_num_threads(previous[0])
        torch.use_deterministic_algorithms(previous[1], warn_only=previous[2])
        torch.backends.cuda.matmul.allow_tf32 = previous[3]
        torch.backends.cudnn.allow_tf32 = previous[4]


def route_a_players(device, ids=(0, 1, 2, 3)):
    config = HistoryPolicyConfig(**ROUTE_A)
    return {i: fresh_player(config, 40 + i)[0].to(device).requires_grad_(False) for i in ids}


def small_actor(seed):
    config = HistoryPolicyConfig(width=16, layers=1, heads=4, action_width=8, fusion_width=8,
                                 critic_width=8)
    return fresh_player(config, seed)[0].requires_grad_(False)


def device_of(module) -> torch.device:
    return next(module.parameters()).device


# ---- 1. stacked capacity ----------------------------------------------------------------

@pytest.mark.parametrize("count, capacity", [(1, 4), (4, 4), (5, 8), (17, 20), (24, 24),
                                             (33, 36)])
def test_capacity_grows_in_steps_of_four(count, capacity):
    heads = SnapshotHeads(encoder=True)
    actors = [small_actor(i) for i in range(count)]
    for identity, actor in enumerate(actors, start=1):
        assert heads.slot(identity, actor) == identity - 1
    assert heads.capacity == capacity and SLOT_STEP == 4
    assert all(len(t) == capacity for t in heads.tensors.values())
    # Every slot still holds exactly its actor's values after the resizes.
    for identity, actor in enumerate(actors, start=1):
        values = _head_values(actor)
        values.update(hsb._encoder_values(actor))
        for name, value in values.items():
            assert torch.equal(heads.tensors[name][identity - 1], value), name
    assert not heads.tensors["seat"][count:].any()


def test_resize_holds_one_extra_tensor_at_a_time(monkeypatch):
    heads = SnapshotHeads(encoder=True)
    actors = [small_actor(i) for i in range(5)]
    for identity, actor in enumerate(actors[:4], start=1):
        heads.slot(identity, actor)
    old = {name: weakref.ref(t) for name, t in heads.tensors.items()}
    old_bytes = {name: t.numel() * t.element_size() for name, t in heads.tensors.items()}
    peaks = []
    real_zeros = torch.zeros

    def counting_zeros(*args, **kwargs):
        result = real_zeros(*args, **kwargs)
        alive = sum(old_bytes[n] for n, ref in old.items() if ref() is not None)
        fresh = sum(t.numel() * t.element_size() for t in (heads.tensors or {}).values())
        peaks.append(alive + fresh + result.numel() * result.element_size())
        return result

    monkeypatch.setattr(hsb.torch, "zeros", counting_zeros)
    heads.slot(5, actors[4])
    monkeypatch.undo()
    assert heads.capacity == 8 and peaks
    # 4 -> 8 slots: the new stack is twice the old one. Never both full stacks at
    # once (3x the old bytes): at most the new stack plus one old tensor in flight.
    new_total = 2 * sum(old_bytes.values())
    assert max(peaks) <= new_total + max(old_bytes.values())
    assert max(peaks) < 3 * sum(old_bytes.values())
    assert all(ref() is None for ref in old.values())


def test_retain_gives_back_a_long_tail_and_keeps_slot_indices():
    heads = SnapshotHeads()
    actors = {i: small_actor(i) for i in range(1, 22)}
    for identity, actor in actors.items():
        heads.slot(identity, actor)
    assert heads.capacity == 24
    heads.retain({1, 2, 3, 15})          # highest live index 14: 16 slots needed
    assert SHRINK_SLACK == 8             # 24 - 16 unused tail slots: give them back
    assert heads.capacity == 16
    assert all(len(t) == 16 for t in heads.tensors.values())
    for identity in (1, 2, 3, 15):
        assert heads.slots[identity].index == identity - 1
        assert heads.slot(identity, actors[identity]) == identity - 1
        for name, value in _head_values(actors[identity]).items():
            assert torch.equal(heads.tensors[name][identity - 1], value), name
    writes = heads.writes
    heads.retain({1, 2, 3, 15, 16})      # small tail: no shrink, no rewrites
    assert heads.capacity == 16 and heads.writes == writes
    heads.retain({1})                    # need 4: 12 unused >= 8
    assert heads.capacity == 4 and heads.slot(1, actors[1]) == 0
    heads.retain(set())
    assert heads.capacity == 4 and not heads.slots


# ---- 2. CPU source actors, stacked weights on the rollout device -----------------------

def test_cpu_actors_fill_device_slots_and_frozen_interval_checks_them(device):
    heads = SnapshotHeads(encoder=True, device=device)
    on_cpu = {i: small_actor(i) for i in (1, 2)}
    with heads.frozen_interval():
        assert [heads.slot(i, a) for i, a in on_cpu.items()] == [0, 1]
    for name, tensor in heads.tensors.items():
        assert tensor.device.type == torch.device(device).type, name
    reference = SnapshotHeads(encoder=True)
    for identity, actor in on_cpu.items():
        reference.slot(identity, copy_actor(actor, device))
    for name, tensor in heads.tensors.items():
        assert torch.equal(tensor, reference.tensors[name]), name
    # A CPU actor changed in place inside an interval is caught at its end.
    with pytest.raises(RuntimeError, match="changed during frozen collection"):
        with heads.frozen_interval():
            heads.slot(1, on_cpu[1])
            with torch.no_grad():
                on_cpu[1].seat.weight.add_(1.0)
    writes = heads.writes
    heads.slot(1, on_cpu[1])            # rewritten from the changed CPU weights
    assert heads.writes == writes + 1
    assert torch.equal(heads.tensors["seat"][0].cpu(), on_cpu[1].seat.weight)


def test_cache_on_another_device_than_its_actor_refuses_its_own_encoder():
    # ``meta`` stands in for a GPU: pages and buffers follow ``device``; the cache's
    # own append (which runs the CPU actor) refuses instead of mixing devices.
    actor = route_a_players("cpu", ids=(1,))[1]
    pool = KVPagePool.for_actor(actor, device="meta", decoder_layers=1)
    cache = PagedHistoryCache(actor, pool, device="meta")
    assert pool.device.type == "meta" and cache._prototype.device.type == "meta"
    assert cache._position_buffers(16)[0].device.type == "meta"
    with pytest.raises(RuntimeError, match="only merged_encode"):
        cache._append([], [])
    with pytest.raises(ValueError, match="one architecture, device"):
        PagedHistoryCache(actor, pool)  # the actor's own device does not match the pool


def run_collector(device, policies, **options):
    collector = rollout.HistoryCollector(
        make_env(6, 23), policies[0], rollout.MatchEventStore(), rollout.SequenceRolloutBuffer(),
        torch.Generator(device=device).manual_seed(31), device=device,
        seat_policy=lambda env, match: [0, 1 + env % 5, 2 + match % 3, 1 + (env + match) % 5],
        resolve_policy=policies.__getitem__, record_choices=True, **options)
    for _ in range(3):
        with collector.frozen_weights():
            collector.collect(120)
    return collector


def test_route_a_router_rollout_with_cpu_snapshots_is_identical(device):
    on_device = route_a_players(device, ids=range(6))
    on_cpu = {i: (a if i == 0 else copy_actor(a, "cpu")) for i, a in on_device.items()}
    for i in range(1, 6):
        assert device_of(on_cpu[i]).type == "cpu"
        assert weights_digest(on_cpu[i].state_dict()) == weights_digest(on_device[i].state_dict())
    reference = run_collector(device, on_device, **MERGED)
    offloaded = run_collector(device, on_cpu, **MERGED)
    # Same stacked values, same kernels: bit for bit, learner rows and snapshot choices.
    assert_same_collection(reference, offloaded)
    assert offloaded.kv_pool.device.type == torch.device(device).type
    assert all(t.device.type == torch.device(device).type
               for t in offloaded.snapshot_heads.tensors.values())
    assert all(device_of(on_cpu[i]).type == "cpu" for i in range(1, 6))
    assert offloaded.snapshot_heads.metrics() == reference.snapshot_heads.metrics()


@pytest.mark.parametrize("arm", ["no-merged-policies", "no-merged-encoder"])
def test_partial_merging_still_runs_each_snapshot_module(device, arm):
    # Either flag off: snapshots run their own modules, on the rollout device, as before.
    options = dict(MERGED)
    if arm == "no-merged-policies":
        options.update(batch_snapshot_policies=False, batch_snapshot_encoder=False)
    else:
        options.update(batch_snapshot_encoder=False, snapshot_decoder_kv_cache=False)
    players = route_a_players(device, ids=range(6))
    collector = run_collector(device, players, **options)
    assert len(collector.buffer) > 0
    assert (collector.snapshot_heads is None) == (arm == "no-merged-policies")
    if collector.snapshot_heads is not None:
        assert not any(name.startswith("e_") for name in collector.snapshot_heads.tensors)
    # The per-identity path reads the actor's own weights: a CPU actor there fails
    # loudly on a CUDA rollout rather than silently computing elsewhere.
    if torch.device(device).type == "cuda":
        cpu_players = {i: (a if i == 0 else copy_actor(a, "cpu")) for i, a in players.items()}
        with pytest.raises((RuntimeError, ValueError)):
            run_collector(device, cpu_players, **options)


# ---- 3. population: snapshots, fingerprints, checkpoints --------------------------------

def make_population(actor, snapshot_device=None, **kwargs):
    return HistoryPopulation(actor, "lineage", 3, recent=4, archive_every=1, archive_size=4,
                             archive_filter="nearest_pair", archive_min_tv=0.0,
                             snapshot_device=snapshot_device, **kwargs)


def probe_inputs(actor, device):
    from train.history_population import build_behavior_probe, decision_inputs_on_device
    frozen, meta = build_behavior_probe(actor, rows=12, seed=5, device="cpu")
    return frozen, meta, decision_inputs_on_device(frozen, device)


def test_population_keeps_cpu_snapshots_with_identical_weights_and_fingerprints(device):
    learner = route_a_players(device, ids=(0,))[0].requires_grad_(True)
    frozen, meta, probe = probe_inputs(learner, device)
    populations = {name: make_population(learner, snap)
                   for name, snap in (("device", None), ("cpu", "cpu"))}
    for update in (1, 2, 3):
        with torch.no_grad():
            for parameter in learner.parameters():
                parameter.add_(0.01 * update)
        for population in populations.values():
            vector = population.fingerprint(0, probe)
            population.snapshot(update, behavior=vector, behavior_decisions=int(probe.decisions))
    on_device, on_cpu = populations["device"], populations["cpu"]
    assert on_cpu.snapshot_device == torch.device("cpu")
    assert all(device_of(m).type == "cpu" for m in on_cpu.models.values())
    assert all(device_of(m) == device_of(learner) for m in on_device.models.values())
    assert all(not p.requires_grad for m in on_cpu.models.values() for p in m.parameters())
    assert on_cpu.metadata == on_device.metadata      # sha256 of the same weights
    # Rebinding computes each archived fingerprint on the probe's device, one
    # visiting copy at a time: the same vectors, and the snapshots stay on the CPU.
    for population in populations.values():
        population.rebind_behavior_probe(probe, frozen_probe=frozen, meta=meta)
    assert on_cpu.archive == on_device.archive and on_cpu.archive
    for identity in on_cpu.archive:
        assert np.array_equal(on_cpu.behaviors[identity], on_device.behaviors[identity])
    assert all(device_of(m).type == "cpu" for m in on_cpu.models.values())

    # Checkpoints: the same format and bytes; loading keeps each population's placement.
    saved = {name: p.state_dict() for name, p in populations.items()}
    for name, record in saved["cpu"]["snapshots"].items():
        twin = saved["device"]["snapshots"][name]
        assert record["metadata"] == twin["metadata"]
        assert record["model"].keys() == twin["model"].keys()
        assert all(torch.equal(record["model"][k], twin["model"][k]) for k in record["model"])
        assert all(v.device.type == "cpu" for v in record["model"].values())
    for snapshot_device, source in ((None, "cpu"), ("cpu", "device")):
        restored = make_population(learner, snapshot_device)
        restored.load_state_dict(saved[source])
        expected = "cpu" if snapshot_device else device_of(learner).type
        assert all(device_of(m).type == expected for m in restored.models.values())
        adopted = make_population(learner, snapshot_device)
        adopted.adopt_state_dict(saved[source])
        assert all(device_of(m).type == expected for m in adopted.models.values())
        for identity, model in restored.models.items():
            assert weights_digest(model.state_dict()) == weights_digest(
                on_device.models[identity].state_dict())


def test_copy_actor_never_stages_a_full_copy_on_the_source_device(monkeypatch):
    actor = route_a_players("cpu", ids=(0,))[0]
    calls = []
    real = torch.Tensor.to

    def watching_to(self, *args, **kwargs):
        calls.append(kwargs.get("copy", False))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", watching_to)
    copied = copy_actor(actor, "cpu")
    monkeypatch.undo()
    tensors = (*actor.parameters(), *actor.buffers())
    assert sum(calls) == len({id(t) for t in tensors})    # one direct copy per tensor
    for (name, a), b in zip(actor.state_dict().items(), copied.state_dict().values()):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr(), name
    assert copy_actor(actor).state_dict().keys() == actor.state_dict().keys()


# ---- 4. trainer: Route A + router, fully merged -----------------------------------------

def trainer_config(**overrides) -> HistoryPPOConfig:
    values = dict(ROUTE_A, num_envs=4, steps_per_update=200, seed=3, updates=2, epochs=1,
                  minibatch_matches=2, aux_heads="next,belief,outcome", aux_coef=0.1,
                  rollout_kv_cache=True, rollout_paged_cache=True, rollout_page_span=True,
                  rollout_decoder_kv_cache=True, rollout_snapshot_decoder_kv_cache=True,
                  batch_snapshot_policies=True, batch_snapshot_encoder=True,
                  snapshot_updates=1, snapshot_probability=1.0,
                  population_archive_filter="nearest_pair", population_archive_every=1,
                  population_archive_size=4, population_behavior_probe_rows=16)
    values.pop("critic_layers")
    values.update(critic_layers=1)
    values.update(overrides)
    return HistoryPPOConfig(**values)


def comparable(line: dict) -> dict:
    skip = TIMING_KEYS | {"cuda_memory", "memory"}
    return {k: v for k, v in line.items()
            if k not in skip and "seconds" not in k and "per_sec" not in k
            and "memory" not in k and "bytes" not in k}


def train(tmp_path, device, monkeypatch, offload: bool, updates: int = 2, **overrides):
    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device",
                        lambda self: "cpu" if offload else None)
    trainer = HistoryTrainer(trainer_config(**overrides), tmp_path, device=device)
    trainer._snapshot_population()
    lines = [trainer.update() for _ in range(updates)]
    monkeypatch.undo()
    return trainer, lines


def test_trainer_route_a_router_with_cpu_population_trains_identically(tmp_path, device,
                                                                       monkeypatch):
    plain, plain_lines = train(tmp_path / "plain", device, monkeypatch, offload=False)
    fast, fast_lines = train(tmp_path / "offload", device, monkeypatch, offload=True)
    assert fast.population.snapshot_device == torch.device("cpu")
    assert plain.population.snapshot_device is None
    assert len(fast.population.models) >= 2
    assert all(device_of(m).type == "cpu" for m in fast.population.models.values())
    assert device_of(fast.actor).type == torch.device(device).type
    assert not fast.rollout_snapshots      # nothing copied back to the device
    heads = fast.collector.snapshot_heads
    assert heads is not None and heads.slots
    assert all(t.device.type == torch.device(device).type for t in heads.tensors.values())
    for line in fast_lines:
        assert line["snapshot_heads"]["slots"] and np.isfinite(line["actor_grad_norm"])
    if torch.device(device).type == "cpu":
        for before, after in zip(plain_lines, fast_lines):
            assert comparable(before) == comparable(after)
        for a, b in zip(plain.actor.parameters(), fast.actor.parameters()):
            assert torch.equal(a, b)
        assert torch.equal(plain.generator.get_state(), fast.generator.get_state())
    else:
        for a, b in zip(plain.actor.parameters(), fast.actor.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    # Resume: the population loads back onto the CPU, and training continues.
    checkpoint = fast.save()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    reference = torch.load(plain.save(), map_location="cpu", weights_only=False)
    assert payload["population"]["snapshots"].keys() == reference["population"]["snapshots"].keys()
    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device", lambda self: "cpu")
    resumed = HistoryTrainer(trainer_config(updates=3), tmp_path / "resumed", device=device,
                             resume=checkpoint)
    assert all(device_of(m).type == "cpu" for m in resumed.population.models.values())
    line = resumed.update()
    assert line["snapshot_heads"]["slots"] and np.isfinite(line["actor_grad_norm"])
    assert all(device_of(m).type == "cpu" for m in resumed.population.models.values())


def test_trainer_schedule_off_arm_copies_cpu_snapshots_to_the_rollout_device(tmp_path, device,
                                                                            monkeypatch):
    # An off arm of the merge schedule runs snapshot modules, so they get rollout-device
    # copies for that arm; the next merged arm drops them again.
    plain, plain_lines = train(tmp_path / "plain", device, monkeypatch, offload=False, updates=3,
                               batch_snapshot_policies_schedule="1:on,1:off,1:on")
    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device", lambda self: "cpu")
    fast = HistoryTrainer(trainer_config(updates=3,
                                         batch_snapshot_policies_schedule="1:on,1:off,1:on"),
                          tmp_path / "offload", device=device)
    fast._snapshot_population()
    fast_lines = [fast.update()]
    assert not fast.rollout_snapshots
    fast_lines.append(fast.update())
    assert not fast_lines[1]["rollout_batch_snapshot_policies"]
    assert fast.rollout_snapshots
    assert all(device_of(m).type == torch.device(device).type
               for m in fast.rollout_snapshots.values())
    fast_lines.append(fast.update())
    assert not fast.rollout_snapshots
    assert all(device_of(m).type == "cpu" for m in fast.population.models.values())
    if torch.device(device).type == "cpu":
        # The off arm's device copies are new actor objects, so their public caches
        # are new too: only the cumulative cache pass counters differ.
        counters = {"cache", "collection_cache"}
        for before, after in zip(plain_lines, fast_lines):
            assert ({k: v for k, v in comparable(before).items() if k not in counters}
                    == {k: v for k, v in comparable(after).items() if k not in counters})
            assert before["cache"]["encoded_tokens"] == after["cache"]["encoded_tokens"]
        for a, b in zip(plain.actor.parameters(), fast.actor.parameters()):
            assert torch.equal(a, b)
        assert torch.equal(plain.generator.get_state(), fast.generator.get_state())


def test_trainer_picks_the_cpu_only_for_fully_merged_off_cpu_runs(tmp_path):
    trainer = HistoryTrainer(trainer_config(), tmp_path / "cpu")
    assert trainer.stacked_snapshot_device() is None        # learner on the CPU
    trainer.device = torch.device("cuda")
    assert trainer.stacked_snapshot_device() == "cpu"
    for overrides in (dict(batch_snapshot_encoder=False),
                      dict(batch_snapshot_encoder=False, batch_snapshot_policies=False)):
        trainer.config = trainer_config(**overrides)
        assert trainer.stacked_snapshot_device() is None
    trainer.config = trainer_config(batch_snapshot_policies=False,
                                    batch_snapshot_policies_schedule="2:off,1:on")
    assert trainer.stacked_snapshot_device() == "cpu"


# ---- 5. fault-safe stacked copy -----------------------------------------------------------

class Boom(RuntimeError):
    pass


def fail_on_call(monkeypatch, owner, name, call):
    """Make ``owner.name`` raise on its ``call``-th use (1-based), then behave normally."""
    real = getattr(owner, name)
    seen = [0]

    def failing(*args, **kwargs):
        seen[0] += 1
        if seen[0] == call:
            raise Boom(f"injected failure in {name}")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, failing)
    return seen


def assert_invalidated(heads):
    assert heads.tensors is None and not heads.slots
    assert heads.capacity == SLOT_STEP and heads.config is None and heads.eps is None


def assert_rebuilds_exactly(heads, actors):
    for identity, actor in actors.items():
        index = heads.slot(identity, actor)
        values = _head_values(actor)
        if heads.encoder:
            values.update(hsb._encoder_values(actor))
        assert heads.tensors.keys() == values.keys()
        for name, value in values.items():
            assert torch.equal(heads.tensors[name][index].cpu(), value.cpu()), (identity, name)


@pytest.mark.parametrize("call", [1, 3, 7])
def test_failure_mid_resize_invalidates_then_rebuilds(monkeypatch, device, call):
    heads = SnapshotHeads(encoder=True, device=device)
    actors = {i: small_actor(i) for i in range(1, 6)}
    for identity in range(1, 5):
        heads.slot(identity, actors[identity])
    assert heads.capacity == 4
    fail_on_call(monkeypatch, hsb.torch, "zeros", call)
    with pytest.raises(Boom):
        heads.slot(5, actors[5])           # 4 -> 8 slots: the resize fails partway
    monkeypatch.undo()
    assert_invalidated(heads)
    assert_rebuilds_exactly(heads, actors)
    assert heads.capacity == 8


@pytest.mark.parametrize("call", [1, 4])
def test_failure_mid_shrink_invalidates_then_rebuilds(monkeypatch, call):
    heads = SnapshotHeads()
    actors = {i: small_actor(i) for i in range(1, 22)}
    for identity, actor in actors.items():
        heads.slot(identity, actor)
    assert heads.capacity == 24
    fail_on_call(monkeypatch, torch.Tensor, "clone", call)
    with pytest.raises(Boom):
        heads.retain({1, 2, 3})            # need 4 slots of 24: shrink, fails partway
    monkeypatch.undo()
    assert_invalidated(heads)
    kept = {i: actors[i] for i in (1, 2, 3)}
    assert_rebuilds_exactly(heads, kept)
    assert [heads.slots[i].index for i in (1, 2, 3)] == [0, 1, 2]


@pytest.mark.parametrize("call", [1, 5, 12])
def test_failure_mid_overwrite_invalidates_then_rebuilds(monkeypatch, device, call):
    heads = SnapshotHeads(encoder=True, device=device)
    actors = {i: small_actor(i) for i in range(1, 4)}
    for identity, actor in actors.items():
        heads.slot(identity, actor)
    with torch.no_grad():                  # identity 2 changes: its slot is rewritten
        for parameter in actors[2].parameters():
            parameter.add_(0.5)
    fail_on_call(monkeypatch, torch.Tensor, "copy_", call)
    with pytest.raises(Boom):
        heads.slot(2, actors[2])
    monkeypatch.undo()
    # A half-written slot is never trusted: every identity is rewritten from its source.
    assert_invalidated(heads)
    writes = heads.writes
    assert_rebuilds_exactly(heads, actors)
    assert heads.writes == writes + 3


# ---- 6. CPU-first checkpoint resume -------------------------------------------------------

def test_checkpoints_load_onto_the_cpu_memory_mapped(tmp_path, monkeypatch):
    from train import ckpt
    from train.history_model import (checkpoint_payload, load_history_checkpoint,
                                     save_history_checkpoint)

    actor, critic = fresh_player(HistoryPolicyConfig(**ROUTE_A), 5)
    path = tmp_path / "zip.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="l", seed=5))
    calls = []
    real = torch.load

    def spying(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(ckpt.torch, "load", spying)
    loaded, _, payload = load_history_checkpoint(path, "cpu")
    assert calls == [dict(map_location="cpu", weights_only=False, mmap=True)]
    assert weights_digest(loaded.state_dict()) == weights_digest(actor.state_dict())
    # A legacy (non-zip) file cannot be mapped: the plain read takes over.
    legacy = tmp_path / "legacy.pt"
    torch.save({**payload, "schema_version": ckpt.SCHEMA_VERSION}, legacy,
               _use_new_zipfile_serialization=False)
    calls.clear()
    again, _, _ = load_history_checkpoint(legacy, "cpu")
    assert [c.get("mmap") for c in calls] == [True, None]
    assert weights_digest(again.state_dict()) == weights_digest(actor.state_dict())


def test_resume_is_cpu_first_and_restores_the_exact_state(tmp_path, device, monkeypatch):
    from train import ckpt
    from train.history_model import load_history_checkpoint_payload

    trainer, _ = train(tmp_path / "run", device, monkeypatch, offload=True)
    checkpoint = trainer.save()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    from train import history_population
    from train.history_population import snapshot_weights

    loads, moved = [], []
    real_load = torch.load

    def spying_load(*args, **kwargs):
        loads.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    real_copy_actor = history_population.copy_actor

    def spying_copy(actor, target=None):
        moved.append(None if target is None else torch.device(target).type)
        return real_copy_actor(actor, target)

    monkeypatch.setattr(ckpt.torch, "load", spying_load)
    monkeypatch.setattr(history_population, "copy_actor", spying_copy)
    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device", lambda self: "cpu")
    resumed = [HistoryTrainer(trainer_config(updates=3), tmp_path / f"resumed{k}", device=device,
                              resume=checkpoint) for k in range(2)]
    monkeypatch.undo()
    assert loads == ["cpu", "cpu"]                        # never mapped onto the GPU
    assert moved and set(moved) == {"cpu"}                 # snapshots copied straight to the CPU
    for run in resumed:
        assert run.lineage == saved["lineage"] == trainer.lineage
        for (name, value), param in zip(saved["model"].items(), run.actor.state_dict().values()):
            assert torch.equal(param.cpu(), value), name
        for name, optimizer in (("actor", run.actor_optimizer), ("critic", run.critic_optimizer)):
            state = optimizer.state_dict()["state"]
            for index, entry in saved["optimizer"][name]["state"].items():
                for key, value in entry.items():
                    assert torch.equal(state[index][key].cpu(), value.cpu()), (name, index, key)
                assert state[index]["step"].device.type == "cpu"
                assert state[index]["exp_avg"].device.type == torch.device(device).type
        assert torch.equal(run.generator.get_state(), saved["rng"]["sampler"].cpu())
        assert run.rng.bit_generator.state == saved["rng"]["numpy"]
        assert all(device_of(m).type == "cpu" for m in run.population.models.values())
        for identity, model in run.population.models.items():
            meta = saved["population"]["snapshots"][identity]["metadata"]
            assert weights_digest(snapshot_weights(model)) == meta["sha256"]
    # The resumed actor computes what the saved one computed.
    actor, _, _ = load_history_checkpoint_payload(saved, "cpu")
    _, _, inputs = probe_inputs(actor, "cpu")
    with torch.no_grad():
        expected = actor.candidate_log_probs(inputs)
        got = resumed[0].actor.candidate_log_probs(probe_inputs(actor, device)[2])
    if torch.device(device).type == "cpu":
        assert torch.equal(got, expected)
    else:
        torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-5)
    # Two resumes of one checkpoint take the same next training step.
    monkeypatch.setattr(HistoryTrainer, "stacked_snapshot_device", lambda self: "cpu")
    lines = [run.update() for run in resumed]
    if torch.device(device).type == "cpu":
        assert comparable(lines[0]) == comparable(lines[1])
        for a, b in zip(resumed[0].actor.parameters(), resumed[1].actor.parameters()):
            assert torch.equal(a, b)
