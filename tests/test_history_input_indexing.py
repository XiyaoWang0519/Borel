"""Collector input planning (``input_indexing``): snapshot-head slots are checked
once per frozen collection instead of at every vector step, with the same arrays,
choices and generator stream, and a weight change inside the interval still
fails the collection."""
import numpy as np
import pytest
import torch

from train import history_rollout as rollout
from train import history_snapshot_batch as snapshot_batch
from train.history_snapshot_batch import SnapshotHeads
import tests.test_history_snapshot_batch as snapshot_tests


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA acceptance")
    return request.param


@pytest.fixture(autouse=True)
def strict_fp32():
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def count_signatures(monkeypatch):
    calls = []
    original = snapshot_batch.head_signature

    def counted(actor):
        calls.append(actor)
        return original(actor)

    monkeypatch.setattr(snapshot_batch, "head_signature", counted)
    return calls


def test_slot_trusted_inside_interval_and_rechecked_at_its_end(monkeypatch):
    policies = snapshot_tests.players((1, 2), "cpu")
    heads = SnapshotHeads()
    calls = count_signatures(monkeypatch)
    # Outside an interval every call checks the live parameters.
    assert heads.slot(1, policies[1]) == heads.slot(1, policies[1])
    assert len(calls) == 2
    calls.clear()
    with heads.frozen_interval():
        first = [heads.slot(1, policies[1]), heads.slot(2, policies[2])]
        for _ in range(5):
            assert [heads.slot(1, policies[1]), heads.slot(2, policies[2])] == first
        assert len(calls) == 2                      # one check per identity
    assert len(calls) == 4                          # and one more each at the end
    writes = heads.writes
    # A different actor object for an identity is never served from the trust.
    other = snapshot_tests.players((1,), "cpu", seed=77)[1]
    with heads.frozen_interval():
        heads.slot(1, policies[1])
        heads.slot(1, other)
    assert heads.writes == writes + 1
    with pytest.raises(RuntimeError, match="nested"):
        with heads.frozen_interval():
            with heads.frozen_interval():
                pass


def test_weight_change_inside_interval_fails_and_drops_the_slot():
    policies = snapshot_tests.players((1, 2), "cpu")
    heads = SnapshotHeads()
    with pytest.raises(RuntimeError, match=r"identities \[1\]"):
        with heads.frozen_interval():
            heads.slot(1, policies[1])
            heads.slot(2, policies[2])
            with torch.no_grad():
                next(policies[1].private.parameters()).add_(1.0)
    assert 1 not in heads.slots and 2 in heads.slots
    writes = heads.writes
    heads.slot(1, policies[1])                      # rewritten from the new weights
    assert heads.writes == writes + 1
    # An error already in flight is not masked by the end-of-interval check.
    with pytest.raises(KeyError):
        with heads.frozen_interval():
            heads.slot(1, policies[1])
            with torch.no_grad():
                next(policies[1].private.parameters()).add_(1.0)
            raise KeyError("first")
    assert 1 not in heads.slots


@pytest.mark.parametrize("decoder", [False, True])
def test_frozen_collection_is_bitwise_the_unfrozen_one(device, decoder, monkeypatch):
    policies = (snapshot_tests._decoder_players((0, 1, 2, 3), device, decoder_layers=3,
                                                query_slots=4, obs_mode="private_only")
                if decoder else snapshot_tests.players((0, 1, 2, 3), device))
    options = dict(paged_cache=True, page_span=True, batch_snapshot_encoder=True)
    calls = count_signatures(monkeypatch)
    plain, _ = snapshot_tests.run_collector(device, True, kv_cache=True, steps=48,
                                            policies=policies, **options)
    unfrozen_calls = len(calls)
    calls.clear()
    original = rollout.HistoryCollector.collect

    def frozen(self, steps, version=None):          # as the trainer collects
        with self.frozen_weights():
            return original(self, steps, version)

    monkeypatch.setattr(rollout.HistoryCollector, "collect", frozen)
    fast, _ = snapshot_tests.run_collector(device, True, kv_cache=True, steps=48,
                                           policies=policies, **options)
    # Bitwise on CPU; allow 1-ULP CUDA paged-KV noise (as in test_history_paged_cache).
    snapshot_tests.assert_same_collection(
        plain, fast, float_atol=2e-6 if device == "cuda" else 0.0)
    assert 0 < len(calls) < unfrozen_calls / 4


def test_frozen_collection_detects_snapshot_mutation(device):
    policies = snapshot_tests.players((0, 1, 2, 3), device)
    collector, _ = snapshot_tests.run_collector(device, True, kv_cache=False, steps=12,
                                                policies=policies)
    with pytest.raises(RuntimeError, match="snapshot weights changed"):
        with collector.frozen_weights():
            collector.collect(3)
            with torch.no_grad():
                next(policies[1].private.parameters()).mul_(0.5)
            collector.collect(3)
    # The stale slot was dropped: the next collection rewrites it and runs.
    with collector.frozen_weights():
        collector.collect(3)


def test_input_indexing_bench_is_deterministic():
    from bench.history_input_indexing import run

    first = run(envs=8, identities=3, warmup=6, steps=8, seed=3, threads=1)
    second = run(envs=8, identities=3, warmup=6, steps=8, seed=3, threads=1)
    assert first["steps"] == 8 and first["host_arrays"] > 0
    assert first["fingerprint"] == second["fingerprint"]
    assert np.isfinite(first["plan_ms_median"])
