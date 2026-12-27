"""The second IPC slice cannot change the clipping inputs or the padding count."""
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from train.history_config import HistoryPPOConfig, config_dict, parse_resume_overrides
from train.history_ppo import HistoryTrainer
from train.history_router_reduce import RouterGradientOverlap, _partition
from train.history_shared_reduce import SharedGpuReducer


def _models(device="cpu"):
    actor = nn.Module()
    actor.stem = nn.Linear(8, 8, bias=False)
    router = actor.candidate_router = nn.Module()
    router.board_in_proj = nn.Linear(8, 8, bias=False)
    router.other = nn.Linear(8, 8, bias=False)
    router.coda_norm = nn.LayerNorm(8)
    critic = nn.Linear(8, 1)
    actor.to(device)
    critic.to(device)
    return actor, [*actor.parameters(), *critic.parameters()]


def test_overlap_is_optional_and_validated():
    assert "ddp_overlap_router" not in config_dict(HistoryPPOConfig())
    assert parse_resume_overrides(["ddp_overlap_router=true"]) == {"ddp_overlap_router": True}
    kwargs = dict(ddp_overlap_router=True, candidate_router_width=384, candidate_router_rounds=4)
    assert HistoryPPOConfig(**kwargs).ddp_overlap_router
    for bad in (dict(candidate_router_width=192),
                dict(candidate_router_rounds=2), dict(learner_cuda_graphs=True)):
        with pytest.raises(ValueError, match="ddp_overlap_router"):
            HistoryPPOConfig(**(kwargs | bad))


def test_reordered_slices_preserve_alignment_and_cover_each_parameter_once():
    actor, params = _models()
    early, late = _partition(actor, params)
    assert [id(p) for p in early] == [id(p) for p in params[1:3]]
    assert [id(p) for p in late] == [id(p) for p in params[:1] + params[3:]]
    with pytest.raises(ValueError, match="duplicates"):
        _partition(actor, params + params[:1])
    with pytest.raises(ValueError, match="actor parameters"):
        _partition(actor, list(reversed(params)))
    actor.stem = nn.Linear(7, 8)
    actor.stem.bias = None
    with pytest.raises(ValueError, match="aligned"):
        _partition(actor, list(actor.parameters()))


def _cpu_reducer(monkeypatch, actor, params):
    """Simulate caller, worker and leader on CPU, retaining the real hook and thread."""
    size = sum(p.numel() for p in params) + 1
    leader = torch.zeros(size)
    r = SimpleNamespace(device=torch.device("cpu"), leaders=[0], is_leader=True,
                        buffer=torch.zeros(size), accumulator=leader, leader_sum=leader,
                        peers=[], fused_local_sum=False, leader_group=None)
    event = SimpleNamespace(record=lambda stream: None, synchronize=lambda: None)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    return RouterGradientOverlap(r, actor, params)


def test_mixed_chunks_never_publish_a_partial_gradient(monkeypatch):
    actor, params = _models()
    overlap = _cpu_reducer(monkeypatch, actor, params)
    t = HistoryTrainer.__new__(HistoryTrainer)
    t.router_overlap = overlap
    t.config = HistoryPPOConfig()
    t.learner_graphs = None
    t.microbatches = 0
    t.advantage_moments = (0., 1.)
    t.learn_mark = lambda *_: None
    t.buffer = SimpleNamespace(match_chunks=lambda rows, *_: [rows[:2], rows[2:]])
    t.minibatch_loss = lambda rows, **_: {
        "policy_total": sum(p.sum() * float(rows[0]) for p in params)}
    try:
        t._accumulate_chunks(np.array([1, 1, 7]), scale=2.)
        assert t.microbatches == 2 and overlap.pending is not None
        assert overlap.average(True) == 1
        assert all(torch.allclose(p.grad, torch.full_like(p, 6.)) for p in params)
        ids = [id(p.grad) for p in params]
        with pytest.raises(RuntimeError, match="cleared"), overlap.watch():
            pass
        for p in params:
            p.grad = None
        with overlap.watch():
            overlap.early[1].sum().backward()
            assert overlap.pending is None
            (overlap.early[0].sum() * 2.).backward()
            assert overlap.pending is not None
            (params[0].sum() * 5.).backward()
        assert not overlap.early[0]._post_accumulate_grad_hooks
        assert overlap.average(True) == 1
        assert ids == [id(p.grad) for p in params]
        assert [(p.grad.flatten()[0]).item() for p in params[:4]] == [5., 2., 1., 0.]
        # Padding contributions must ignore all the previous nonzero gradients.
        assert overlap.average(False) == 0
        assert not torch.count_nonzero(overlap.reducer.buffer)
        assert overlap.counts == dict(early=2, deferred=0, padding=1)
    finally:
        overlap.close()


def test_unready_parameter_defers_publication_and_hook_cleanup_on_error(monkeypatch):
    actor, params = _models()
    overlap = _cpu_reducer(monkeypatch, actor, params)
    try:
        with pytest.raises(ArithmeticError), overlap.watch():
            raise ArithmeticError
        assert not overlap.early[0]._post_accumulate_grad_hooks
        with overlap.watch():
            overlap.early[0].sum().backward()
        assert overlap.pending is None and overlap.average(True) == 1
        assert torch.all(overlap.early[0].grad == 1.) and torch.all(overlap.early[1].grad == 0.)
    finally:
        overlap.close()


def _worker(rank, world, devices, rendezvous):
    torch.cuda.set_device(devices[rank])
    device = torch.device("cuda", devices[rank])
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=100))
    try:
        actor, params = _models(device)
        reducer = SharedGpuReducer(sum(p.numel() for p in params) + 1,
                                   device, rank, world, fused_local_sum=True)
        overlap = RouterGradientOverlap(reducer, actor, params)
        ids = None
        for step, active in enumerate([world, world - 1, 1, 0, world]):
            real = rank < active
            gen = torch.Generator(device=device).manual_seed(step * 8 + rank)
            grads = [torch.randn(p.shape, device=device, generator=gen) for p in params]
            # Leave one gradient missing on rank one. No rank can skip a barrier.
            if rank == 1:
                grads[2] = None
            previous = [torch.randn(p.shape, device=device, generator=gen) for p in params]
            for p, g, initial in zip(params, grads, previous):
                p.grad = initial.clone() if g is None else initial + g
            assert reducer.average_gradients(params, real) == active
            expected = [p.grad.clone() for p in params] if active else []
            for p in params:
                p.grad = None
            if real:
                for p, initial in zip(params, previous):
                    p.grad = initial.clone()
                with overlap.watch(accumulated=True):
                    torch.autograd.backward([p for p, g in zip(params, grads) if g is not None],
                                            [g for g in grads if g is not None])
                    assert (overlap.pending is not None) == (rank != 1)
            assert overlap.average(real) == active
            if active:
                assert all(torch.equal(p.grad.view(torch.int32), g.view(torch.int32))
                           for p, g in zip(params, expected, strict=True))
                live = [id(p.grad) for p in params]
                assert ids is None or ids == live
                ids = live
                torch.nn.utils.clip_grad_norm_(params, .1 * (rank + 1))
                dist.barrier()
                assert torch.linalg.vector_norm(torch.cat([p.grad.ravel() for p in params])).item() == (
                    pytest.approx(.1 * (rank + 1), rel=2e-5))
        for p in params:
            p.grad = None
        overlap.close()
        reducer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("spread", [False, True])
def test_ipc_early_and_deferred_slices_match_single_sum(tmp_path, spread):
    pytest.importorskip("triton")
    if spread and torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    world = 4
    devices = [i % 2 if spread else 0 for i in range(world)]
    mp.spawn(_worker, args=(world, devices, (tmp_path / "rendezvous").as_uri()), nprocs=world)


def test_final_chunk_waits_for_each_leaf_even_with_existing_gradients(monkeypatch):
    actor, params = _models()
    overlap = _cpu_reducer(monkeypatch, actor, params)
    try:
        for p in params:
            p.grad = torch.ones_like(p)
        with overlap.watch(accumulated=True):
            overlap.early[0].sum().backward()
            assert overlap.pending is None
        assert overlap.average(True) == 1
        assert overlap.counts["deferred"] == 1
        assert torch.all(overlap.early[0].grad == 2) and torch.all(overlap.early[1].grad == 1)
    finally:
        overlap.close()


@pytest.mark.usefixtures("single_thread")
def test_compiled_router_publishes_complete_gradients(monkeypatch):
    from bench.learner_fusion_bench import batch, dynamo_counts, models
    from train.common.learner_fusion import accelerated

    torch.manual_seed(13)
    torch._dynamo.reset()
    actor = models(2, False)[0]
    inputs, _ = batch(2, 3, "cpu")
    with torch.no_grad():
        rank = actor.rank_out()
        state = actor.decision_states(None, inputs, rank_out=rank)
    args = state, inputs.cand, inputs.offsets, inputs.rows, inputs.obs, actor.rank_tokens(rank), True
    params = list(actor.parameters())
    early, _ = _partition(actor, params)

    def loss():
        logits, features, _ = actor.router_core(*args)
        return logits.sum() + features.square().mean()

    reference = torch.autograd.grad(loss(), early)
    before, breaks, _ = dynamo_counts()
    with accelerated(actor, fused_layer_norm=False, compile_learner=True):
        objective = loss()
        assert dynamo_counts()[:2] == (before + 1, breaks)
        # Install the real post-accumulate hooks after Dynamo traces the forward.
        overlap = _cpu_reducer(monkeypatch, actor, params)
        try:
            with overlap.watch():
                objective.backward()
            assert overlap.pending is not None
            assert overlap.average(True) == 1
            assert overlap.counts == dict(early=1, deferred=0, padding=0)
            for param, expected in zip(early, reference, strict=True):
                torch.testing.assert_close(param.grad, expected, atol=1e-5, rtol=1e-5)
        finally:
            overlap.close()
