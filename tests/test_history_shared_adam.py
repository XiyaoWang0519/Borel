"""Local IPC Adam parity, private storage restoration and replica disagreement."""
from __future__ import annotations

import copy
from datetime import timedelta
import os
from types import SimpleNamespace

import pytest
import torch
from torch import distributed as dist, nn

from train.history_adam_graph import AdamStepGraph
from train.history_config import HistoryPPOConfig, parse_resume_overrides
from train.history_shared_adam import SharedAdam, _matches, _sizes, _views
from train.history_shared_reduce import SharedGpuReducer


def test_shared_adam_opt_in_requires_stable_optimizer_graph():
    assert not HistoryPPOConfig().ddp_shared_adam
    assert parse_resume_overrides(["ddp_shared_adam=true"]) == {"ddp_shared_adam": True}
    with pytest.raises(ValueError, match="requires learner_adam_graph"):
        HistoryPPOConfig(ddp_shared_adam=True)
    flags = dict(ddp_shared_adam=True, learner_adam_graph=True, fused_adam=True, tf32=False)
    with pytest.raises(ValueError, match="parameter addresses"):
        HistoryPPOConfig(learner_cuda_graphs=True, **flags)
    assert HistoryPPOConfig(**flags).ddp_shared_adam


def test_chunk_comparison_includes_scalar_steps_alignment_and_signed_zeros():
    items = [torch.ones(21, 13), torch.zeros(1), torch.tensor(7.), torch.randn(4, 7)]
    flat = torch.zeros(sum(_sizes(items)))
    views = _views(flat, items)
    assert all(v.storage_offset() % 64 == 0 for v in views)
    torch._foreach_copy_(views, items)
    assert _matches(flat, items, 64)
    assert not _matches(flat[:-1], items, 64)
    assert not _matches(flat, [], 64)
    for i, v in enumerate(views):
        if i == 1:
            v.neg_()
        else:
            v.add_(1)
        assert not _matches(flat, items, 64)
        v.copy_(items[i])
    assert _matches(flat, items)


def test_failed_interval_rebinds_without_copying_partial_state():
    shared = SharedAdam(SimpleNamespace())
    p = nn.Parameter(torch.tensor([1., 2.]))
    pointer = p.data_ptr()
    with pytest.raises(RuntimeError, match="aborted"), shared.interval(), torch.no_grad():
        shared.views = [torch.zeros_like(p)]
        shared.items = [p]
        shared.original = [p.detach()]
        p.set_(shared.views[0])
        p.add_(3)
        raise RuntimeError("aborted")
    assert p.data_ptr() == pointer and p.tolist() == [1., 2.]
    assert not shared.original and not shared.items


def _optimizers(models):
    return [torch.optim.Adam(model.parameters(), fused=True, lr=1.e-3 / (i+1))
            for i, model in enumerate(models)]


def _worker(rank, rendezvous):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(553)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        models = nn.ModuleList([nn.Sequential(nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 5)),
                                nn.Linear(7, 1)]).to(device)
        ref = copy.deepcopy(models)
        opts, ref_opts = _optimizers(models), _optimizers(ref)
        params = list(models.parameters())
        private = [p.data_ptr() for p in params]
        reducer = SharedGpuReducer(sum(p.numel() for p in params) + 1, device, rank, 2)
        shared = SharedAdam(reducer)
        torch.manual_seed(777 + rank)
        for cycle in range(2):
            graph = AdamStepGraph(*opts, fixed_grads=True)
            ordinary = AdamStepGraph(*ref_opts, fixed_grads=True)
            with shared.interval():
                for step in range(5):
                    for i, p in enumerate(params):
                        p.grad = None if i == step else torch.randn_like(p)
                    n = reducer.average_gradients(params, not rank or step % 2 == 0)
                    assert n == 2 - step % 2
                    for p, q in zip(params, ref.parameters(), strict=True):
                        q.grad = p.grad.clone()
                    nn.utils.clip_grad_norm_(params, .4)
                    nn.utils.clip_grad_norm_(ref.parameters(), .4)
                    for opt in ref_opts:
                        opt.step()
                    shared.step(graph)
                    live = shared._state(graph)
                    if not step:
                        addresses = [x.data_ptr() for x in live]
                    else:
                        assert all(x.data_ptr() != addr for x, addr in zip(live, addresses, strict=True))
                    for a, b in zip(live, shared._state(ordinary), strict=True):
                        assert torch.equal(a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32))
                    assert all(int(opt.state[p]["step"]) == cycle * 5 + step + 1
                               for opt in opts for p in opt.param_groups[0]["params"])
                assert graph.replays == (0 if rank else 4)
                assert shared.received == (4 if rank else 0)
                assert shared.shared == 4
            assert addresses == [x.data_ptr() for x in shared._state(graph)]
            assert private == [p.data_ptr() for p in params]
            assert all(torch.equal(a, b) for a, b in zip(shared._state(graph), shared._state(ordinary)))
        graph = AdamStepGraph(*opts, fixed_grads=True)
        with pytest.raises(RuntimeError, match="differ before device sharing"), shared.interval():
            shared.step(graph)
            if rank:
                opts[0].state[params[0]]["exp_avg"][0, 0].add_(1.)
            shared.step(graph)
        assert private == [p.data_ptr() for p in params]
        shared.close()
        for p in params:
            p.grad = None
        reducer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_gloo_available(), reason="needs CUDA IPC and Gloo")
def test_two_local_ranks_replay_receive_restore_and_reject_bad_state(tmp_path, capfd):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
    assert "Producer process has been terminated" not in capfd.readouterr().err
