"""Adam capture is local to one update, after reduction and clipping."""
import copy

import pytest
import torch

from train.history_adam_graph import AdamStepGraph
from train.history_config import HistoryPPOConfig


def test_learner_adam_graph_is_opt_in_and_requires_fused_fp32():
    assert not HistoryPPOConfig().learner_adam_graph
    assert HistoryPPOConfig(learner_adam_graph=True, fused_adam=True).learner_adam_graph
    for fused, tf32 in ((False, False), (True, True)):
        with pytest.raises(ValueError, match="learner_adam_graph"):
            HistoryPPOConfig(learner_adam_graph=True, fused_adam=fused, tf32=tf32)


def _create(device):
    params = [torch.nn.Parameter(torch.arange(n, device=device, dtype=torch.float32) / 16)
              for n in (41, 1024, 8192, 65, 32)]
    return params, [torch.optim.Adam(ps, lr=lr, fused=True) for ps, lr in
                    ((params[:3], 0.001), (params[3:], 0.0003))]


def _same(left, right):
    for x, y in zip(left[0], right[0], strict=True):
        assert torch.equal(x.detach().view(torch.int32), y.detach().view(torch.int32))
        if x.grad is None:
            assert y.grad is None
        else:
            assert torch.equal(x.grad.view(torch.int32), y.grad.view(torch.int32))
    for a, b in zip(left[1], right[1], strict=True):
        x, y = a.state_dict(), b.state_dict()
        assert x["param_groups"] == y["param_groups"]
        assert not any(g["capturable"] for g in y["param_groups"])
        assert x["state"].keys() == y["state"].keys()
        for k, state in x["state"].items():
            for name, v in state.items():
                assert torch.equal(v.reshape(-1).view(torch.int32),
                                   y["state"][k][name].reshape(-1).view(torch.int32))


def test_eager_fallback_cpu():
    a = _create("cpu")
    b = _create("cpu")
    graph = AdamStepGraph(*b[1], fixed_grads=False)
    for _ in range(3):
        for x, y in zip(a[0], b[0]):
            x.grad = torch.ones_like(x)
            y.grad = x.grad.clone()
        for opt in a[1]:
            opt.step()
        graph.step()
        _same(a, b)
    assert graph.replays == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA optimizer capture")
@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("change", ["missing", "late", "skip", "lr", "hook", "replace", "load"])
def test_two_optimizers_are_bitwise_exact_through_state_changes(fixed, change):
    a = _create("cuda")
    b = _create("cuda")
    graph = AdamStepGraph(*b[1], fixed_grads=fixed)
    views = [torch.empty_like(p) for p in b[0]]
    seen = []
    for i in range(10):
        if i == 7:
            if change == "lr":
                for opts in (a[1], b[1]):
                    opts[1].param_groups[0]["lr"] *= 0.7
            elif change == "hook":
                b[1][0].register_step_post_hook(lambda *_: seen.append(i))
            elif change == "replace":
                views[1] = torch.empty_like(views[1])
            elif change == "load":
                b[1][0].load_state_dict(copy.deepcopy(a[1][0].state_dict()))
        for opt in a[1] + b[1]:
            opt.zero_grad(set_to_none=True)
        for j, (x, y) in enumerate(zip(a[0], b[0])):
            if j == 2 and (change == "skip" or (change == "missing" and i == 7)
                           or (change == "late" and i == 0)):
                continue
            grad = torch.arange(x.numel(), device=x.device, dtype=x.dtype).remainder(13) - i
            grad.mul_(1e-6 if i % 2 else 0.5)
            x.grad = grad
            y.grad = views[j].copy_(grad) if fixed else grad.clone()
        for params in (a[0], b[0]):
            torch.nn.utils.clip_grad_norm_(params, 10.)
        for opt in a[1]:
            opt.step()
        graph.step()
        _same(a, b)
    expected = {"skip": 9, "missing": 8, "late": 8, "replace": 6 if fixed else 9}
    assert graph.replays == expected.get(change, 6)
    assert seen == ([7, 8, 9] if change == "hook" else [])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fixed", [False, True])
def test_clip_graph_matches_full_fused_updates_and_rejects_stale_views(device, fixed):
    from train.history_clip_graph import GradientClipGraph
    from train.history_gradients import ActorGradientClipper

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    assert not HistoryPPOConfig().learner_clip_graph
    with pytest.raises(ValueError, match="learner_clip_graph"):
        HistoryPPOConfig(learner_clip_graph=True, tf32=True)
    a, b = _create(device), _create(device)
    original = ActorGradientClipper(a[0][:3], a[0][:2])
    live = ActorGradientClipper(b[0][:3], b[0][:2])
    graph = GradientClipGraph(live, b[0][3:], .5, fixed_grads=fixed)
    adam = AdamStepGraph(*b[1], fixed_grads=True)
    storage = [torch.empty_like(p) for p in b[0]]
    for step in range(9):
        for i, (x, y) in enumerate(zip(a[0], b[0])):
            x.grad = torch.randn_like(x) * (5. if step % 2 else .0001)
            y.grad = storage[i].copy_(x.grad) if fixed and step != 6 else x.grad.clone()
            if (step == 3 and i == 1) or (step == 4 and i >= 3):
                x.grad = y.grad = None
        norm, encoder = original(.5)
        critic = torch.nn.utils.clip_grad_norm_(a[0][3:], .5)
        n, c, e = graph()
        assert len(encoder) == len(e)
        for u, v in zip((norm, critic, *encoder), (n, c, *e), strict=True):
            assert torch.equal(u.view(torch.int32), v.view(torch.int32))
        for opt in a[1]:
            opt.step()
        adam.step()
        _same(a, b)
    assert graph.replays == (6 - int(fixed) if device == "cuda" else 0)
    if device == "cuda":
        assert adam.replays > 0
    # Keep the caller's finite check effective even after successful replays.
    for p, g in zip(b[0], storage, strict=True):
        p.grad = g.fill_(.1)
    b[0][0].grad[0] = float("inf")
    n, _, _ = graph()
    assert not torch.isfinite(n)
