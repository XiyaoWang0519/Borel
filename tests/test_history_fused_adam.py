"""Both Adam implementations must be able to resume either kind of checkpoint."""
import pytest
import torch

from train.history_optimizer import _restore_adam, make_optimizers
from train.history_ppo import HistoryPPOConfig, HistoryTrainer


@pytest.mark.parametrize("critic_lr", [None, 0.002])
def test_make_optimizers_preserves_parameter_order_and_learning_rates(critic_lr):
    actor = torch.nn.Linear(3, 2)
    critic = torch.nn.Linear(2, 1)
    config = HistoryPPOConfig(lr=0.003, critic_lr=critic_lr)
    actor_opt, critic_opt = make_optimizers(actor, critic, config, torch.device("cpu"))
    for model, optimizer, lr in (
        (actor, actor_opt, config.lr),
        (critic, critic_opt, config.lr if critic_lr is None else critic_lr),
    ):
        (group,) = optimizer.param_groups
        assert group["fused"] is None
        assert group["lr"] == lr
        for actual, expected in zip(group["params"], model.parameters(), strict=True):
            assert actual is expected


def test_fused_adam_needs_cuda(tmp_path):
    assert not HistoryPPOConfig.from_payload({}).fused_adam
    with pytest.raises(ValueError, match="fused_adam requires a CUDA"):
        HistoryTrainer(HistoryPPOConfig(fused_adam=True, width=16, layers=1, heads=2),
                       tmp_path, device="cpu")


def test_restore_adam_does_not_inherit_fusion_or_edit_checkpoint():
    p = torch.nn.Parameter(torch.ones(5))
    src = torch.optim.Adam([p], lr=0.003)
    p.grad = torch.arange(5, dtype=torch.float32)
    src.step()
    saved = src.state_dict()
    saved["param_groups"][0]["fused"] = True
    dst = torch.optim.Adam([p])
    _restore_adam(dst, saved)
    assert saved["param_groups"][0]["fused"] is True
    assert dst.param_groups[0]["fused"] is None
    assert dst.param_groups[0]["lr"] == 0.003
    for k, v in src.state[p].items():
        assert torch.equal(dst.state[p][k], v) and v.data_ptr() != dst.state[p][k].data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Adam")
def test_resume_and_switch_fused_adam(tmp_path):
    cfg = HistoryPPOConfig(width=16, layers=1, heads=2, num_envs=4, steps_per_update=120,
                           epochs=1, minibatch_matches=1, snapshot_updates=1, seed=7, updates=2)
    source = HistoryTrainer(cfg, tmp_path / "ordinary", device="cuda")
    assert source.update()["minibatches"] > 0

    def resume(previous, name, fused, **changes):
        restored = HistoryTrainer(HistoryPPOConfig(updates=8), tmp_path / name,
                                  device="cuda", resume=previous.save(), resume_overrides=changes)
        assert restored.config.fused_adam is fused
        for field in ("actor_optimizer", "critic_optimizer"):
            a, b = getattr(previous, field), getattr(restored, field)
            assert b.param_groups[0]["fused"] is (True if fused else None)
            old, new = a.state_dict()["state"], b.state_dict()["state"]
            assert old and old.keys() == new.keys()
            for i, state in old.items():
                assert new[i]["step"].is_cuda is fused
                assert all(torch.equal(x.cpu(), new[i][k].cpu()) for k, x in state.items())
        assert restored.update()["minibatches"] > 0
        return restored

    first = resume(source, "on", True, fused_adam=True)
    second = resume(first, "still-on", True)
    resume(second, "off", False, fused_adam=False)
    resume(first, "added-head", False, fused_adam=False, aux_heads="outcome")
