"""CPU contracts for the loss components used by both history PPO trainers."""
import pytest
import torch

from train.history_losses import clipped_surrogate, response_loss


def test_clipping_uses_global_moments_and_correct_gradient_sign():
    # After global normalization these four advantages are +1, -1, +1, -1.
    # Local normalization would use a different scale. The first two ratios
    # improve the policy past the clip limit, so only the last two contribute.
    ratios = torch.tensor([1.5, 0.5, 0.5, 1.5])
    old = torch.full_like(ratios, -2.0)
    policy = (old + ratios.log()).requires_grad_()
    advantage = torch.tensor([3.0, -1.0, 3.0, -1.0])
    loss, ratio, log_ratio = clipped_surrogate(policy, old, advantage, 0.2, (1.0, 2.0))
    torch.testing.assert_close(ratio, ratios)
    torch.testing.assert_close(log_ratio, ratios.log())
    assert loss.item() == pytest.approx(-(1.2 - 0.8 + 0.5 - 1.5) / 4)
    loss.backward()
    torch.testing.assert_close(policy.grad, torch.tensor([0.0, 0.0, -0.125, 0.375]))


def test_single_row_advantage_is_not_standardized():
    policy = torch.tensor([-1.0], requires_grad=True)
    loss, _, _ = clipped_surrogate(policy, policy.detach(), torch.tensor([3.0]), 0.2, None)
    loss.backward()
    assert loss.item() == -3.0
    assert policy.grad.item() == -3.0


def test_response_loss_excludes_exchange_rows_and_keeps_empty_graph():
    logits = torch.tensor([[0.0, 1.0], [2.0, -1.0]], requires_grad=True)
    targets = torch.tensor([1, 1])
    result = response_loss(logits, targets, torch.tensor([True, False]))
    assert result["response_accuracy"].item() == 1.0
    result["response_loss"].backward()
    assert logits.grad[0].abs().sum() > 0
    assert not logits.grad[1].any()

    logits.grad = None
    empty = response_loss(logits, targets, torch.zeros(2, dtype=torch.bool))
    assert all(value.item() == 0.0 for value in empty.values())
    empty["response_loss"].backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
