"""Score identity with stochastic continuation rewards and real self-play roots."""
import itertools

import pytest
import torch

from tests.helpers import small_trainer
from train.borel3.ppo import Trainer, TrainConfig, Borel3Config
from train.history_ppo import HistoryTrainer
from train.paired_branch import pair_loss

pytestmark = pytest.mark.usefixtures("single_thread")


def test_exact_and_monte_carlo_gradient():
    logits = torch.tensor([-0.7, 0.2, 1.1], dtype=torch.double, requires_grad=True)
    logp = logits.log_softmax(0)
    # Two possible outcomes conditional on each action.
    rewards = logits.new_tensor([[-1., 3.], [-2., 0.], [2., -1.]])
    chance = logits.new_tensor([[0.4, 0.6], [0.3, 0.7], [0.9, 0.1]])
    probability = (logp.exp()[:, None] * chance).flatten()
    truth, = torch.autograd.grad(probability @ rewards.flatten(), logits, retain_graph=True)
    a, b = torch.tensor(list(itertools.product(range(6), repeat=2))).T
    def estimate(a, b, weights):
        losses = pair_loss(logp[a // 2], logp[b // 2], rewards.flatten()[a], rewards.flatten()[b])
        return torch.autograd.grad(-(weights * losses).sum(), logits, retain_graph=True)[0]
    p = probability.detach()
    torch.testing.assert_close(estimate(a, b, p[a] * p[b]), truth, atol=1e-14, rtol=0)
    a, b = torch.multinomial(p, 400000, replacement=True,
                             generator=torch.Generator().manual_seed(12)).view(2, -1)
    torch.testing.assert_close(estimate(a, b, 1 / len(a)), truth, atol=0.01, rtol=0)


@pytest.mark.parametrize("gen", [2, 3])
def test_real_endgame_pairs(tmp_path, gen):
    if gen == 2:
        trainer = HistoryTrainer(small_trainer(paired_branch_points=3), tmp_path)
    else:
        trainer = Trainer(Borel3Config(width=32, head_dim=16, move_width=16),
                          TrainConfig(epochs=1, depth=0, branch_points=0, paired_branch_points=3))
    line = trainer.update()
    assert line["paired_branch_points"] == 3
    assert line["paired_branch_seconds"] > 0
    assert "paired_branch_var_ratio" in line
    assert torch.isfinite(torch.tensor(line["paired_branch_loss"]))


def test_selected_round_settles_before_learning(tmp_path):
    trainer = HistoryTrainer(small_trainer(paired_branch_points=2, steps_per_update=55), tmp_path)
    stats = trainer.collect()
    assert stats.steps >= 55 and trainer.paired.roots
    data = trainer.buffer.compact()
    for row, branch in trainer.paired.roots.items():
        assert trainer.buffer.trajectories[data["traj"][row]].complete
        assert branch.stream.prefix == data["prefix"][row]
        assert int(branch.state.to_move) == data["seat"][row]
        assert sum(len(branch.state.hand(i)) for i in range(4)) <= 40
        assert data["cand_count"][row] >= 2 and not branch.choices
