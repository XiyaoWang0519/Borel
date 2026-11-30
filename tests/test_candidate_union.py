"""C1 candidate-support contracts, including one real short PPO update."""

import gd
import numpy as np
import pytest
import torch

from train.model import GuandanModel, ModelConfig
from train.policy import PolicyConfig, StageBPolicy, prune_candidates


SMALL = ModelConfig(obs_dim=gd.OBS_DIM, act_dim=gd.ACT_DIM, state_width=16,
                    state_layers=1, action_width=16, action_layers=1,
                    fusion_width=16, fusion_layers=1)


def test_uniform_union_support_and_default_rng_identity():
    scores = torch.arange(10, dtype=torch.float32)
    offsets = torch.tensor([0, 10])
    passed = torch.zeros(10, dtype=torch.bool)
    passed[0] = True
    g = torch.Generator().manual_seed(31)
    before = g.get_state().clone()
    default, _ = prune_candidates(scores, offsets, 2, passed, generator=g)
    assert default.tolist() == [0, 8, 9]
    assert torch.equal(before, g.get_state())
    draws = np.zeros(7, np.int64)
    for seed in range(1400):
        keep, off = prune_candidates(scores, offsets, 2, passed, extra=2,
                                     generator=torch.Generator().manual_seed(seed))
        chosen = keep.tolist()
        assert chosen == sorted(set(chosen)) and off.tolist() == [0, 5]
        assert {0, 8, 9}.issubset(chosen)
        for index in set(chosen) - {0, 8, 9}:
            draws[index - 1] += 1
    # Every remaining legal move has comparable inclusion probability.
    assert draws.min() > 320 and draws.max() < 480
    with pytest.raises(ValueError, match="seeded generator"):
        prune_candidates(scores, offsets, 2, passed, extra=2)
    with pytest.raises(ValueError, match="nonnegative integer"):
        PolicyConfig(candidate_mode="union", candidate_extra=1.5)


def test_zero_extra_preserves_default_sampling_trajectory():
    torch.manual_seed(19)
    model = GuandanModel(SMALL)
    base = StageBPolicy.from_model(model, PolicyConfig(top_k=3))
    zero = StageBPolicy.from_model(model, PolicyConfig(top_k=3, candidate_mode="union",
                                                     candidate_extra=0))
    obs = torch.rand(3, gd.OBS_DIM)
    cand = torch.rand(25, gd.ACT_DIM)
    offsets = torch.tensor([0, 9, 17, 25])
    phase = torch.full((3,), int(gd.Phase.Play))
    first, second = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a = base.act(obs, cand, offsets, phase, generator=first)
    b = zero.act(obs, cand, offsets, phase, generator=second)
    assert torch.equal(a.keep_index, b.keep_index)
    assert torch.equal(a.choice, b.choice)
    assert torch.equal(a.log_prob, b.log_prob)
    assert torch.equal(first.get_state(), second.get_state())


