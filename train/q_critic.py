"""Candidate-scoring Q critic warm-started from the trained V critic.

``Q(s, c) = V_critic(s) + <P f(s), g(c)>`` where ``f`` is the V critic's tower
(copied, then fine-tuned), ``V_critic`` its scalar head, ``P`` a linear map and
``g`` a candidate MLP whose last layer starts at zero. At initialisation
``Q(s, c) = V(s)`` for every candidate, so Q-boosting with this critic starts
exactly at GAE with the V critic and departs from it only as the candidate
term is learned. A VRPO checkpoint already has a trained candidate term,
which is copied along with the state tower. Rows are ragged: ``counts[i]`` candidates per decision,
``cand`` their stacked features.

Offline use only (``eval/q_offline.py``). A critic trained with
``critic_seat_identity`` gets all-zero seat features, which is what
``HistoryCritic`` reads when every seat plays the current weights.
"""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from train.history_candidates import SEAT_FEATURES
from train.common.critic import HistoryCritic


class QCritic(nn.Module):
    def __init__(self, critic: HistoryCritic, act_dim: int, width: int | None = None) -> None:
        super().__init__()
        feature_width = critic.feature_width
        width = width or feature_width
        self.seat_identity = bool(critic.config.critic_seat_identity)
        self.is_structured = bool(critic.is_structured)
        self.tower = copy.deepcopy(critic.rank_encoder if self.is_structured else critic.tower)
        self.head = copy.deepcopy(critic.head)
        if critic.config.vrpo:
            self.project = copy.deepcopy(critic.q_project)
            self.candidate = copy.deepcopy(critic.q_candidate)
            self.scale = critic.q_scale
            return
        self.project = nn.Linear(feature_width, width)
        self.candidate = nn.Sequential(nn.Linear(act_dim, width), nn.ReLU(), nn.Linear(width, width))
        nn.init.zeros_(self.candidate[2].weight)
        nn.init.zeros_(self.candidate[2].bias)
        self.scale = width ** -0.5

    def state_features(self, obs: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """``(base value [n], projected feature [n, width])``."""
        if self.is_structured:
            feature = self.tower(obs, hidden)
        else:
            parts = [obs.float(), hidden.float().reshape(len(obs), -1)]
            if self.seat_identity:
                parts.append(obs.new_zeros((len(obs), SEAT_FEATURES), dtype=torch.float32))
            feature = self.tower(torch.cat(parts, dim=-1))
        return self.head(feature).squeeze(-1), self.project(feature)

    def forward_chosen(self, obs: Tensor, hidden: Tensor, chosen_cand: Tensor) -> Tensor:
        """Q of one candidate per decision, ``chosen_cand [n, act_dim]``."""
        base, feature = self.state_features(obs, hidden)
        return base + (feature * self.candidate(chosen_cand.float())).sum(-1) * self.scale

    def forward_all(self, obs: Tensor, hidden: Tensor, cand: Tensor, counts: Tensor) -> Tensor:
        """Q of every candidate, flat in decision order (``counts`` per decision)."""
        base, feature = self.state_features(obs, hidden)
        rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
        return base[rows] + (feature[rows] * self.candidate(cand.float())).sum(-1) * self.scale


def expected_value(q_flat: Tensor, probs_flat: Tensor, counts: Tensor) -> Tensor:
    """``sum_c pi(c) Q(c)`` per decision from flat candidate arrays."""
    rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    return torch.zeros(len(counts), dtype=q_flat.dtype, device=q_flat.device).index_add_(
        0, rows, q_flat * probs_flat)
