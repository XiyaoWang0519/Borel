"""Training-only value model shared by the history and Borel 3 learners."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from train.history_activation import activation_module
from train.history_candidates import AFTERSTATE_DIM, SEAT_FEATURES, afterstate_features
from train.history_policy_config import HistoryPolicyConfig
from train.model import mlp


class HistoryCritic(nn.Module):
    """Separate value network over the privileged training state.

    Input is the acting seat's observation and the three hidden hands' per-card
    counts (training-time information the actor never sees). Uses the flat MLP
    tower by default, or ``RankFieldCriticEncoder`` when ``critic_rank_layers > 0``.
    With ``vrpo=True``, adds a zero-initialised candidate Q-head so ``Q(s, c) == V(s)``
    at initialisation. Randomly initialised; shares nothing with the actor or any
    old critic.
    """

    def __init__(self, config: HistoryPolicyConfig = HistoryPolicyConfig()) -> None:
        super().__init__()
        self.config = config
        if config.critic_rank_layers > 0:
            from train.history_critic import RankFieldCriticEncoder
            self.rank_encoder = RankFieldCriticEncoder(
                width=config.critic_rank_width, layers=config.critic_rank_layers,
                heads=config.critic_rank_heads, negative_slope=config.negative_slope,
                seat_identity=config.critic_seat_identity)
            feature_width = config.critic_rank_width
        else:
            self.tower = mlp(config.critic_inputs, config.critic_width, config.critic_layers,
                             config.negative_slope, norm=config.hidden_norm)
            feature_width = config.critic_width
        self.head = nn.Linear(feature_width, 1)
        if config.q_cv:
            with torch.random.fork_rng(devices=[]):
                self.cv_head = nn.Sequential(
                    nn.Linear(feature_width + config.act_dim + AFTERSTATE_DIM, feature_width),
                    nn.SiLU(), nn.Linear(feature_width, 1))
                nn.init.zeros_(self.cv_head[-1].weight)
                nn.init.zeros_(self.cv_head[-1].bias)
        if config.vrpo:
            q_width = config.vrpo_q_width
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x5652504F)
                self.q_project = nn.Linear(feature_width, q_width)
                self.q_candidate = nn.Sequential(
                    nn.Linear(config.act_dim, q_width),
                    activation_module(config.negative_slope, inplace=True),
                    nn.Linear(q_width, q_width))
                nn.init.zeros_(self.q_candidate[2].weight)
                nn.init.zeros_(self.q_candidate[2].bias)
            self.q_scale = q_width ** -0.5

    @property
    def is_structured(self) -> bool:
        return self.config.critic_rank_layers > 0

    @property
    def feature_width(self) -> int:
        return self.config.critic_rank_width if self.is_structured else self.config.critic_width

    def features(self, obs: Tensor, hidden: Tensor, seats: Tensor | None = None, *,
                 precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``[n, feature_width]`` privileged state representation."""
        if self.is_structured:
            return self.rank_encoder(obs, hidden, seats, precomputed=precomputed_rank_features)
        parts = [obs.float(), hidden.float().reshape(len(obs), -1)]
        if self.config.critic_seat_identity:
            parts.append(obs.new_zeros((len(obs), SEAT_FEATURES), dtype=torch.float32)
                         if seats is None else seats.float().reshape(len(obs), SEAT_FEATURES))
        return self.tower(torch.cat(parts, dim=-1))

    def forward(self, obs: Tensor, hidden: Tensor, seats: Tensor | None = None,
                *, targets: list | None = None,
                precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``seats`` (``train.history_candidates.seat_features``) is read only with
        ``critic_seat_identity``; omitted, every other seat counts as the current
        weights, which is what evaluation of one model in all seats means."""
        if targets is not None:
            return self.head(self.rank_encoder(obs, hidden, seats, targets=targets,
                                               precomputed=precomputed_rank_features)).squeeze(-1)
        return self.head(self.features(obs, hidden, seats,
                                       precomputed_rank_features=precomputed_rank_features)).squeeze(-1)

    def cv_delta(self, feature: Tensor, obs: Tensor, cand: Tensor, rows: Tensor) -> Tensor:
        """Training-only residual. Both V and its encoder have independent gradients."""
        after = afterstate_features(obs, cand, rows, include_action=True)
        return self.cv_head(torch.cat((feature.detach()[rows], after), -1)).squeeze(-1)

    def forward_chosen(self, obs: Tensor, hidden: Tensor, chosen_cand: Tensor,
                       seats: Tensor | None = None, *,
                       precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``[n]`` Q(s, a_chosen) for one candidate per decision."""
        if not (self.config.vrpo or self.config.q_cv):
            raise ValueError("forward_chosen requires a Q head (vrpo=True or q_cv=True)")
        feature = self.features(obs, hidden, seats, precomputed_rank_features=precomputed_rank_features)
        base = self.head(feature).squeeze(-1)
        if self.config.q_cv:
            rows = torch.arange(len(obs), device=obs.device)
            return base.detach() + self.cv_delta(feature, obs, chosen_cand, rows)
        return base + (self.q_project(feature) * self.q_candidate(chosen_cand.float())).sum(-1) * self.q_scale

    def forward_all(self, obs: Tensor, hidden: Tensor, cand: Tensor, counts: Tensor,
                    seats: Tensor | None = None) -> Tensor:
        """``[sum_k]`` Q(s, c) for every legal candidate in decision order."""
        if not (self.config.vrpo or self.config.q_cv):
            raise ValueError("forward_all requires a Q head (vrpo=True or q_cv=True)")
        feature = self.features(obs, hidden, seats)
        base = self.head(feature).squeeze(-1)
        rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
        if self.config.q_cv:
            return base.detach()[rows] + self.cv_delta(feature, obs, cand, rows)
        projected = self.q_project(feature)
        return base[rows] + (projected[rows] * self.q_candidate(cand.float())).sum(-1) * self.q_scale
