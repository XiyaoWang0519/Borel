"""16-slot four-hand rank-field critic (Borel 2 component 6a, opt-in).

``--critic-rank-layers L`` (> 0) replaces the flat MLP ``HistoryCritic.tower``
with ``RankFieldCriticEncoder``: the acting seat's observation and the three
hidden hands are organized losslessly into 15 rank drawers (2..A, small joker,
big joker) plus one global drawer (16 tokens in all), then processed by ``L``
pre-LN QK-normalized 16 x 16 Transformer layers with sequence-order and
power-order relative biases (reusing ``train.history_rank_encoder``).

Training-only: the critic never enters actor inference, caches, merged
snapshots or the Botzone export. ``critic_seat_identity`` appends the six
relative-seat identity features to the global drawer.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from train.history_activation import activate, check_slope
from train.history_candidates import SEAT_FEATURES
from train.history_rank_encoder import (
    CARD_IDS, CARD_INDEX, GLOBAL_FEATURES, GLOBAL_INDEX, JOKER_FEATURES, NAT_FEATURES,
    POWER_REL_BUCKET, POWER_TABLE, RANK_SLOTS, RANKS, TOKENS, RankFieldLayer, rank_features,
)
from train.rollout_targets import HIDDEN_SEATS

HIDDEN_PLANES = 2 * HIDDEN_SEATS          # per hidden seat: >= 1 copy, == 2 copies (lossless in {0,1,2})
CRITIC_NAT_FEATURES = NAT_FEATURES + HIDDEN_PLANES * 4 + HIDDEN_PLANES   # 138 + 24 + 6 = 168
CRITIC_JOKER_FEATURES = JOKER_FEATURES + HIDDEN_PLANES                   # 27 + 6 = 33

# Recommended ~4.5M-parameter configuration (4,389,313 params with seat identity,
# 4,387,777 without, including the scalar value head).
RECOMMENDED_RANK_CRITIC = {
    "critic_rank_layers": 4,
    "critic_rank_width": 256,
    "critic_rank_heads": 8,
}


def hidden_card_planes(hidden: Tensor) -> Tensor:
    """``[n, 6, 54]`` binary card planes of the three hidden hands (``>= 1`` and ``== 2``).

    Matches ``kObsOwnHand``'s binary encoding so every card plane lives in ``{0, 1}``
    and represents card counts in ``{0, 1, 2}`` losslessly.
    """
    counts = hidden.float().reshape(len(hidden), HIDDEN_SEATS, CARD_IDS)
    has1 = (counts >= 0.5).to(counts.dtype)
    has2 = (counts >= 1.5).to(counts.dtype)
    return torch.cat((has1, has2), dim=1)


def critic_rank_features(
    obs: Tensor,
    hidden: Tensor,
    seats: Tensor | None = None,
    *,
    seat_identity: bool = False,
    card_index: Tensor | None = None,
    global_index: Tensor | None = None,
    precomputed: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(nat [n, 13, 168], bj [n, 33], rj [n, 33], glob [n, 391 (+6)], level [n])``.

    ``precomputed``, if supplied, is ``rank_features(obs.float())`` for this observation.
    """
    n = len(obs)
    if precomputed is None:
        precomputed = rank_features(obs, card_index, global_index)
    nat, bj, rj, glob, level = precomputed
    h_planes = hidden_card_planes(hidden)                                    # [n, 6, 54]
    h_suits = h_planes[:, :, :RANKS * 4].reshape(n, HIDDEN_PLANES, RANKS, 4).permute(0, 2, 1, 3)
    # Round-level flag of each natural rank (already extracted as nat[..., -3:-2]).
    is_level = nat[..., -3:-2]                                               # [n, 13, 1]
    h_wild = h_suits[..., 1] * is_level                                      # [n, 13, 6]
    nat_full = torch.cat((nat, h_suits.reshape(n, RANKS, HIDDEN_PLANES * 4), h_wild), dim=-1)
    bj_full = torch.cat((bj, h_planes[:, :, 52]), dim=-1)
    rj_full = torch.cat((rj, h_planes[:, :, 53]), dim=-1)
    if seat_identity:
        seat_vec = (obs.new_zeros((n, SEAT_FEATURES), dtype=torch.float32)
                    if seats is None else seats.float().reshape(n, SEAT_FEATURES))
        glob = torch.cat((glob, seat_vec), dim=-1)
    return nat_full, bj_full, rj_full, glob, level


class RankFieldCriticEncoder(nn.Module):
    """``(obs, hidden, seats?) -> feature [n, width]`` over 15 rank drawers + 1 global drawer."""

    def __init__(
        self,
        width: int = 256,
        layers: int = 4,
        heads: int = 8,
        negative_slope: float = 0.0,
        seat_identity: bool = False,
    ) -> None:
        super().__init__()
        if min(width, layers, heads) <= 0 or width % heads:
            raise ValueError("critic rank field sizes must be positive and width divisible by heads")
        self.width, self.num_layers, self.heads = int(width), int(layers), int(heads)
        self.negative_slope = check_slope(negative_slope)
        self.seat_identity = bool(seat_identity)
        global_dim = GLOBAL_FEATURES + (SEAT_FEATURES if self.seat_identity else 0)
        self.nat_in_proj = nn.Linear(CRITIC_NAT_FEATURES, width)
        self.bj_in_proj = nn.Linear(CRITIC_JOKER_FEATURES, width)
        self.rj_in_proj = nn.Linear(CRITIC_JOKER_FEATURES, width)
        self.global_in_proj = nn.Linear(global_dim, width)
        self.seq_emb = nn.Parameter(torch.randn(RANK_SLOTS, width) * 0.02)
        self.power_emb = nn.Embedding(RANK_SLOTS, width)
        nn.init.normal_(self.power_emb.weight, std=0.02)
        self.global_emb = nn.Parameter(torch.randn(width) * 0.02)
        self.layers = nn.ModuleList([RankFieldLayer(width, heads, negative_slope)
                                     for _ in range(layers)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(TOKENS * width, width)
        self.out_ln = nn.LayerNorm(width)
        card_index, global_index, power_table, rel_bucket = (
            torch.as_tensor(t) for t in (CARD_INDEX, GLOBAL_INDEX, POWER_TABLE, POWER_REL_BUCKET))
        # Constant index tables: never saved in checkpoints.
        self.register_buffer("card_index", card_index, persistent=False)
        self.register_buffer("global_index", global_index, persistent=False)
        self.register_buffer("power_table", power_table, persistent=False)
        self.register_buffer("power_rel_bucket", rel_bucket, persistent=False)

    def forward(self, obs: Tensor, hidden: Tensor, seats: Tensor | None = None,
                *, targets: list | None = None,
                precomputed: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None) -> Tensor:
        nat, bj, rj, glob, level = critic_rank_features(
            obs.float() if precomputed is None else obs, hidden, seats,
            seat_identity=self.seat_identity, card_index=self.card_index,
            global_index=self.global_index, precomputed=precomputed)
        x = torch.cat((self.nat_in_proj(nat), self.bj_in_proj(bj)[:, None],
                       self.rj_in_proj(rj)[:, None], self.global_in_proj(glob)[:, None]), dim=1)
        ranks = self.seq_emb[None] + self.power_emb(self.power_table[level])
        position = torch.cat((ranks, self.global_emb.expand(len(obs), 1, -1)), dim=1)
        x = x + position
        for layer in self.layers:
            x = layer(x, self.power_rel_bucket, level=level)
        tokens = self.out_norm(x)
        if targets is not None:
            targets.append(tokens.detach())
        return activate(self.out_ln(self.out_proj(tokens.reshape(len(obs), -1))),
                        self.negative_slope)
