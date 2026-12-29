"""Training-only targets. None of these heads is part of the deployed policy."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.borel3.model import Borel3Config

# Numbers of copies in the next, partner and previous hands respectively.
ALLOCATIONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1),
               (2, 0, 0), (0, 2, 0), (0, 0, 2),
               (1, 1, 0), (1, 0, 1), (0, 1, 1))
ENDED = 4
HORIZON = 3
RETURN_SPAN = 6  # house single-round returns range from -3 to +3


def _rank_totals(faces: Tensor) -> Tensor:
    """Physical ranks 2..A and two jokers. A wild heart counts once at its rank."""
    natural = faces[..., :52].unflatten(-1, (13, 4)).sum(-1)
    return torch.cat((natural, faces[..., 52:54]), dim=-1)


def rank_count_targets(obs: Tensor, hidden: Tensor) -> Tensor:
    """Pre-play labels [batch, self/next/partner/previous, 15] for the loss only."""
    own = obs[:, :108].reshape(-1, 2, 54).sum(1, keepdim=True)
    others = hidden.reshape(-1, 3, 54).long()
    return _rank_totals(torch.cat((own.long(), others), dim=1))


class RankCountHead(nn.Module):
    """One count distribution per relative seat and rank, including the mover."""

    def __init__(self, config: Borel3Config) -> None:
        super().__init__()
        self.slots = config.slots
        self.out = nn.Linear(config.width, 9 if self.slots == 64 else 4 * 9)
        self.register_buffer("classes", torch.arange(9), persistent=False)
        self.register_buffer("limits", torch.tensor([8] * 13 + [2, 2]), persistent=False)

    def forward(self, board: Tensor, obs: Tensor) -> Tensor:
        """Return [batch, 4, 15, 9] logits. Only visible cards constrain the support."""
        if self.slots == 64:
            scores = self.out(board[:, :60]).unflatten(1, (4, 15))
        else:
            # Each face already contains all seats. Pool the four suits per rank.
            natural = board[:, :52].unflatten(1, (13, 4)).mean(2)
            ranks = torch.cat((natural, board[:, 52:54]), dim=1)
            scores = self.out(ranks).unflatten(-1, (4, 9)).transpose(1, 2)

        # Reserve publicly known copies before distributing the unseen remainder.
        # Another hand must hold any surplus that cannot fit in the other two.
        unseen = _rank_totals(obs[:, 108:216].reshape(-1, 2, 54).sum(1, keepdim=True))
        known = _rank_totals(obs[:, 1687:].reshape(-1, 3, 54).long())
        sizes = obs[:, 648:732].reshape(-1, 3, 28).argmax(-1, keepdim=True)
        free = sizes - known.sum(-1, keepdim=True)
        remaining = unseen - known.sum(1, keepdim=True)
        low = known + (remaining - (free.sum(1, keepdim=True) - free)).clamp_min(0)
        high = known + torch.minimum(remaining, free)
        # Do not give the mover's label away through an exact mask.
        low = torch.cat((torch.zeros_like(unseen), low), dim=1)
        high = torch.cat((self.limits.expand(len(obs), 1, -1), high), dim=1)
        allowed = (self.classes >= low[..., None]) & (self.classes <= high[..., None])
        return scores.masked_fill(~allowed, -torch.inf)

    def loss(self, board: Tensor, obs: Tensor, hidden: Tensor) -> Tensor:
        logits = self(board, obs)
        labels = rank_count_targets(obs, hidden)
        ce = F.cross_entropy(logits.movedim(-1, 1), labels, reduction="none")
        return ce.mean((1, 2))


class AllocationHead(nn.Module):
    def __init__(self, config: Borel3Config) -> None:
        super().__init__()
        self.slots = config.slots
        d = config.width
        if self.slots == 64:
            self.rank = nn.Sequential(nn.Linear(4 * d + 5, d), nn.GELU())
            self.register_buffer("ranks", torch.tensor([i // 4 for i in range(52)] + [13, 14]),
                                 persistent=False)
            self.register_buffer("suits", F.one_hot(torch.tensor(list(range(4)) * 13 + [4, 4]),
                                                     5).float(), persistent=False)
        self.out = nn.Linear(d, len(ALLOCATIONS))
        self.register_buffer("classes", torch.tensor(ALLOCATIONS), persistent=False)

    def forward(self, board: Tensor, obs: Tensor, *, split_rank: bool = False
                ) -> tuple[Tensor, Tensor]:
        """Masked logits and active faces. Only public bounds and the mover's hand."""
        n = len(board)
        if self.slots == 59:
            features = board[:, :54]
        else:
            rank = board[:, :60].unflatten(1, (4, 15)).transpose(1, 2).flatten(2)
            if split_rank:
                # The four suits of a rank share the large linear projection.
                # Only add the suit term and apply GELU after expanding to faces.
                linear, activation = self.rank
                base = F.linear(rank, linear.weight[:, :-5], linear.bias)
                suits = F.linear(self.suits, linear.weight[:, -5:])
                features = activation(base[:, self.ranks] + suits)
            else:
                features = self.rank(torch.cat((rank[:, self.ranks], self.suits.expand(n, -1, -1)), 2))
        unseen = obs[:, 108:216].reshape(n, 2, 54).sum(1)
        lower = obs[:, 1687:].reshape(n, 3, 54).transpose(1, 2).long()
        sizes = obs[:, 648:732].reshape(n, 3, 28).argmax(-1)
        capacity = sizes[:, None] - lower.sum(1, keepdim=True) + lower
        valid = ((self.classes.sum(1) == unseen[..., None])
                 & (self.classes >= lower[:, :, None]).all(-1)
                 & (self.classes <= capacity[:, :, None]).all(-1))
        active = unseen > 0
        if (active & ~valid.any(-1)).any():
            raise ValueError("inconsistent visible hand counts")
        # Skipped faces receive no loss and must never softmax an all -inf row.
        return self.out(features).masked_fill(active[..., None] & ~valid, -torch.inf), active

    def loss(self, board: Tensor, obs: Tensor, hidden: Tensor, *, split_rank: bool = False) -> Tensor:
        """Per-decision cross entropy. True holdings enter only here."""
        logits, active = self(board, obs, split_rank=split_rank)
        counts = hidden.reshape(len(obs), 3, 54).transpose(1, 2)
        match = (self.classes == counts[:, :, None]).all(-1)
        if (active & ~(match & torch.isfinite(logits)).any(-1)).any():
            raise ValueError("hidden labels disagree with visible cards")
        labels = match.long().argmax(-1).masked_fill(~active, -100)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return ce.sum(1) / active.sum(1).clamp_min(1)


@dataclass(frozen=True)
class Future:
    """An absent suffix is unknown. ENDED denotes observed settlement."""
    leaders: tuple[int, ...]               # relative to original mover
    counts: tuple[tuple[int, ...], ...]    # at real leads only, in relative order
    gain: float | None                     # absent when cut before settlement
    first: int | None = None               # first finisher relative to the original mover


@dataclass(frozen=True)
class Pair:
    actions: tuple[int, int]               # local candidate indices
    probability: float | None              # conditional draw, None for fixed 1 vs 4
    futures: tuple[Future, Future]
    to_end: bool


def _classification(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """Average over valid entries within an action, then over valid actions."""
    ce = F.cross_entropy(logits.flatten(0, -2), targets.flatten(), reduction="none",
                         ignore_index=-1).reshape(*targets.shape[:2], -1)
    counts = (targets >= 0).reshape_as(ce).sum(-1)
    active = (counts > 0).sum(1)
    return (ce.sum(-1) / counts.clamp_min(1)).sum(1) / active.clamp_min(1), active > 0


class FutureHead(nn.Module):
    def __init__(self, config: Borel3Config, *, plan_branches: bool = False) -> None:
        super().__init__()
        self.lead = nn.Linear(config.move_width, HORIZON * 5)
        self.count = nn.Linear(config.move_width, HORIZON * 4 * 28)
        self.value = nn.Linear(config.move_width, 1, bias=False)
        self.first = None
        if plan_branches:
            # Keep the following rank-count head identical in paired runs.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x42334649)
                self.first = nn.Linear(config.move_width, 4)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return (self.lead(z).unflatten(-1, (HORIZON, 5)),
                self.count(z).unflatten(-1, (HORIZON, 4, 28)),
                self.value(z).squeeze(-1))

    def loss(self, z: Tensor, pairs: list[Pair]) -> Tensor:
        """One loss per sampled root. z is [roots, two actions, move_width]."""
        lead, count, value = self(z)
        target = torch.full((len(pairs), 2, HORIZON, 5), -1, dtype=torch.long)
        first = torch.full((len(pairs), 2), -1, dtype=torch.long)
        gain = torch.zeros(len(pairs))
        both = torch.zeros(len(pairs), dtype=torch.bool)
        for i, pair in enumerate(pairs):
            for j, future in enumerate(pair.futures):
                target[i, j, :len(future.leaders), 0] = torch.tensor(future.leaders)
                if future.counts:
                    target[i, j, :len(future.counts), 1:] = torch.tensor(future.counts)
                if future.first is not None:
                    first[i, j] = future.first
            a, b = pair.futures
            # In planning runs only preselected full pairs teach the margin.
            # Otherwise short routes would be overrepresented.
            if (self.first is None or pair.to_end) and a.gain is not None and b.gain is not None:
                gain[i], both[i] = a.gain - b.gain, True
        target = target.to(z.device)
        lead_ce, has_lead = _classification(lead, target[..., 0])
        count_ce, has_count = _classification(count, target[..., 1:])
        both = both.to(z.device)
        error = ((value[:, 0] - value[:, 1] - gain.to(z.device)) / RETURN_SPAN).square()
        terms = has_lead.long() + has_count.long() + both.long()
        loss = lead_ce + count_ce + error * both
        if self.first is not None:
            first_ce, has_first = _classification(self.first(z), first.to(z.device))
            loss = loss + first_ce
            terms += has_first
        return loss / terms.clamp_min(1)
