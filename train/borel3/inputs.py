"""Lossless views of the existing engine observation. No privileged arguments."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_rank_encoder import OBS_DIM, POWER_TABLE

# See gd/encoder.h. Last actions and the trick top stay intact.
FACES = 54
RANKS = 15
# level / wild / trick, then phase / roles / public exchanges
TABLE = (968 - 748) + (1687 - 1430)
SEAT = 28 + 4 + 154 + 1 + 8  # count, finish, last play, holder, paid/received


@dataclass(frozen=True)
class Board:
    cards: Tensor   # [B,54,15] or [B,4,15,4,7] (seat, rank, suit, fields)
    seats: Tensor   # [B,4,SEAT], always self, next, partner, previous
    table: Tensor   # [B,TABLE]

    def observation(self) -> Tensor:
        """Invert either layout before any learned projections."""
        n = len(self.table)
        if self.cards.ndim == 3:
            x = self.cards.transpose(1, 2)
            own, unseen, played, known = x.split((2, 2, 8, 3), dim=1)
        else:
            natural = self.cards[:, :, :13].flatten(2, 3)
            x = torch.cat((natural, self.cards[:, :, 13:, 0]), dim=2).transpose(2, 3)
            own, unseen = x[:, 0, :2], x[:, 0, 2:4]
            played, known = x[:, :, 4:6].flatten(1, 2), x[:, 1:, 6]
        played = played.reshape(n, 4, 2, FACES).roll(-1, 1)
        return torch.cat((own.flatten(1), unseen.flatten(1), played.flatten(1),
                          self.seats[:, 1:, :28].flatten(1), self.seats[:, :, 28:32].flatten(1),
                          self.table[:, :220], self.seats[:, 1:, 32:186].flatten(1),
                          self.table[:, 220:], known.flatten(1)), dim=1)


def pack_observation(obs: Tensor, slots: int) -> Board:
    if obs.ndim != 2 or obs.shape[1] != OBS_DIM or slots not in (59, 64):
        raise ValueError("expected engine observations [batch,1849] and 59 or 64 slots")
    n = len(obs)
    x = obs.float()
    own, unseen = x[:, :216].view(n, 2, 2, FACES).unbind(1)
    played = x[:, 216:648].reshape(n, 4, 2, FACES).roll(1, 1)
    known = x[:, 1687:].reshape(n, 3, FACES)
    if slots == 59:
        cards = torch.cat((own, unseen, played.flatten(1, 2), known), 1).transpose(1, 2)
    else:
        # A joker occupies the first suit of its own rank. No guessed hands.
        by_seat = torch.cat((F.pad(own[:, None], (0, 0, 0, 0, 0, 3)),
                             unseen[:, None].expand(-1, 4, -1, -1), played,
                             F.pad(known, (0, 0, 1, 0))[:, :, None]), dim=2).transpose(2, 3)
        cards = torch.cat((by_seat[:, :, :52].reshape(n, 4, 13, 4, 7),
                           F.pad(by_seat[:, :, 52:, None], (0, 0, 0, 3))), dim=2)

    own_size = x.new_zeros(n, 1, 28)
    own_size.scatter_(2, own.sum((1, 2)).long().reshape(n, 1, 1), 1)
    sizes = torch.cat((own_size, x[:, 648:732].reshape(n, 3, 28)), 1)
    last = F.pad(x[:, 968:1430].reshape(n, 3, 154), (0, 0, 1, 0))
    exchange = x[:, 1439:1687].reshape(n, 4, 62)[:, :, 54:].reshape(n, 8, 4)
    seats = torch.cat((sizes, x[:, 732:748].reshape(n, 4, 4), last,
                       x[:, 959:963, None], exchange.transpose(1, 2)), dim=-1)
    return Board(cards, seats, torch.cat((x[:, 748:968], x[:, 1430:1687]), dim=1))


def sequence_windows() -> Tensor:
    """Membership in each legal straight, tube and plate window, in engine order."""
    order = [12, *range(13)]  # A, 2, ..., K, A
    windows = [order[i:i + size] for size in (5, 3, 2) for i in range(15 - size)]
    return torch.tensor([[r in window for window in windows] for r in range(RANKS)],
                        dtype=torch.float32)


class BoardEmbedding(nn.Module):
    def __init__(self, slots: int, width: int) -> None:
        super().__init__()
        self.slots = slots
        self.seat_id = nn.Embedding(4, width)
        self.seat = nn.Linear(SEAT, width)
        self.table = nn.Linear(TABLE, width)
        self.register_buffer("power", torch.as_tensor(POWER_TABLE), persistent=False)
        self.register_buffer("rank", torch.tensor([i // 4 for i in range(52)] + [13, 14]),
                             persistent=False)
        self.register_buffer("suit", torch.tensor(list(range(4)) * 13 + [4, 4]), persistent=False)
        static = torch.cat((torch.eye(RANKS), sequence_windows()), dim=1)
        self.register_buffer("static", static, persistent=False)
        if slots == 59:
            self.card = nn.Linear(15 + 5 + 1, width)
        else:
            self.card = nn.Linear(4 * 7 + 1, width)
        self.rank_features = nn.Linear(static.size(1) + RANKS, width, bias=False)

    def forward(self, obs: Tensor) -> Tensor:
        board = pack_observation(obs, self.slots)
        level = board.table[:, :13].argmax(1)
        n = len(obs)
        rank = self.rank_features(torch.cat((self.static.expand(n, -1, -1),
                                             F.one_hot(self.power[level], RANKS).float()), -1))
        seat = self.seat(board.seats) + self.seat_id.weight
        table = self.table(board.table)[:, None]
        if self.slots == 59:
            suit = F.one_hot(self.suit, 5).expand(n, -1, -1)
            wild = (self.rank == level[:, None]) & (self.suit == 1)
            cards = self.card(torch.cat((board.cards, suit, wild[..., None]), -1))
            return torch.cat((cards + rank[:, self.rank], seat, table), dim=1)
        # The heart of the level rank is wild, suit columns are in S,H,C,D order.
        wild_rank = F.one_hot(level, RANKS)[:, None, :, None].expand(-1, 4, -1, -1)
        cards = self.card(torch.cat((board.cards.flatten(3), wild_rank), -1))
        cards = cards + rank[:, None] + self.seat_id.weight[:, None]
        return torch.cat((cards.flatten(1, 2), seat + table), dim=1)
