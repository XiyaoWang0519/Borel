"""DanLM v1 as a ``gd`` player without DanLM's binaries: torch and numpy only.

DanLM ships its engine, tokenizer, agent and network class as macOS ARM64
extensions; only the weights (``ckpts/DanLM_v1/dansformer_v1_best_eval.pt``)
are an ordinary PyTorch file. This module rebuilds what the compiled
``TransformerAgent`` does, from its documented input format and from probing
it as a black box (``eval/danlm/pure_verify.py`` compares every decision with
the compiled agent on a Mac), so the same opponent can play on Linux. None of
DanLM's code is copied; the weights are read from a DanLM checkout.

What the agent does, reproduced on our engine's state:

* **Network.** ``PureDanLM``: token embedding, three pre-norm blocks (RMSNorm,
  3-head attention with per-head normalised queries/keys and half-split RoPE,
  SwiGLU), final norm read at the last token; a hand MLP over
  ``[hand(54) | play(80)]`` per legal play; a Q head over ``[state | hand]``.
  Seat tokens are absolute in the stream and remapped relative to the seat to
  move (self, right, partner, left) before the embedding.
* **Tokens.** ``<level>``, the tribute record, then every play as
  ``<P> <type> [<rank>] cards...`` (a pass is ``<P> <Pass>``), ``<P>
  <Finished>`` after a seat's last card, ``<sub>`` when a trick ends and its
  winner leads again, ``<wind>`` when the winner has finished and the lead
  passes on; the sequence ends with the seat to move.
* **Decisions.** One Q value per legal play, first maximum wins. The legal set
  is rebuilt from our full-mode list (``eval.danlm.plays``). Tribute and
  back-tribute are model-driven: one row per legal card, the card as a single.

The player uses the shared public history protocol: ``begin_round(deal,
state)`` once per round, every applied action through ``observe``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import math
import os
from pathlib import Path
from typing import Any, Sequence

import gd
import numpy as np

from eval.danlm import plays as enc
from eval.danlm.bridge import BIG_JOKER, PLAY_TYPES, card_theirs_to_ours, hand_ours_to_theirs
from eval.danlm.player import FullModePlayer, RoundRecord, anti_tribute_holders as anti_tribute_holders
from eval.danlm.plays import action_vector, break_ties, danlm_legal_plays, tribute_plays

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = "ckpts/DanLM_v1/dansformer_v1_best_eval.pt"

# -- vocabulary (91 tokens) ----------------------------------------------------

PLAYER = 1            # <P0>..<P3>
CARD = 5              # 54 cards, DanLM card ints (hearts 0-12, spades, clubs, diamonds, SB, HR)
PLAY_TYPE = 59        # pass, single, double, triple, fullhouse, tube, plate, straight, bombs
FINISHED = 70
RANK = 71             # 2..A, SB, HR
TRI_GIVE, TRI_BACK, TRI_OPPO, SUB, WIND = 86, 87, 88, 89, 90
VOCAB = 91

_RUN_LENGTH = {"tube": (3, 2), "plate": (2, 3), "straight": (5, 1), "flushbomb": (5, 1)}


def _run_ranks(play_type: str, rank: int) -> list[int]:
    """Rank indices of a consecutive play whose top rank is ``rank`` (ace low at the bottom)."""
    length, _ = _RUN_LENGTH[play_type]
    return [(rank - length + 1 + k) % 13 for k in range(length)]


def ordered_cards(cards: Sequence[int], play_type: str, rank: int, level: int) -> list[int]:
    """The order DanLM's tokenizer writes a play's cards in.

    ``cards`` are DanLM card ints with repeats; ``level`` is the level rank index (its
    heart, card ``level``, is the wild card). Same-rank plays are sorted by card
    int. A full house lists the triple, then the pair; a run lists each rank
    position in turn. A wild card standing in for another rank is written where
    it stands in, after the natural cards of that position.

    DanLM groups a full house by ``card % 13``, which files the small joker under
    rank 2 and the big joker under rank 3: a full house of twos or threes with a
    joker pair is written with jokers in the triple's group and whatever exceeds
    three cards there left out. Reproduced, since the network was trained on it.
    """
    cards = sorted(int(c) for c in cards)
    wilds = [c for c in cards if c == level]
    naturals = [c for c in cards if c != level]
    if play_type == "fullhouse":
        triple = [c for c in naturals if c % 13 == rank][:3]
        pair = [c for c in naturals if c % 13 != rank]
        fill = wilds[:3 - len(triple)]
        return triple + fill + pair + wilds[len(fill):]
    if play_type not in _RUN_LENGTH:
        return cards
    size = _RUN_LENGTH[play_type][1]
    out: list[int] = []
    for group_rank in _run_ranks(play_type, rank):
        mine = [c for c in naturals if c < 52 and c % 13 == group_rank][:size]
        for c in mine:
            naturals.remove(c)
        fill = wilds[:size - len(mine)]
        del wilds[:len(fill)]
        out.extend(mine + fill)
    return out + wilds


def play_tokens(vector: np.ndarray, seat: int, level: int) -> list[int]:
    """``<P> <type> [<rank>] cards...`` for one 80-dim DanLM play."""
    type_index = int(vector[enc.DIM_CARDS:enc.RANK_OFFSET].argmax())
    tokens = [PLAYER + seat, PLAY_TYPE + type_index]
    if type_index == 0:
        return tokens
    rank_bits = vector[enc.RANK_OFFSET:]
    rank = int(rank_bits.argmax()) if rank_bits.any() else -1
    if rank >= 0:
        tokens.append(RANK + rank)
    cards = [c for c in range(enc.DIM_CARDS) for _ in range(int(vector[c]))]
    tokens.extend(CARD + c for c in ordered_cards(cards, PLAY_TYPES[type_index], rank, level))
    return tokens


# -- network -------------------------------------------------------------------


def _build_network(config: dict):
    import torch
    from torch import nn

    d, heads = config["state_token_dim"], config["n_query_heads"]
    qk, vd, eps = config["qk_dim"], config["v_dim"], float(config.get("norm_eps", 1e-6))
    if config.get("n_kv_heads", heads) != heads:
        raise ValueError("grouped key/value heads are not supported")

    class RMSNorm(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * self.weight

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, heads * qk, bias=False)
            self.k_proj = nn.Linear(d, heads * qk, bias=False)
            self.v_proj = nn.Linear(d, heads * vd, bias=False)
            self.out_proj = nn.Linear(heads * vd, d, bias=False)
            self.q_norm, self.k_norm = RMSNorm(qk), RMSNorm(qk)

    class FFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = config["ffn_hidden"]
            self.gate_proj = nn.Linear(d, hidden, bias=False)
            self.up_proj = nn.Linear(d, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, d, bias=False)

        def forward(self, x):
            return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn_norm, self.attn = RMSNorm(d), Attention()
            self.ffn_norm, self.ffn = RMSNorm(d), FFN()

    def mlp(inputs: int, hidden: int, count: int, outputs: int):
        layers, width = [], inputs
        for _ in range(count):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        return nn.Sequential(*layers, nn.Linear(width, outputs))

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_emb = nn.Embedding(VOCAB, d, padding_idx=0)
            self.blocks = nn.ModuleList(Block() for _ in range(config["n_attn_blocks"]))
            self.final_norm = RMSNorm(d)
            hand_dim = config["hand_emb_dim"]
            self.hand_mlp = mlp(enc.DIM_CARDS + enc.DIM_PLAY, config["hand_hidden_dim"],
                                config["n_hand_hiddens"], hand_dim)
            self.q_head = mlp(d + hand_dim, config["q_head_hidden_dim"],
                              config["n_q_head_hiddens"], 1)
            half = qk // 2
            self.register_buffer("rope_cos", torch.zeros(config["max_seq_len"], half))
            self.register_buffer("rope_sin", torch.zeros(config["max_seq_len"], half))

        def encode(self, tokens, past=None, save=None):
            """Encode the suffix of a public sequence, keeping the original positions."""
            start = past[0][0].shape[1] if past else 0
            end = tokens.shape[0]
            length = end - start
            cos, sin = self.rope_cos[start:end], self.rope_sin[start:end]
            half = qk // 2
            causal = torch.ones(length, end, dtype=torch.bool, device=tokens.device).tril(start)
            x = self.token_emb(tokens[start:])
            for i, block in enumerate(self.blocks):
                att = block.attn
                xn = block.attn_norm(x)
                q = att.q_norm(att.q_proj(xn).view(length, heads, qk).transpose(0, 1))
                k = att.k_norm(att.k_proj(xn).view(length, heads, qk).transpose(0, 1))
                v = att.v_proj(xn).view(length, heads, vd).transpose(0, 1)
                q = torch.cat((q[..., :half] * cos - q[..., half:] * sin,
                               q[..., half:] * cos + q[..., :half] * sin), -1)
                k = torch.cat((k[..., :half] * cos - k[..., half:] * sin,
                               k[..., half:] * cos + k[..., :half] * sin), -1)
                if past:
                    k = torch.cat((past[i][0], k), dim=1)
                    v = torch.cat((past[i][1], v), dim=1)
                if save is not None:
                    save.append((k, v))
                scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(qk))
                scores = scores.masked_fill(~causal, float("-inf"))
                attended = torch.matmul(scores.softmax(-1), v)
                h = x + att.out_proj(attended.transpose(0, 1).reshape(length, heads * vd))
                x = h + block.ffn(block.ffn_norm(h))
            return self.final_norm(x[-1])

        def forward(self, tokens, hand, legal, *, past=None, save=None):
            state = self.encode(tokens, past, save)
            rows = legal.shape[0]
            hand_emb = self.hand_mlp(torch.cat((hand.expand(rows, -1), legal), -1))
            return self.q_head(torch.cat((state.expand(rows, -1), hand_emb), -1))[:, 0]

    return Network()


def default_weights_path() -> Path:
    """``DANLM_V1_WEIGHTS``, else the file inside the DanLM checkout (``DANLM_ROOT``)."""
    explicit = os.environ.get("DANLM_V1_WEIGHTS")
    if explicit:
        return Path(explicit)
    root = Path(os.environ.get("DANLM_ROOT") or ROOT / ".work/external/DanLM")
    return root / DEFAULT_WEIGHTS


class PureDanLM:
    """DanLM v1's Q network from its weight file.

    A cache is optional and belongs to a single player in one round. Only
    the seat-relative public sequence enters the Transformer. Hand and legal
    rows always go through the current decision's MLPs.
    """

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        import torch

        self.path = Path(path) if path else default_weights_path()
        # An outside file: tensors and plain containers only, no pickled code.
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        config = checkpoint.get("model_config") or checkpoint["config"]
        self.max_seq_len = int(config["max_seq_len"])
        self.network = _build_network(config)
        self.network.load_state_dict(checkpoint.get("model_state_dict") or checkpoint["model"])
        self.network.eval()

    def __call__(self, tokens: Sequence[int], seat: int, hand: np.ndarray,
                 legal: np.ndarray, *, cache: dict | None = None) -> np.ndarray:
        import torch

        seq = np.asarray(tokens, np.int64)
        if len(seq) > self.max_seq_len:
            raise ValueError(f"{len(seq)} tokens exceed DanLM's maximum of {self.max_seq_len}")
        is_seat = (seq >= PLAYER) & (seq < PLAYER + 4)
        seq = np.where(is_seat, (seq - PLAYER - seat) % 4 + PLAYER, seq)   # relative to the mover
        args = (torch.as_tensor(seq),
                torch.as_tensor(np.asarray(hand, np.float32).reshape(1, -1)),
                torch.as_tensor(np.asarray(legal, np.float32)))
        with torch.no_grad():
            if cache is None:
                return self.network(*args).numpy()
            # Seats see different relative player IDs. Reuse a prefix only within
            # the same seat, with the identical public sequence and frozen model.
            if self.network.training or torch.is_autocast_enabled("cpu"):
                raise ValueError("DanLM play cache requires CPU evaluation without autocast")
            params = chain(self.network.parameters(), self.network.buffers())
            version = tuple((id(x), x._version) for x in params)
            past = None
            if seat in cache:
                weights, previous, kv = cache[seat]
                if (weights == version and len(previous) < len(seq)
                        and np.array_equal(previous, seq[:len(previous)])):
                    past = kv
            save = []
            q = self.network(*args, past=past, save=save).numpy()
            # Different GEMM shapes can change a close ordering. Re-run these
            # decisions through the original full sequence, including exact ties.
            if past and len(q) > 1:
                second, best = np.partition(q, -2)[-2:]
                if best - second <= 2e-4 * (1 + abs(float(best))):
                    q = self.network(*args).numpy()
            if not np.isfinite(q).all():
                raise ValueError("nonfinite DanLM scores")
            cache[seat] = version, seq, save
            return q


# -- player --------------------------------------------------------------------


@dataclass
class Decision:
    """One decision: the network's inputs, its Q values, the chosen play and gd action."""
    phase: str                       # "play", "give" or "back"
    tokens: list[int]                # absolute seat tokens, ending with the mover
    hand: np.ndarray                 # (54,)
    legal: np.ndarray                # (N, 80)
    q: np.ndarray                    # (N,)
    choice: int
    vector: np.ndarray               # chosen 80-dim play
    action: Any                      # gd action to apply
    declared: bool = False           # pure wild single/pair declared below level
    legal_cards: list[int] | None = None   # tribute: DanLM card ints, ascending


def _tribute_tokens(kind: int, receiver: int | None, giver: int, card: int | None = None) -> list[int]:
    tokens = [kind, TRI_OPPO if receiver is None else PLAYER + receiver, PLAYER + giver]
    return tokens if card is None else tokens + [CARD + card]


class DanLMPlayer(FullModePlayer):
    """DanLM v1 behind the scalar ``Policy`` and history protocols.

    ``cache_play`` reuses public attention keys and values per seat during
    play only. Both directions of the tribute exchange use a full forward.
    """

    def __init__(self, model: Any = None, name: str = "danlm-v1", *, cache_play: bool = False) -> None:
        super().__init__(name)
        self.model = PureDanLM(model) if model is None or isinstance(model, (str, os.PathLike)) else model
        if cache_play and type(self.model) is not PureDanLM:
            raise ValueError("play caching requires the frozen PureDanLM network")
        self._play_cache: dict | None = {} if cache_play else None
        self.holders: list[int] | None = None
        self.plays: list[int] = []

    def begin_round(self, deal: gd.DealSpec, state: gd.MatchState) -> None:
        super().begin_round(deal, state)
        self.holders = anti_tribute_holders(deal, state)
        self._reset_plays()

    def _reset_plays(self) -> None:
        self.plays = []
        if self._play_cache is not None:
            self._play_cache.clear()

    def start_match(self, match_id: int = -1) -> None:
        super().start_match(match_id)
        self._reset_plays()

    def observe(self, event: Any) -> None:
        record = self._record()
        was_open = record.trick_open
        super().observe(event)
        if int(event.phase) != int(gd.Phase.Play):
            return
        seat, action = int(event.seat), event.action
        self.plays.extend(play_tokens(action_vector(action, record.level), seat, record.level))
        if action.is_pass:
            if record.trick_open and not was_open:        # this pass ended the trick
                self.plays.append(WIND if record.holder in record.finished else SUB)
        elif int(event.cards_left) == 0:
            self.plays.extend((PLAYER + seat, FINISHED))

    # -- token streams ----------------------------------------------------------

    def tribute_prefix(self, record: RoundRecord) -> list[int]:
        """The round's tribute record as the play phase sees it."""
        if self.holders is not None:
            return [t for s in self.holders for t in _tribute_tokens(TRI_GIVE, s, s, BIG_JOKER)]
        gives = 2 if record.prev_order and record.is_double else 1
        tokens: list[int] = []
        for index, (giver, receiver, card) in enumerate(record.records):
            if index < gives:
                tokens += _tribute_tokens(TRI_GIVE, None if gives == 2 else receiver, giver, card)
            else:
                tokens += _tribute_tokens(TRI_BACK, receiver, giver, card)
        return tokens

    def back_prefix(self, record: RoundRecord) -> list[int]:
        """What a back-tribute decision is shown of the exchange so far.

        The lockstep arena hands the compiled agent every record so far as a
        give. With exactly two it writes them as a double tribute's gives
        (receiver unknown). A double back-tribute is simultaneous: the first
        return reaches the record only once the phase settles (the evaluators
        hold it, see ``eval.history_events.apply_and_observe``), so both
        returners see the same two gives. Before December 8, 2026 the second
        returner saw the first return as a third "give".
        """
        records = record.records
        hide = len(records) == 2
        return [t for giver, receiver, card in records
                for t in _tribute_tokens(TRI_GIVE, None if hide else receiver, giver, card)]

    # -- decisions --------------------------------------------------------------

    def decide(self, state: gd.MatchState) -> Decision:
        return self.decide_from_actions(state, self.engine_full.legal_actions(state))

    def decide_from_actions(self, state: gd.MatchState, actions: Sequence[gd.Action]) -> Decision:
        """Score the referee's complete full-mode legal list in its original order."""
        record = self._record()
        seat = int(state.to_move)
        level = record.level
        head = [RANK + level]
        hand_ours = [int(c) for c in state.hand(seat)]
        hand = np.asarray(hand_ours_to_theirs(hand_ours), np.float32)
        phase = state.phase
        if phase in (gd.Phase.Tribute, gd.Phase.BackTribute):
            cards, legal = tribute_plays(actions)
            if phase == gd.Phase.Tribute:
                receiver = None if record.is_double else record.prev_order[0]
                tokens, name = head + _tribute_tokens(TRI_GIVE, receiver, seat), "give"
            else:
                tokens = head + self.back_prefix(record) + \
                    _tribute_tokens(TRI_BACK, record.back_to(seat), seat)
                name = "back"
            q = self.model(tokens, seat, hand, legal)
            choice = int(np.argmax(q))
            card = card_theirs_to_ours(cards[choice])
            action = next(a for a in actions if int(a.cards[0]) == card)
            self.decisions += 1
            return Decision(name, tokens, hand, legal, q, choice, legal[choice], action,
                            legal_cards=cards)
        if phase != gd.Phase.Play:
            raise ValueError(f"no decision in phase {phase}")
        leading = not any(a.is_pass for a in actions)
        plays = danlm_legal_plays(actions, hand_ours, level, None if leading else record.top)
        tokens = head + self.tribute_prefix(record) + self.plays + [PLAYER + seat]
        if self._play_cache is None:
            q = self.model(tokens, seat, hand, plays.rows)
        else:
            q = self.model(tokens, seat, hand, plays.rows, cache=self._play_cache)
        choice = break_ties(q, plays.rows, level)
        self.decisions += 1
        self.declared_choices += int(plays.declared[choice])
        return Decision("play", tokens, hand, plays.rows, q, choice, plays.rows[choice],
                        plays.actions[choice], declared=plays.declared[choice])
