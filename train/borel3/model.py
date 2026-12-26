"""Borel 3: public events and private board share the same four base layers."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from train.borel3 import DEPTHS
from train.borel3.attention import Candidates, DenseAttention, Layer, Readout
from train.borel3.history import PublicCache, PublicHistory
from train.borel3.inputs import BoardEmbedding
from train.common.inputs import DecisionInputs
from train.common.segments import segment_log_softmax
from train.history_candidates import AFTERSTATE_DIM, afterstate_features


@dataclass(frozen=True)
class Borel3Config:
    slots: int = 64
    width: int = 384
    head_dim: int = 64
    move_width: int = 128
    shared: bool = True
    balance: bool = True
    feedback: bool = False
    pooled: bool = False
    architecture: str = "borel3"

    def __post_init__(self) -> None:
        if self.architecture != "borel3":
            raise ValueError("unknown Borel 3 architecture")
        if self.slots not in (59, 64):
            raise ValueError("Borel 3 requires 59 or 64 board slots")
        if (min(self.width, self.head_dim, self.move_width) < 1 or self.width % 2
                or self.width % self.head_dim or self.move_width % 4):
            raise ValueError("need even width divisible by head_dim and move_width divisible by 4")


@dataclass
class Exit:
    board: Tensor         # [decisions, slots, width]
    features: Tensor      # z, [legal moves, move_width]
    logits: Tensor        # [legal moves], engine order
    log_probs: Tensor     # normalized over the complete list for each decision


class Borel3Actor(nn.Module):
    def __init__(self, config: Borel3Config = Borel3Config()) -> None:
        super().__init__()
        self.config = config
        d, c, heads = config.width, config.move_width, config.width // config.head_dim
        self.history = PublicHistory(d, heads)
        self.board = BoardEmbedding(config.slots, d)
        self.move = nn.Sequential(nn.Linear(154 + AFTERSTATE_DIM, c), nn.GELU(), nn.Linear(c, c))
        self.move_kv = nn.Linear(c, 2 * d)
        self.reason = nn.ModuleList(Layer(d, heads) for _ in range(2 if config.shared else 8))
        self.norm = nn.LayerNorm(d)
        self.readout = Readout(d, c, config.pooled)
        if config.feedback:
            self.feedback = nn.Linear(c, c)

    def exits(self, inputs: DecisionInputs, depths: tuple[int, ...] = DEPTHS, *,
              caches: list[PublicCache] | None = None, block_size: int = 512) -> dict[int, Exit]:
        """One forward through the deepest requested exit. Depth counts two-layer cycles."""
        if not depths or any(k not in DEPTHS for k in depths):
            raise ValueError("request one or more of depths 1, 2, 4")
        if inputs.round_index is None or inputs.learner_graphs is not None:
            raise ValueError("Borel 3 requires decision rounds and its own eager forward")
        if len(inputs.offsets) != inputs.decisions + 1 or inputs.cand.shape[1:] != (154,):
            raise ValueError("expected ragged engine moves [candidates,154]")
        if (hasattr(self, "_learner_precision") and torch.is_grad_enabled()
                and block_size == 512 and inputs.decisions):
            # Keep ordinary and long legal lists in a single dynamic block
            # when the padded bank fits the same 128 x 512 token budget.
            block_size = max(block_size, 65536 // inputs.decisions)
        layout = Candidates.layout(inputs.offsets, len(inputs.cand), block_size)
        history, visible = self.history(inputs.streams, inputs.match_index, inputs.prefix,
                                        inputs.seat, inputs.round_index, caches)
        return self._score(inputs.obs, inputs.cand, inputs.rows, layout, history, visible, depths)

    def _score(self, obs: Tensor, cand: Tensor, rows: Tensor, layout: Candidates,
               history: list[Tensor] | tuple[Tensor, ...], visible: Tensor,
               depths: tuple[int, ...], *, sampled: Tensor | None = None,
               survivors: dict[int, tuple[Tensor, int]] | None = None,
               projected: bool = False, boards: list[Tensor] | None = None) -> dict[int, Exit]:
        """Common private pass. Mixed rollout reads one selected exit per row."""
        mode = getattr(self, "_learner_precision", None)
        x = self.board(obs)
        moves = self.move(afterstate_features(obs, cand, rows, include_action=True))
        kv = self.move_kv(moves)
        dense = None
        # Packed learner chunks share one move bank and bias across all layers.
        # Reserve ragged Triton for layouts without this bounded dense path.
        if projected and layout.flat is not None:
            dense = DenseAttention.prepare(x, visible, kv, layout, self.history.base[0].heads,
                                           self.config.balance)
        for layer, memory in zip(self.history.base, history):
            x = layer.private(x, memory, visible, kv, layout, self.config.balance,
                              projected=projected, dense=dense, mode=mode)
        if self.config.feedback:
            moves = moves + self.feedback(self.readout(self.norm(x), moves, layout, rows))
            kv = self.move_kv(moves)
            if dense is not None:
                dense = DenseAttention(kv[layout.blocks[0][0]], dense.bias)
        outputs = {}
        selected = x
        active = None
        current, mask, bank = history[-1], visible, layout
        for k in range(1, max(depths) + 1):
            if survivors and k in survivors:
                active, longest = survivors[k]
                x = selected.index_select(0, active)
                current = history[-1].index_select(0, active)
                mask = visible.index_select(0, active)
                bank = layout.subset(active, longest)
            start = 0 if self.config.shared else 2 * (k - 1)
            for i in (start, start + 1):
                memory = history[len(self.history.base) + i] if projected else current
                x = self.reason[i].private(x, memory, mask, kv, bank, self.config.balance,
                                           projected=projected, dense=dense, mode=mode)
            # torch 2.11 traces membership in a tuple of symbolic integers
            # as False. Compare explicitly so each requested exit is retained.
            if any(d == k for d in depths):
                if sampled is not None:
                    if survivors:
                        # Frozen collection only. Keep completed rows untouched
                        # and read out all moves once in original engine order.
                        if active is None:
                            selected = x
                        else:
                            selected.index_copy_(0, active, x)
                    else:
                        selected = torch.where(sampled[:, None, None] == k, x, selected)
                    if k != max(depths):
                        continue
                board = self.norm(x if sampled is None else selected)
                if boards is not None:
                    # Earlier exits without a continuation target need only
                    # the two board losses. The PPO exit always scores all moves.
                    boards.append(board)
                    if k != max(depths):
                        continue
                z = self.readout(board, moves, layout, rows)
                logits = self.readout.score(z).squeeze(-1)
                logp = segment_log_softmax(logits, rows, len(obs))
                outputs[k if sampled is None else 0] = Exit(board, z, logits, logp)
        return outputs

    def forward(self, inputs: DecisionInputs, depth: int = 1, *,
                caches: list[PublicCache] | None = None, block_size: int = 512) -> Exit:
        return self.exits(inputs, (depth,), caches=caches, block_size=block_size)[depth]

    @torch.no_grad()
    def act(self, inputs: DecisionInputs, generator: torch.Generator | None = None, *,
            greedy: bool = True, depth: int = 1, caches: list[PublicCache] | None = None,
            encoded: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if encoded is not None:
            raise ValueError("legacy history encodings are incompatible with Borel 3")
        output = self(inputs, depth, caches=caches)
        return choose(output, inputs.offsets, greedy=greedy, generator=generator)


def choose(output: Exit, offsets: Tensor, *, greedy: bool,
           generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    """Local indices and log probabilities. argmax resolves ties in engine order."""
    scores = output.logits
    if not torch.isfinite(output.log_probs).all():
        raise FloatingPointError("non-finite Borel 3 policy")
    if not greedy:
        scores = scores - torch.empty_like(scores).exponential_(generator=generator).log()
    choices = torch.stack([part.argmax() for part in scores.split(offsets.diff().tolist())])
    return choices, output.log_probs[offsets[:-1] + choices]
