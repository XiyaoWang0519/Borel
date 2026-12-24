"""Optional CUDA graph replay for independent, row-padded parts of PPO.

Each block owns one input shape. Larger batches keep the ordinary computation.
Nothing is attached to the actor or its checkpoint. Only use a replay when
its backward finishes before the next call of that block.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from train.history_model import HistoryActor


class _Block(nn.Module):
    """Capture a method with its live parameters without replacing the actor's forward."""

    def __init__(self, fn: Callable, weights: Iterable[nn.Parameter],
                 inputs: tuple[Tensor, ...]) -> None:
        super().__init__()
        self.owner = fn.__self__
        self.fn = fn
        self.weights = tuple(weights)
        sizes = [p.numel() for p in self.weights]
        self.storage = self.weights[0].new_empty(sum(sizes))
        self.views = [v.view_as(p) for v, p in zip(self.storage.split(sizes), self.weights)]
        self.run = _capture(self, inputs)

    def forward(self, *args):
        return self.fn(*args)


def _capture(block: _Block, inputs: tuple[Tensor, ...]) -> Callable:
    # The captured graph retains its leaf accumulators on a side stream.
    # Give it independent leaves at the live weights' addresses, then connect
    # each replay to autograd through the actual parameters on this stream.
    weights = block.weights
    names = {id(p): name for name, p in block.named_parameters()}
    keys = [names[id(p)] for p in weights]
    samples = inputs + tuple(p.detach().requires_grad_() for p in weights)

    def run(*args):
        state = dict(zip(keys, args[len(inputs):], strict=True))
        return torch.func.functional_call(block, state, args[:len(inputs)])

    # Release the entire dry run before capture (the built-in warmup in
    # PyTorch 2.11 can keep a reference on yet another stream).
    def warmup() -> None:
        result = run(*samples)
        outputs = (result,) if isinstance(result, Tensor) else result
        args = tuple(x for x in samples if x.requires_grad)
        torch.autograd.grad(outputs, args, tuple(torch.zeros_like(x) for x in outputs))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        warmup()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.make_graphed_callables(run, samples, num_warmup_iters=0)
    return lambda *args: graph(*args, *weights)


class LearnerGraphs:
    """Capture at most three forward/backward pairs on the learner GPU."""

    def __init__(self, actor: HistoryActor, matches: int) -> None:
        from train.history_model import require_history_actor

        require_history_actor(actor)
        self.actor = actor
        # Capacity affects reuse and work on padding, never which rows are trained.
        self.decisions = 56 * min(matches, 8)
        self.rounds = 8 * min(matches, 8)
        self.positions = 192  # includes BOS
        self.counts: Counter[str] = Counter()
        # Each has a separate graph pool because an oversize minibatch may
        # skip any subset of the blocks.
        r, t = self.rounds, self.positions
        zeros = actor.bos.new_zeros
        rank = actor.rank_encoder
        summary = actor.round_summarizer
        public = (actor.bos, *actor.public.parameters(), *actor.phase_embedding.parameters(),
                  *actor.round_embedding.parameters(), *actor.stream.parameters(),
                  *actor.stream_norm.parameters())
        self._rank = _Block(
            rank.forward, rank.parameters(), (zeros(self.decisions, actor.config.obs_dim),))
        self._stream = _Block(
            actor.encode_stream, public,
            (zeros(r, t - 1, actor.public.in_features, dtype=torch.uint8),
             zeros(r, t - 1, dtype=torch.long), zeros(r, t - 1, dtype=torch.long),
             zeros(r, dtype=torch.long)))
        self._summary = _Block(
            summary.forward, summary.parameters(),
            (zeros(r, t, actor.config.width, requires_grad=True), zeros(r, dtype=torch.long),
             zeros(r, t, dtype=torch.long), zeros(r, dtype=torch.long)))

    def _replay(self, name: str, block: _Block, *args: Tensor):
        # The graph writes gradients at fixed addresses. Keep the accumulated
        # gradients separate so the second chunk cannot overwrite the first.
        if block.weights[0].grad is None:
            block.storage.zero_()
            for p, view in zip(block.weights, block.views):
                p.grad = view
        self.counts[name] += 1
        return block.run(*args)

    def rank(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        m = self.actor.rank_encoder
        n = len(obs)
        if n > self.decisions:
            self.counts["rank_eager"] += 1
            return m(obs)
        result = self._replay("rank", self._rank,
                              F.pad(obs, (0, 0, 0, self.decisions - n)))
        return result[0][:n], result[1][:n]

    def stream(self, tokens: Tensor, rounds: Tensor, phases: Tensor, lengths: Tensor) -> Tensor:
        m = self.actor
        n, t = rounds.shape
        b, s = self.rounds - n, self.positions - t - 1
        if b < 0 or s < 0:
            self.counts["stream_eager"] += 1
            return m.encode_stream(tokens, rounds, phases, lengths)
        # Valid queries cannot attend to trailing padding in a causal stream.
        result = self._replay("stream", self._stream,
                              F.pad(tokens, (0, 0, 0, s, 0, b)), F.pad(rounds, (0, s, 0, b)),
                              F.pad(phases, (0, s, 0, b)), F.pad(lengths, (0, b)))
        return result[:n, :t + 1]

    def summary(self, encoded: Tensor, lengths: Tensor, seats: Tensor, rounds: Tensor) -> Tensor:
        m = self.actor.round_summarizer
        n, t = seats.shape
        b, s = self.rounds - n, self.positions - t
        if b < 0 or s < 0:
            self.counts["summary_eager"] += 1
            return m(encoded, lengths, seats, rounds)
        # The unchanged lengths keep added positions out of cross-attention.
        result = self._replay("summary", self._summary,
                              F.pad(encoded, (0, 0, 0, s, 0, b)), F.pad(lengths, (0, b)),
                              F.pad(seats, (0, s, 0, b)), F.pad(rounds, (0, b)))
        return result[:n]
