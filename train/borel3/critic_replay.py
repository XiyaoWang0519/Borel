"""CUDA replay for the fixed-size critic chunks of the single-process learner."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class CriticReplay:
    """Replay exactly one full chunk at a time, using the live parameters.

    The graph owns temporary inputs and gradient buffers, never a copy of
    the weights. Short chunks run eagerly and add to the same gradients.
    """

    def __init__(self, critic: nn.Module, obs: Tensor, hidden: Tensor, target: Tensor) -> None:
        self.params = tuple(critic.parameters())
        self.obs, self.hidden, self.target = obs.clone(), hidden.clone(), target.clone()
        self.scale = target.new_ones(())
        self.grads = [torch.zeros_like(p) for p in self.params]

        def run() -> Tensor:
            error = critic(self.obs, self.hidden) - self.target
            total = error.square().sum()
            grads = torch.autograd.grad(total, self.params, grad_outputs=self.scale)
            torch._foreach_add_(self.grads, grads)
            return total.detach() * self.scale

        stream = torch.cuda.Stream(device=obs.device)
        stream.wait_stream(torch.cuda.current_stream(obs.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
            self.forward = torch.cuda.CUDAGraph()
            self.backward = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.forward, stream=stream), torch.no_grad():
                self.values = critic(self.obs, self.hidden)
            with torch.cuda.graph(self.backward, stream=stream):
                self.loss = run()
        torch.cuda.current_stream(obs.device).wait_stream(stream)

    def begin(self, rows: int) -> None:
        """Bind fresh grad buffers after zero_grad and before the first chunk."""
        if any(p.grad is not None for p in self.params):
            raise RuntimeError("critic replay requires cleared gradients")
        torch._foreach_zero_(self.grads)
        self.scale.fill_(1 / rows)
        for p, grad in zip(self.params, self.grads, strict=True):
            p.grad = grad

    def replay(self, obs: Tensor, hidden: Tensor, target: Tensor | None = None) -> Tensor:
        if obs.shape != self.obs.shape or hidden.shape != self.hidden.shape:
            raise ValueError("wrong critic replay chunk")
        self.obs.copy_(obs)
        self.hidden.copy_(hidden)
        if target is None:
            self.forward.replay()
            return self.values.clone()
        self.target.copy_(target)
        self.backward.replay()
        return self.loss.clone()
