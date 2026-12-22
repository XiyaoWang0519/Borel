"""Replay FP32 clipping and the pre-clip encoder diagnostics within one PPO update."""
from __future__ import annotations

from collections.abc import Iterable

import torch

from train.history_gradients import ActorGradientClipper


class GradientClipGraph:
    """Never capture the host-side finite check or any optimizer call.

    IPC reduction already delivers fixed views. In the ordinary learner the
    active gradients are staged once per minibatch. Their clipped storage can
    then serve as the stable input to the Adam graph.
    """

    def __init__(self, actor: ActorGradientClipper, critic: Iterable[torch.nn.Parameter],
                 max_norm: float, *, fixed_grads: bool) -> None:
        self.actor = actor
        self.critic = tuple(critic)
        self.params = actor.parameters + self.critic
        self.max_norm = max_norm
        self.fixed = fixed_grads
        self.warm = False
        self.replays = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.device = self.params[0].device
        self.enabled = self.device.type == "cuda" and actor.reuse_norms and all(
            p.device == self.device and p.dtype == torch.float32 for p in self.params)

    def _eager(self):
        actor, encoder = self.actor(self.max_norm)
        critic = torch.nn.utils.clip_grad_norm_(self.critic, self.max_norm)
        return actor, critic, encoder

    def _prepare(self, grads: list[torch.Tensor | None]) -> bool:
        mask = [g is not None for g in grads]
        n = len(self.actor.parameters)
        if not any(mask[:n]) or not any(mask[n:]):
            return False
        self.mask = mask
        self.active = [p for p, live in zip(self.params, mask) if live]
        live = [g for g in grads if g is not None]
        if any(g.layout != torch.strided or g.requires_grad or not g.is_contiguous() for g in live):
            return False
        self.inputs = live if self.fixed else [torch.empty_like(g) for g in live]
        return True

    def _capture(self) -> None:
        self.stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.outputs = self._eager()
            finally:
                self.graph.capture_end()
        current.wait_stream(self.stream)

    @torch.no_grad()
    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        if not self.enabled or not self.warm:
            self.warm = True
            return self._eager()
        grads = [p.grad for p in self.params]
        if self.graph is None:
            if not self._prepare(grads):
                return self._eager()
        elif self.mask != [g is not None for g in grads]:
            return self._eager()
        live = [g for g in grads if g is not None]
        if self.fixed:
            if any(g is not src for g, src in zip(live, self.inputs)):
                return self._eager()
        else:
            if any(g.layout != torch.strided or g.requires_grad or not g.is_contiguous() for g in live):
                return self._eager()
            torch._foreach_copy_(self.inputs, live)
            for p, g in zip(self.active, self.inputs):
                p.grad = g
        if self.graph is None:
            self._capture()
        assert self.graph is not None
        self.graph.replay()
        self.replays += 1
        return self.outputs
