"""Muon for hidden projections, Adam for all other parameters."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


def orthogonalize(matrix: Tensor, steps: int = 5) -> Tensor:
    """Approximate the polar factor with Muon's quintic Newton-Schulz iteration."""
    x = matrix.float()
    if matrix.size(0) > matrix.size(1):
        x = x.T
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return (x.T if matrix.size(0) > matrix.size(1) else x).to(matrix.dtype)


def partition(module: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Use only hidden Linear weights. Raw 2-D parameters include gates and positions."""
    muon = set()
    for name, layer in module.named_modules():
        if not isinstance(layer, nn.Linear) or layer.out_features == 1:
            continue
        parts = name.lower().split(".")
        if any("gate" in p or "embed" in p or p.endswith("_head") or
               p in ("head", "logits", "classifier", "aux", "board", "event", "public")
               for p in parts):
            continue
        muon.add(layer.weight)
    return ([p for p in module.parameters() if p in muon],
            [p for p in module.parameters() if p not in muon])


class HybridMuonAdam(torch.optim.Optimizer):
    """One state dict with two disjoint groups, in stable registration order."""

    def __init__(self, module: nn.Module, lr: float, config: Any,
                 fused: bool | None = None) -> None:
        hidden, rest = partition(module)
        self.adam = torch.optim.Adam([dict(params=rest)], lr=lr, fused=fused)
        group = dict(params=hidden, lr=config.muon_lr or lr, momentum=config.muon_momentum,
                     ns_steps=config.muon_ns_steps, weight_decay=config.muon_weight_decay)
        super().__init__([self.adam.param_groups[0], group], dict(fused=fused))
        self._bind()

    def _bind(self) -> None:
        self.adam.param_groups = [self.param_groups[0]]
        self.adam.state = self.state

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._bind()

    @torch.no_grad()
    def step(self, closure=None) -> Tensor | None:
        loss = self.adam.step(closure)
        group = self.param_groups[1]
        lr, beta = group["lr"], group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            buf = state["momentum_buffer"]
            buf.lerp_(p.grad, 1 - beta)
            update = orthogonalize(p.grad.lerp(buf, beta), group["ns_steps"])
            if group["weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            # Polar factors have RMS ~1/sqrt(max(m,n)). Match Adam's typical 0.2 RMS.
            p.add_(update, alpha=-lr * 0.2 * math.sqrt(max(p.shape)))
        return loss
