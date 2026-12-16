"""FP32 Muon for hidden weight matrices, with ordinary Adam for the rest."""
from __future__ import annotations

import math

import torch
from torch import nn


def split_actor_parameters(actor: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Hidden linear and attention matrices vs. all remaining parameters.

    Only actual matrix multiplies qualify, not embedding tables, gates or
    learned attention biases that happen to be two-dimensional. Keep the final
    prediction projections of all heads (and the retired response bridge) on Adam.
    """
    outputs = {actor.response_bridge.weight} if hasattr(actor, "response_bridge") else set()
    for name, module in actor.named_modules():
        if isinstance(module, nn.Sequential) and (name.endswith("_head") or name == "fusion"):
            outputs.add(module[-1].weight)
    hidden = set()
    for module in actor.modules():
        if isinstance(module, nn.Linear):
            hidden.add(module.weight)
        elif isinstance(module, nn.MultiheadAttention):
            hidden.add(module.in_proj_weight)
    hidden -= outputs
    return ([p for p in actor.parameters() if p in hidden],
            [p for p in actor.parameters() if p not in hidden])


def orthogonalize(update: torch.Tensor) -> torch.Tensor:
    """Five quintic Newton–Schulz iterations; work on the smaller Gram matrix."""
    x = update.T if update.size(0) > update.size(1) else update
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        b = -4.7750 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.T if update.size(0) > update.size(1) else x


class Muon(torch.optim.Optimizer):
    """Local momentum, Nesterov update, and shape-scaled orthogonalisation."""

    def __init__(self, params: list[nn.Parameter], lr: float) -> None:
        super().__init__(params, dict(lr=lr, momentum=0.95))

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                momentum = state["momentum_buffer"]
                beta = group["momentum"]
                momentum.lerp_(p.grad, 1 - beta)
                update = p.grad.lerp(momentum, beta)
                scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                p.add_(orthogonalize(update), alpha=-group["lr"] * scale)
