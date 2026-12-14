"""Dense blocks and segmented action selection shared by history actors and learners."""
import torch
from torch import Tensor, nn


def mlp(inputs: int, width: int, layers: int, negative_slope: float = 0.0,
        norm: bool = False) -> nn.Sequential:
    """``layers`` blocks of Linear, optional LayerNorm, activation.

    Slope 0 is ReLU (``train.history_activation``). ``norm`` puts a LayerNorm
    between each Linear and its activation, so the activation input keeps one
    scale however large the block's input grows. LayerNorm initialisation draws
    no random numbers: the Linear weights are the same with and without it."""
    from train.history_activation import activation_module
    modules: list[nn.Module] = []
    for _ in range(layers):
        modules.append(nn.Linear(inputs, width))
        if norm:
            modules.append(nn.LayerNorm(width))
        modules.append(activation_module(negative_slope))
        inputs = width
    return nn.Sequential(*modules)


def select_actions(scores: Tensor, offsets: Tensor) -> Tensor:
    """Index of the first maximum in each variable-size list of legal plays."""
    n = len(offsets) - 1
    rows = torch.repeat_interleave(torch.arange(n, device=scores.device),
                                   offsets[1:] - offsets[:-1], output_size=len(scores))
    best = scores.new_full((n,), -torch.inf)
    best.scatter_reduce_(0, rows, scores, reduce="amax", include_self=True)
    indices = torch.arange(len(scores), device=scores.device)
    eligible = scores == best[rows]
    choices = torch.full((n,), len(scores), device=scores.device, dtype=torch.long)
    choices.scatter_reduce_(0, rows, torch.where(eligible, indices, len(scores)),
                            reduce="amin", include_self=True)
    choices -= offsets[:-1]
    return choices
