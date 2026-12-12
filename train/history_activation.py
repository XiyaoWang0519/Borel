"""The hidden-unit nonlinearity of the history player.

``negative_slope == 0`` is the original ReLU: a unit whose input is negative
outputs exactly zero and receives no gradient. Measured on the large lineage
(``docs/reports/plateau-diagnostics-2026-11-27.md``): such units accumulate
during training and do not return, up to 96% of the last scoring layer.

``negative_slope > 0`` is a leaky ReLU: negative inputs pass scaled by the
slope, so every unit keeps a gradient. It adds no parameters, so a checkpoint
trained with one slope loads with another; only the function changes.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def check_slope(negative_slope: float) -> float:
    slope = float(negative_slope)
    if not 0.0 <= slope < 1.0:
        raise ValueError("negative_slope must be in [0, 1)")
    return slope


def activation_module(negative_slope: float = 0.0, *, inplace: bool = False) -> nn.Module:
    """``nn.ReLU`` for slope 0 (the module every earlier checkpoint was built with)."""
    slope = check_slope(negative_slope)
    return nn.LeakyReLU(slope, inplace=inplace) if slope else nn.ReLU(inplace=inplace)


def activate(x: Tensor, negative_slope: float = 0.0) -> Tensor:
    """The same function as ``activation_module(negative_slope)(x)``."""
    return F.leaky_relu(x, negative_slope) if negative_slope else torch.relu(x)


def module_slope(module: object) -> float | None:
    """The slope a module or callable applies, or ``None`` if it is neither ReLU form."""
    if module is F.relu or type(module) is nn.ReLU:
        return 0.0
    if type(module) is nn.LeakyReLU:
        return float(module.negative_slope)
    return None
