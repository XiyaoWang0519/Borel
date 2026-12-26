"""Short-lived CPU replay of critic inputs and fixed return targets."""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch


class CriticHistory(deque):
    """Each entry owns only completed rows. Deliberately cold after resume."""

    def remember(self, buffer: Any, seats: np.ndarray | None = None) -> None:
        rows = buffer.samples
        data = buffer.compact()
        self.append((data["obs"][rows], data["hidden"][rows], seats, buffer.returns[rows]))


def backward_rows(critic: torch.nn.Module, batch: tuple, device: torch.device,
                  coefficient: float = 1.0, chunk: int = 256) -> None:
    obs, hidden, seats, returns = batch
    for start in range(0, len(returns), chunk):
        part = slice(start, start + chunk)
        inputs = [torch.as_tensor(x[part], device=device) for x in (obs, hidden)]
        if seats is not None:
            inputs.append(torch.as_tensor(seats[part], device=device))
        target = torch.as_tensor(returns[part], device=device)
        loss = (critic(*inputs) - target).square().sum() * (coefficient / len(returns))
        loss.backward()
