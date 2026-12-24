"""Frozen actor copies and the historical snapshot identity format."""
from __future__ import annotations

import copy
import hashlib
from typing import Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from train.history_model import HistoryActor


def snapshot_weights(model: HistoryActor) -> dict[str, torch.Tensor]:
    """A snapshot's acting weights: the state dict without auxiliary heads, which
    snapshots never use. Digests and saved snapshots are over this view, so a
    lineage keeps its snapshot identities when heads are added."""
    skip = model.auxiliary_parameter_names()
    return {k: v for k, v in model.state_dict().items() if k not in skip}


def copy_actor(actor: HistoryActor, device: str | torch.device | None = None) -> HistoryActor:
    """A frozen deep copy of ``actor`` with its parameters and buffers on ``device``
    (default: where they are). Each tensor is copied straight to ``device``, so a
    CPU copy of a GPU actor never holds a second full copy on the GPU."""
    if device is None:
        return copy.deepcopy(actor).requires_grad_(False).train()
    target = torch.device(device)
    memo: dict[int, Any] = {}
    for tensor in (*actor.parameters(), *actor.buffers()):
        if id(tensor) in memo:
            continue
        moved = tensor.detach().to(target, copy=True)
        memo[id(tensor)] = (torch.nn.Parameter(moved, requires_grad=False)
                            if isinstance(tensor, torch.nn.Parameter) else moved)
    return copy.deepcopy(actor, memo).to(target).requires_grad_(False).train()


def weights_digest(state: dict[str, torch.Tensor]) -> str:
    """Keep the per-tensor header used by existing population checkpoints."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()
