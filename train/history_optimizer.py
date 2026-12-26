"""Adam and hybrid Muon construction and checkpoint restore for history PPO."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from train.history_config import HistoryPPOConfig
    from train.history_ppo import HistoryTrainer


def make_optimizers(
    actor: torch.nn.Module, critic: torch.nn.Module, config: HistoryPPOConfig,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Construct the actor and critic optimizers in parameter registration order."""
    critic_lr = config.critic_lr if config.critic_lr is not None else config.lr
    if config.fused_adam and device.type != "cuda":
        raise ValueError("fused_adam requires a CUDA training device")
    fused = True if config.fused_adam else None
    if config.optimizer == "muon":
        from train.common.muon import HybridMuonAdam
        return (HybridMuonAdam(actor, config.lr, config, fused),
                HybridMuonAdam(critic, critic_lr, config, fused))
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.lr, fused=fused)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr, fused=fused)
    return actor_optimizer, critic_optimizer


def _move_optimizer_steps_to_cpu(optimizer: torch.optim.Optimizer) -> None:
    """Keep Adam step scalars on CPU after a CUDA ``load_state_dict``.

    ``load_checkpoint(..., map_location=device)`` places saved step tensors on
    the learner's GPU; default multi-tensor Adam then calls ``step.item()``
    twice per parameter per minibatch, causing hundreds of CUDA stream
    synchronizations per step. Returning ``step`` to CPU matches a fresh
    optimizer bitwise without touching ``param_groups`` flags.
    """
    if any(group.get("capturable") or group.get("fused") for group in optimizer.param_groups):
        return
    for state in optimizer.state.values():
        step = state.get("step")
        if isinstance(step, torch.Tensor) and step.device.type != "cpu":
            state["step"] = step.cpu()


def _own_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Give CPU-resident optimizer state its own storage.

    ``Optimizer.load_state_dict`` keeps a saved tensor as is when it already has
    the parameter's device (Adam's CPU ``step`` scalars, every moment of a CPU
    learner). With a memory-mapped checkpoint those would stay views of the
    file and keep its mapping alive after the payload is dropped."""
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                state[key] = value.clone()


def _restore_adam(optimizer: torch.optim.Optimizer, saved: dict[str, Any]) -> None:
    """Resume the saved moments and counters with the requested Adam implementation."""
    # load_state_dict restores group options too. Select the current setting
    # before loading so that Adam places fused step counters with their parameters.
    groups = [dict(g, fused=optimizer.defaults["fused"]) for g in saved["param_groups"]]
    optimizer.load_state_dict(dict(saved, param_groups=groups))
    _move_optimizer_steps_to_cpu(optimizer)
    _own_optimizer_state(optimizer)


def load_extended_optimizers(trainer: "HistoryTrainer", payload: dict[str, Any], *,
                             keep_lr: bool) -> None:
    """Restore Adam for existing parameters and start added heads with no state.
    ``keep_lr`` keeps the configured learning rates instead of the saved ones."""
    for name, optimizer in (("actor", trainer.actor_optimizer),
                            ("critic", trainer.critic_optimizer)):
        saved = copy.deepcopy(payload["optimizer"][name])
        count = len(list(optimizer.param_groups[0]["params"]))
        known = saved["param_groups"][0]["params"]
        if len(saved["param_groups"]) != 1 or len(known) > count or (
                name == "critic" and len(known) != count):
            raise ValueError("saved optimizer state does not fit the extended actor")
        if name == "actor" and trainer.actor.config.grid_layers:
            # extend_actor preserves the order of existing parameters, but new
            # heads precede the grid and teaching head. Skip only the new names.
            kept = [i for i, (key, _) in enumerate(trainer.actor.named_parameters())
                    if key in payload["model"]]
            remap = dict(zip(known, kept, strict=True))
            saved["state"] = {remap[i]: state for i, state in saved["state"].items()}
        saved["param_groups"][0]["params"] = list(range(count))
        # Non-grid extensions still require new parameters to come last.
        params = optimizer.param_groups[0]["params"]
        for index, entry in saved.get("state", {}).items():
            for key in ("exp_avg", "exp_avg_sq"):
                if key in entry and tuple(entry[key].shape) != tuple(params[index].shape):
                    raise ValueError("saved optimizer state does not line up with the extended "
                                     f"{name} (parameter {index}): new parameters must come last")
        lr = optimizer.param_groups[0]["lr"]
        _restore_adam(optimizer, saved)
        if keep_lr:
            optimizer.param_groups[0]["lr"] = lr


def restore_optimizers(trainer: HistoryTrainer, payload: dict[str, Any], *,
                       extended: bool) -> None:
    """Restore the optimizers for a regular or extended actor checkpoint."""
    if extended:
        load_extended_optimizers(trainer, payload, keep_lr=False)
    else:
        _restore_adam(trainer.actor_optimizer, payload["optimizer"]["actor"])
        _restore_adam(trainer.critic_optimizer, payload["optimizer"]["critic"])
