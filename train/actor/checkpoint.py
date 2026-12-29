"""History player records and reconstruction for training and inference.

Keep the actor constructor local to the three operations that create one.
Loading a training checkpoint maps tensors to CPU before transferring the two
networks. Evaluation can build the actor alone from a policy record.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch

from train.ckpt import load_checkpoint, save_checkpoint, validate_checkpoint_payload
from train.common.critic import HistoryCritic
from train.history_policy_config import HistoryPolicyConfig, config_record
from train.public_history import TOKEN_SCHEMA_VERSION

if TYPE_CHECKING:
    from train.history_model import HistoryActor


STAGE = "history_ppo"


def checkpoint_payload(actor: HistoryActor, critic: HistoryCritic, *, lineage: str, seed: int,
                       optimizer: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
                       progress: dict[str, Any] | None = None, rng: dict[str, Any] | None = None,
                       ) -> dict[str, Any]:
    """The on-disk record of a history player.

    ``stage`` marks the lineage, ``init``/``teacher`` record the training
    boundary of DESIGN 1.1, and ``token_schema`` pins what the actor reads.
    The remaining keys follow ``train.ckpt`` so one atomic writer serves both
    the old and the new players; old evaluators reject this stage explicitly.
    """
    if actor.config != critic.config:
        raise ValueError("actor and critic must share one architecture config")
    return {
        "stage": STAGE, "lineage": str(lineage), "init": "random", "teacher": None,
        "token_schema": TOKEN_SCHEMA_VERSION, "seed": int(seed),
        "model_config": config_record(actor.config), "model": actor.state_dict(),
        "critic": critic.state_dict(), "optimizer": optimizer or {},
        "config": dict(config or {}, stage=STAGE, init="random", teacher=None),
        "progress": dict(progress or {}), "rng": dict(rng or {}),
    }


def save_history_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    if payload.get("stage") != STAGE:
        raise ValueError("only history_ppo payloads are written by this helper")
    save_checkpoint(path, payload)


def load_history_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                            ) -> tuple[HistoryActor, HistoryCritic, dict[str, Any]]:
    """Load a history player. Anything else (old MLP stages, teachers) is refused.

    CPU first: the payload is read onto the CPU (memory-mapped when possible,
    ``train.ckpt.load_cpu``) and only the rebuilt actor and critic move to
    ``device``. The returned payload stays on the CPU, so a checkpoint's
    population snapshots and optimizer state never pass through the GPU here;
    callers move what they need (``optimizer.load_state_dict`` places moments on
    each parameter's device)."""
    return load_history_checkpoint_payload(load_checkpoint(path, "cpu"), device)


def load_history_checkpoint_payload(payload: dict[str, Any], device: str | torch.device = "cpu"
                                    ) -> tuple[HistoryActor, HistoryCritic, dict[str, Any]]:
    """Reconstruct the same actor and critic from a loaded checkpoint."""
    validate_checkpoint_payload(payload)
    actor = history_actor_from_payload(payload)
    with torch.random.fork_rng(devices=[]):
        critic = HistoryCritic(actor.config)
    critic.load_state_dict(payload["critic"])
    return actor.to(device), critic.to(device), payload


def history_actor_from_payload(payload: dict[str, Any]) -> HistoryActor:
    """Build the CPU actor shared by the training and inference file formats."""
    from train.history_model import HistoryActor

    if payload.get("stage") != STAGE:
        raise ValueError(f"not a history_ppo checkpoint: stage={payload.get('stage')!r}")
    if payload.get("init") != "random" or payload.get("teacher") is not None:
        raise ValueError("history players must start randomly and have no teacher")
    if payload.get("token_schema") != TOKEN_SCHEMA_VERSION:
        raise ValueError("token schema mismatch")
    config = HistoryPolicyConfig.from_record(payload["model_config"])
    # Loading replaces every initial weight. Leave the caller's CPU draws
    # unchanged, even when a later state-dict check fails.
    with torch.random.fork_rng(devices=[]):
        actor = HistoryActor(config)
    actor.load_state_dict(payload["model"])
    if actor.obs_mask_prob is not None and float(actor.obs_mask_prob) != 1.0:
        raise ValueError("checkpoint saved during the removed observation-mask warmup "
                         "(obs_mask_prob < 1); load it with an older source tree")
    return actor


def with_negative_slope(actor: HistoryActor, critic: HistoryCritic, negative_slope: float
                        ) -> tuple[HistoryActor, HistoryCritic]:
    """The same weights with every hidden unit at ``negative_slope``.

    The slope adds no parameter, so both state dicts load unchanged; only the
    function differs (``train.history_activation``). Used when a run resumes
    with a different slope than it was saved with."""
    from train.history_model import HistoryActor

    config = replace(actor.config, negative_slope=negative_slope)
    with torch.random.fork_rng(devices=[]):
        new_actor, new_critic = HistoryActor(config), HistoryCritic(config)
    new_actor.load_state_dict(actor.state_dict())
    new_critic.load_state_dict(critic.state_dict())
    device = next(actor.parameters()).device
    return new_actor.to(device), new_critic.to(device)


def extend_actor(base: HistoryActor, config: HistoryPolicyConfig) -> HistoryActor:
    """The same actor with ``config``'s auxiliary heads added (freshly
    initialised); every other parameter is copied, so the policy is unchanged.
    Only ``aux_heads`` may differ between the two configurations, and heads
    are never removed."""
    from train.history_model import HistoryActor

    if config_record(replace(base.config, aux_heads=config.aux_heads)) != config_record(config):
        raise ValueError("extend_actor changes only the auxiliary heads")
    if not set(base.aux_head_names) <= set(config.aux_head_names):
        raise ValueError("auxiliary heads cannot be removed from a trained actor")
    actor = HistoryActor(config)
    missing, unexpected = actor.load_state_dict(base.state_dict(), strict=False)
    added = actor.auxiliary_parameter_names() - base.auxiliary_parameter_names()
    if unexpected or set(missing) != added:
        raise ValueError(f"extended actor weights do not fit: missing {missing}, extra {unexpected}")
    return actor.to(next(base.parameters()).device)
