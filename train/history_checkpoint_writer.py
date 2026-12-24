"""A single, bounded writer for the periodic checkpoints of the history trainer."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from train.ckpt import copy_checkpoint
from train.actor.checkpoint import save_history_checkpoint

if TYPE_CHECKING:
    from train.history_ppo import HistoryTrainer


def _stage(trainer: HistoryTrainer) -> dict[str, Any]:
    """Take ownership of a fresh payload before any more sampling or learning."""
    state = trainer.payload()
    memo: dict[int, Any] = {}
    # HistoryPopulation.state_dict already detached and cloned these CPU
    # weights for this payload. Keep those private copies. Metadata and the
    # remaining state may still alias live objects and must be copied.
    for entry in state["population"]["snapshots"].values():
        weights = entry["model"]
        memo[id(weights)] = weights

    def stage_tensors(item: Any) -> None:
        if id(item) in memo:
            return
        if isinstance(item, torch.Tensor):
            memo[id(item)] = item.detach().to(device="cpu", copy=True)
        elif isinstance(item, dict):
            for value in item.values():
                stage_tensors(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                stage_tensors(value)

    stage_tensors(state)
    # Preserve state_dict metadata and shared objects within the sealed copy.
    return deepcopy(state, memo)


def _publish(root: Path, payload: dict[str, Any]) -> None:
    latest = root / "latest.pt"
    numbered = root / f"update-{payload['progress']['updates']:06d}.pt"
    save_history_checkpoint(latest, payload)
    copy_checkpoint(latest, numbered)


@contextmanager
def periodic_checkpoints(trainer: HistoryTrainer) -> Iterator[Callable[[], None]]:
    """Call after each logged update on rank zero. Drain before the final save."""
    def due() -> bool:
        return trainer.progress["updates"] % trainer.config.checkpoint_updates == 0

    if getattr(trainer, "rank", 0) != 0:
        yield lambda: None
        return
    if not trainer.config.checkpoint_overlap:
        def synchronous() -> None:
            if due():
                trainer.save_periodic()

        yield synchronous
        return

    pending: Future[None] | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="history-save") as writer:
        def finish() -> None:
            nonlocal pending
            task, pending = pending, None
            if task is not None:
                task.result()

        def after_update() -> None:
            nonlocal pending
            # No second update or final save can overtake a failed write.
            finish()
            if due():
                pending = writer.submit(_publish, trainer.output, _stage(trainer))

        try:
            yield after_update
        finally:
            finish()
