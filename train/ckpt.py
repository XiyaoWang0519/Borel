"""Atomic checkpoints with the model, optimizer, schedules and all learner RNGs."""
from contextlib import contextmanager
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any, BinaryIO, Iterator

import numpy as np
import torch

SCHEMA_VERSION = 1


def rng_state(rng: np.random.Generator) -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": rng.bit_generator.state,
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict[str, Any], rng: np.random.Generator) -> None:
    random.setstate(state["python"])
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        # A resume can see fewer devices than the save did (a rank pinned to
        # one GPU after a save that saw all four); unseen devices have no
        # generator to restore.
        for index, item in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(item.cpu(), index)


@contextmanager
def _atomic_output(path: str | Path) -> Iterator[BinaryIO]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        # Persist the directory entry as well as the file on POSIX filesystems.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    with _atomic_output(path) as stream:
        torch.save({**payload, "schema_version": SCHEMA_VERSION}, stream)


def copy_checkpoint(source: Path, destination: Path) -> None:
    """Publish a detached byte copy with the same durability as a fresh save."""
    with source.open("rb") as original, _atomic_output(destination) as output:
        shutil.copyfileobj(original, output, length=4 * 1024 * 1024)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Read a training checkpoint. On the CPU the file is memory-mapped when this
    PyTorch and file format allow it (``mmap=True``), so several processes
    resuming the same file share its read-only pages instead of each holding a
    private copy; anything else falls back to an ordinary read."""
    # Only load checkpoints from this trusted training run; optimizer/RNG state
    # requires Python objects beyond the weights-only allowlist.
    if torch.device(device).type == "cpu":
        return validate_checkpoint_payload(load_cpu(path))
    payload = torch.load(path, map_location=device, weights_only=False)
    return validate_checkpoint_payload(payload)


def load_cpu(path: str | Path) -> Any:
    """``torch.load`` onto the CPU, memory-mapped when possible.

    Mapped tensors are copy-on-write views of the file (PyTorch maps it
    privately), so they behave as ordinary CPU tensors; a module or optimizer
    that copies them into its own storage releases the mapping with the payload.
    A legacy (non-zip) file, a PyTorch without ``mmap`` or a path that cannot be
    mapped falls back to reading the file into memory."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except (RuntimeError, TypeError, ValueError, OSError):
        return torch.load(path, map_location="cpu", weights_only=False)


def validate_checkpoint_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate an already-deserialized training checkpoint."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported training checkpoint schema")
    required = {"model_config", "model", "optimizer", "config", "progress", "rng"}
    if not required <= payload.keys():
        raise ValueError(f"incomplete checkpoint: {required - payload.keys()}")
    return payload
