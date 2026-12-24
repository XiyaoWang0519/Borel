"""Exact state comparison for the CPU revision and distributed trajectory tools."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import struct
from typing import Any

import numpy as np
import torch


def fingerprint(value: Any) -> dict[str, Any]:
    """Stable SHA-256 over typed fields, shapes and bits, including signed zeros."""
    digest = hashlib.sha256()
    counts = dict(tensors=0, bytes=0, leaves=0)

    def tag(text: str) -> None:
        raw = text.encode()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)

    def emit(item: Any) -> None:
        if is_dataclass(item):
            tag(f"dataclass:{type(item).__qualname__}")
            emit(asdict(item))
        elif isinstance(item, dict):
            tag(f"map:{len(item)}")
            for key in sorted(item, key=repr):
                emit(key)
                emit(item[key])
        elif isinstance(item, (tuple, list)):
            tag(f"{type(item).__name__}:{len(item)}")
            for child in item:
                emit(child)
        elif isinstance(item, (torch.Tensor, np.ndarray, np.generic)):
            ary = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
            if ary.dtype.hasobject:
                raise ValueError("object array in audit")
            tag(str((type(item).__name__, ary.dtype.str, ary.shape)))
            digest.update(np.ascontiguousarray(ary))
            counts["tensors"] += 1
            counts["bytes"] += ary.nbytes
        else:
            if isinstance(item, float):
                tag("float")
                digest.update(struct.pack("<d", item))
            elif isinstance(item, (int, str, bytes, bool, type(None))):
                tag(f"{type(item).__name__}:{item!r}")
            else:
                raise TypeError(type(item))
            counts["leaves"] += 1

    emit(value)
    return dict(sha256=digest.hexdigest(), **counts)
