"""Lossless packing for the small, mixed-dtype history inference transfers."""
import os
from typing import Any, Sequence

import numpy as np
import torch


# Read once so the experiment can switch every existing caller without adding
# an environment lookup to each upload. The default transfer stays synchronous.
_PINNED_CUDA_UPLOAD = os.environ.get("GUANZERO_PINNED_UPLOAD", "0") == "1"


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.contiguous().reshape(-1)
    if flat.stride(0) != 1:
        # Empty/singleton tensors count as contiguous even with stride 0 or 2.
        # A dtype view still requires unit stride; changing it for at most one
        # element addresses the same storage without allocating or copying.
        flat = flat.as_strided(flat.shape, (1,))
    return flat.view(torch.uint8)


# NVIDIA libraries read this variable themselves: "0" disables TF32 Tensor Core
# math in cuBLAS/cuDNN whatever the framework asks for. Any other value is not a
# documented switch, so it can only make the recorded precision ambiguous.
TF32_OVERRIDE_ENV = "NVIDIA_TF32_OVERRIDE"


def _tf32_override() -> str | None:
    raw = os.environ.get(TF32_OVERRIDE_ENV)
    return None if raw is None or not raw.strip() else raw.strip()


def configure_float32_precision(tf32: bool) -> dict[str, Any]:
    """Set this process's FP32 matmul/convolution precision from the explicit flag.

    ``tf32=False`` (the default) is IEEE FP32 everywhere: cuBLAS matmuls,
    cuDNN convolutions and ``torch.get_float32_matmul_precision() == "highest"``.
    ``tf32=True`` lets CUDA matmuls and cuDNN use TF32 Tensor Cores. Triton
    kernels pin their own ``input_precision`` and are not affected. On CPU
    nothing changes numerically either way.

    The environment may never disagree with the flag (fail closed):
    ``NVIDIA_TF32_OVERRIDE=0`` with ``tf32=True`` would silently keep FP32, and
    any other value with ``tf32=False`` would leave the effective precision up
    to the libraries. Returns ``float32_precision_record()`` after setting.
    """
    override = _tf32_override()
    if override is not None:
        if tf32 and override == "0":
            raise RuntimeError(
                f"--tf32 is on but {TF32_OVERRIDE_ENV}=0 forces IEEE FP32 in cuBLAS/cuDNN; "
                f"unset {TF32_OVERRIDE_ENV} (or set it to 1) to use TF32, or drop --tf32")
        if not tf32 and override != "0":
            raise RuntimeError(
                f"{TF32_OVERRIDE_ENV}={override!r} with --tf32 off: the effective FP32 "
                f"precision would not be the recorded one; unset it, set it to 0, or pass --tf32")
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    return float32_precision_record(tf32)


def float32_precision_record(tf32: bool | None = None,
                             device: str | torch.device = "cuda") -> dict[str, Any]:
    """What FP32 math on ``device`` uses now: the settings and their effective result.

    ``effective`` is ``"tf32"`` only for a CUDA device whose cuBLAS matmuls may use
    TF32 (``allow_tf32`` and an environment that does not force it off), else
    ``"ieee"``. ``requested`` is the configured flag (``None``: not configured here).
    """
    override = _tf32_override()
    matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    cudnn = bool(torch.backends.cudnn.allow_tf32)
    cuda = torch.device(device).type == "cuda"
    effective = "tf32" if cuda and matmul and override != "0" else "ieee"
    return dict(requested=None if tf32 is None else bool(tf32), effective=effective,
                tf32_matmul=matmul, tf32_cudnn=cudnn,
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                nvidia_tf32_override=override)


def runtime_settings(device: str | torch.device) -> dict[str, Any]:
    """Report live numerics and the effective default upload setting.

    The upload flag is captured at module import; reading the environment again
    here could report a setting different from the one used by existing callers.
    Explicit ``upload_arrays`` overrides remain local to that individual call.
    """
    precision = float32_precision_record(device=device)
    return dict(pinned_upload=torch.device(device).type == "cuda" and _PINNED_CUDA_UPLOAD,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                tf32_matmul=precision["tf32_matmul"],
                tf32_cudnn=precision["tf32_cudnn"],
                float32_matmul_precision=precision["float32_matmul_precision"],
                nvidia_tf32_override=precision["nvidia_tf32_override"],
                float32_precision=precision["effective"])


def feature_rows(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Own a byte copy of these rows, in order, even if the environment reuses its buffer."""
    if values.dtype == np.uint8:
        return values.take(rows, axis=0)
    return values[rows].astype(np.uint8, copy=False)


def upload_arrays(arrays: Sequence[np.ndarray], device: str | torch.device, *,
                  packed: bool | None = None,
                  pinned: bool | None = None) -> tuple[torch.Tensor, ...]:
    """Upload a group with one copy, keeping each original dtype and shape.

    Every field starts at an eight-byte boundary so PyTorch's dtype views are
    aligned. CPU inference keeps the original zero-copy NumPy tensor views.
    For packed CUDA uploads, ``pinned=True`` stages directly in pinned memory
    and enqueues the copy on the current stream without a host wait. ``None``
    reads the process-start ``GUANZERO_PINNED_UPLOAD=1`` experiment setting.
    Consumers on another CUDA stream must establish the usual stream dependency.
    """
    device = torch.device(device)
    if packed is None:
        packed = device.type == "cuda"
    tensors = tuple(torch.from_numpy(np.asarray(array)) for array in arrays)
    if not packed:
        return tuple(t.to(device) for t in tensors)
    if not tensors:
        return ()
    layout, total = [], 0
    for tensor in tensors:
        start = (total + 7) // 8 * 8
        total = start + tensor.numel() * tensor.element_size()
        layout.append((start, total))
    asynchronous = device.type == "cuda" and (_PINNED_CUDA_UPLOAD if pinned is None else pinned)
    # Each returned field is fully written by copy_; the alignment gaps are unused.
    host = torch.empty(total, dtype=torch.uint8, pin_memory=asynchronous)
    for tensor, (start, end) in zip(tensors, layout):
        host[start:end].copy_(_byte_view(tensor))
    # The local staging tensor is never mutated after enqueue. PyTorch's pinned
    # allocator records the async copy's stream event before recycling storage,
    # so its Python reference can expire here without a custom host-buffer pool.
    uploaded = host.to(device, non_blocking=True) if asynchronous else host.to(device)
    return tuple(uploaded[start:end].view(tensor.dtype).reshape(tensor.shape)
                 for tensor, (start, end) in zip(tensors, layout))


def download_tensors(tensors: Sequence[torch.Tensor], *, packed: bool = True
                     ) -> tuple[np.ndarray, ...]:
    """Copy mixed-dtype results with one device-to-host transfer, bit for bit."""
    if not packed:
        return tuple(t.detach().cpu().numpy() for t in tensors)
    if not tensors:
        return ()
    dtypes = {torch.int64: np.int64, torch.float32: np.float32,
              torch.float64: np.float64, torch.bool: np.bool_}
    pieces = [_byte_view(t.detach()) for t in tensors]
    data = torch.cat(pieces).cpu().numpy()
    result, start = [], 0
    for tensor, piece in zip(tensors, pieces):
        end = start + piece.numel()
        result.append(data[start:end].view(dtypes[tensor.dtype]).reshape(tuple(tensor.shape)))
        start = end
    return tuple(result)
