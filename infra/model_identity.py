"""Stable policy identities shared by training and evaluation."""
import hashlib


def model_digest(state_dict: dict) -> str:
    """Stable identity of all model tensors, independent of checkpoint path."""
    import torch

    digest = hashlib.sha256()
    for key, value in sorted(state_dict.items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
