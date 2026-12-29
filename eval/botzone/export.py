"""Export a ``history_ppo`` checkpoint's actor to the Botzone bot's ``.npz``.

Only the parameters of the policy path are written (no critic, optimizer,
auxiliary or response heads), in FP32 (``--dtype float16`` stores them at half
size), with the architecture and the checkpoint's identity under
``__config__``. Usage::

    python -m eval.botzone.export CHECKPOINT OUT.npz [--compact | --packed | --dtype float16]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

POLICY_PREFIXES = ("bos", "public.", "round_embedding.", "phase_embedding.", "stream.",
                   "stream_norm.", "private.", "seat.", "q_proj.", "kv_proj.", "out_proj.",
                   "attention_norm.", "feed_forward.", "output_norm.", "action_tower.",
                   "fusion.", "private_decoder.", "query_proj.", "trunk.", "trunk_norm.",
                   "state_norm.", "obs_mask_prob", "candidate_router.", "rank_encoder.",
                   "cand_rank_proj.", "cand_rank_norm.", "cand_rank_gate",
                   "round_summarizer.", "grid.")
WEIGHT_DTYPES = ("float32", "float16")


def policy_weights(state_dict: dict, dtype: str = "float32") -> dict[str, np.ndarray]:
    """The policy path's tensors. ``float16`` stores the weights at half size; the
    NumPy actor widens each to FP32 where it is used (``obs_mask_prob`` stays FP32)."""
    if dtype not in WEIGHT_DTYPES:
        raise ValueError(f"dtype must be one of {WEIGHT_DTYPES}")
    out = {}
    for key, value in state_dict.items():
        if key.startswith(POLICY_PREFIXES):
            array = value.detach().cpu().float().numpy()
            if dtype == "float16" and key != "obs_mask_prob":
                array = array.astype(np.float16)
                if not np.isfinite(array).all():
                    raise ValueError(f"{key} does not fit in float16")
            out[key] = array
    return out


def _byte_planes(a: np.ndarray) -> np.ndarray:
    """Group bytes of like significance for ZIP without rounding FP32 weights."""
    if a.ndim < 2:
        return a
    data = np.ascontiguousarray(a, dtype="<f4").view(np.uint8)
    return data.reshape(-1, 4).T.copy().reshape((4,) + a.shape)


def _pack_fp32(array: np.ndarray) -> np.ndarray:
    """Store two common high bytes per byte, with literal overrides for rare values.

    A structured NPY scalar keeps all fields of a tensor in one ZIP member.
    The low word carries the original shape. The two lookup tables map a
    packed byte to its even and odd high bytes via bytes.translate.
    """
    if array.ndim < 2 or not 8192 <= array.size < 2**32:
        return array
    a = np.ascontiguousarray(array, dtype="<f4")
    lanes = a.view(np.uint8).reshape(-1, 4)
    freq = np.bincount(lanes[:, 3], minlength=256)
    table = np.argsort(freq)[-16:].astype(np.uint8)
    lookup = np.full(256, 16, dtype=np.uint8)
    lookup[table] = np.arange(16)
    index = lookup[lanes[:, 3]]
    rare = np.flatnonzero(index == 16)
    index[rare] = 0
    pairs = index[::2].copy()
    pairs[:a.size // 2] |= index[1::2] << 4
    value = np.empty((), dtype=[
        ("fp32_high", "u1", (2, 256)), ("low", "<u2", a.shape),
        ("mid", "u1", (a.size,)), ("codes", "u1", pairs.shape),
        ("indices", "<u4", rare.shape), ("extra", "u1", rare.shape),
    ])
    if value.nbytes >= array.nbytes:
        return array
    value["fp32_high"] = np.tile(table, 16), np.repeat(table, 16)
    value["low"] = a.view("<u2").reshape(a.shape + (2,))[..., 0]
    value["mid"] = lanes[:, 2]
    value["codes"] = pairs
    value["indices"] = rare
    value["extra"] = lanes[rare, 3]
    return value


def export(checkpoint: str | Path, out: str | Path, tribute_policy: str | None = None,
           dtype: str = "float32", *, compact: bool = False, packed: bool = False) -> dict:
    """Write the actor; ``tribute_policy`` overrides the checkpoint's own setting."""
    from eval.history_policy import load_history_policy

    if compact and packed:
        raise ValueError("compact and packed storage are mutually exclusive")
    if (compact or packed) and dtype != "float32":
        raise ValueError("lossless compression requires float32 weights")
    policy = load_history_policy(checkpoint, device="cpu", tribute_policy=tribute_policy)
    actor = policy.actor
    config = dict(actor.config.__dict__)
    from eval.botzone.numpy_actor import validate_architecture

    validate_architecture(config)
    config.update(checkpoint=Path(checkpoint).name, checkpoint_id=policy.checkpoint_id,
                  heuristic_tribute=policy.heuristic_tribute,
                  tribute_policy=policy.tribute_policy, weight_dtype=dtype)
    weights = policy_weights(actor.state_dict(), dtype)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        arrays = {k: _byte_planes(a) for k, a in weights.items()}
        np.savez_compressed(out, __config__=np.array(json.dumps(config)), **arrays)
    else:
        arrays = {k: _pack_fp32(a) for k, a in weights.items()} if packed else weights
        np.savez(out, __config__=np.array(json.dumps(config)), **arrays)
    return {"out": str(out), "bytes": out.stat().st_size, "tensors": len(weights),
            "parameters": int(sum(v.size for v in weights.values())),
            "checkpoint_id": policy.checkpoint_id, "tribute_policy": policy.tribute_policy,
            "weight_dtype": dtype}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--tribute-policy", choices=("heuristic", "learned"), default=None,
                        help="override the checkpoint's tribute_policy (default: keep it)")
    parser.add_argument("--dtype", choices=WEIGHT_DTYPES, default="float32",
                        help="weight storage; float16 halves the file and the resident "
                             "weights, every product is still FP32")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--compact", action="store_true",
                         help="Compress FP32 weights losslessly for Botzone storage. Repack the bot too.")
    storage.add_argument("--packed", action="store_true",
                         help="Use lossless FP32 high-byte packing for faster reads than --compact. "
                              "Repack the bot too.")
    args = parser.parse_args(argv)
    if (args.compact or args.packed) and args.dtype != "float32":
        parser.error("--compact and --packed require --dtype float32")
    print(json.dumps(export(args.checkpoint, args.out, args.tribute_policy, args.dtype,
                            compact=args.compact, packed=args.packed),
                     indent=2))


if __name__ == "__main__":
    main()
