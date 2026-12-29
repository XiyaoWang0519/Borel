"""Export a ``history_ppo`` checkpoint's actor to the Botzone bot's ``.npz``.

Only the parameters of the policy path are written (no critic, optimizer,
auxiliary or response heads), in FP32 (``--dtype float16`` stores them at half
size), with the architecture and the checkpoint's identity under
``__config__``. Usage::

    python -m eval.botzone.export CHECKPOINT OUT.npz [--compact | --dtype float16]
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


def export(checkpoint: str | Path, out: str | Path, tribute_policy: str | None = None,
           dtype: str = "float32", *, compact: bool = False) -> dict:
    """Write the actor; ``tribute_policy`` overrides the checkpoint's own setting."""
    from eval.history_policy import load_history_policy

    if compact and dtype != "float32":
        raise ValueError("compact storage requires float32 weights")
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
        np.savez(out, __config__=np.array(json.dumps(config)), **weights)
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
    parser.add_argument("--compact", action="store_true",
                        help="Compress FP32 weights losslessly for Botzone storage. Repack the bot too.")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.checkpoint, args.out, args.tribute_policy, args.dtype,
                            compact=args.compact),
                     indent=2))


if __name__ == "__main__":
    main()
