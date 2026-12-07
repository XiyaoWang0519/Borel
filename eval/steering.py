"""A fixed direction added to a history actor's decision state (evaluation only).

A "style" here is the same frozen checkpoint with one change for a whole run:

    decision state  ->  state + alpha * |state| * v        (v a unit vector)

No weight changes. Directions live in ``.npz`` files, one unit vector per name,
so a run on another machine uses exactly the same vectors. ``sample`` draws
directions with the covariance of the model's own decision states in self-play
(directions along which real positions differ); an isotropic random direction
of the same size barely changes play
(docs/reports/latent-style-directions-2026-12-03.md).

    python -m eval.steering sample CHECKPOINT OUT.npz --count 12 [--matches 6] [--seed-base 1]

Nothing in training reads this module.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


def load_direction(path: str | Path, name: str) -> np.ndarray:
    """The unit vector stored under ``name`` (float32)."""
    with np.load(path) as data:
        if name not in data.files:
            raise KeyError(f"{path}: no direction {name!r}; it has {sorted(data.files)}")
        v = np.asarray(data[name], np.float32)
    norm = float(np.linalg.norm(v))
    if v.ndim != 1 or not np.isfinite(v).all() or abs(norm - 1.0) > 1e-4:
        raise ValueError(f"{path}:{name} is not a unit vector (shape {v.shape}, norm {norm})")
    return v


def steer_actor(actor: Any, direction: np.ndarray, alpha: float) -> None:
    """Make ``actor.decision_states`` return the steered state, in place.

    The unsteered state of the latest call stays readable as
    ``actor.unsteered_state`` (the caller scores it to see what the unchanged
    model would have played). Apply to each copy of an actor separately: a deep
    copy of a steered actor keeps calling the original it was copied from.
    """
    import torch

    if getattr(actor, "unsteered_state_fn", None) is not None:
        raise ValueError("this actor is already steered")
    proto = actor.bos
    v = torch.as_tensor(direction, dtype=proto.dtype, device=proto.device)
    if v.shape != (actor.config.state_width,):
        raise ValueError(f"direction has shape {tuple(v.shape)}, "
                         f"the actor's decision state has width {actor.config.state_width}")
    original = actor.decision_states

    def decision_states(encoded, inputs, collect=None, **kwargs):
        # kwargs: ``rank_out`` and any later keyword of HistoryActor.decision_states.
        state = original(encoded, inputs, collect, **kwargs)
        actor.unsteered_state = state
        return state + float(alpha) * state.norm(dim=-1, keepdim=True) * v

    actor.unsteered_state_fn = original
    actor.unsteered_state = None
    actor.decision_states = decision_states


def state_covariance_root(checkpoint: str, matches: int = 6, seed: int = 2026120320,
                          limit: int = 20000) -> tuple[np.ndarray, dict]:
    """Square root of the covariance of the checkpoint's decision states in self-play."""
    import torch
    from eval.arena import play_matches
    from eval.policies import load_policy

    policy = load_policy(checkpoint)
    seen = []
    original = policy.actor.decision_states

    def decision_states(encoded, inputs, collect=None, **kwargs):
        state = original(encoded, inputs, collect, **kwargs)
        seen.append(state.detach().clone())
        return state

    policy.actor.decision_states = decision_states
    play_matches(policy, policy, range(matches), seed)
    x = torch.cat(seen).double()
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:limit]]
    cov = torch.cov((x - x.mean(0)).T)
    evals, evecs = torch.linalg.eigh(cov)
    root = (evecs * evals.clamp(min=0).sqrt()) @ evecs.T
    share = (evals.flip(0) / evals.sum()).cumsum(0)
    info = {"states": len(x), "width": int(x.shape[1]), "mean_norm": float(x.norm(dim=1).mean()),
            "variance_top_8_32_128": [float(share[k]) for k in (7, 31, 127)]}
    return root.float().numpy(), info


def directions_from_root(root: np.ndarray, seeds: list[int]) -> dict[str, np.ndarray]:
    """One covariance-shaped unit vector per seed, named ``s01``, ``s02``, ..."""
    import torch

    out = {}
    for seed in seeds:
        z = torch.randn(root.shape[0], generator=torch.Generator().manual_seed(int(seed)))
        v = torch.as_tensor(root, dtype=torch.float32) @ z
        out[f"s{seed:02d}"] = (v / v.norm()).numpy()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("sample", help="draw covariance-shaped directions for a checkpoint")
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--seed-base", type=int, default=1, help="directions use seeds base..base+count-1")
    p.add_argument("--matches", type=int, default=6, help="self-play matches to collect states from")
    p.add_argument("--root", help="reuse a saved covariance square root (.npz with 'root')")
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise SystemExit(f"Refusing to replace {args.output}")
    if args.root:
        root = np.load(args.root)["root"]
    else:
        root, info = state_covariance_root(args.checkpoint, args.matches)
        print(info)
    directions = directions_from_root(root, list(range(args.seed_base, args.seed_base + args.count)))
    np.savez(args.output, **directions)
    print(f"written {args.output}: {', '.join(directions)}")


if __name__ == "__main__":
    main()
