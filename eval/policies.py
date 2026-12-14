"""A small policy interface shared by the arena and scripted probes."""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
from pathlib import Path
import random
from typing import Protocol, Sequence

import gd
import numpy as np

from infra.model_identity import model_digest as model_digest


class Policy(Protocol):
    name: str

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        """Return an index in the supplied legal candidate list."""
        ...


@dataclass
class RandomPolicy:
    name: str = "random"

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        if state.phase != gd.Phase.Play:
            return engine.greedy(state)
        return rng.randrange(len(actions))


@dataclass
class GreedyPolicy:
    name: str = "greedy"

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        return engine.greedy(state)


def _parse_checkpoint_spec(spec: str) -> tuple[str, bool]:
    if spec.startswith("sample="):
        raise ValueError("history policies sample at their own temperature, use sample:<path>")
    return spec.removeprefix("sample:"), spec.startswith("sample:")


def _parse_tribute_prefix(spec: str) -> tuple[str | None, str]:
    """``tribute=<heuristic|learned>:<rest>`` -> (value, rest); (None, spec) otherwise."""
    if not spec.startswith("tribute="):
        return None, spec
    head, sep, rest = spec.partition(":")
    value = head.removeprefix("tribute=")
    if value not in ("heuristic", "learned"):
        raise ValueError("tribute= must be heuristic or learned")
    if not sep or not rest:
        raise ValueError("tribute policy override requires a policy spec")
    return value, rest


def checkpoint_path_from_spec(spec: str) -> Path:
    """Return the checkpoint file path, without tribute or sampling prefixes."""
    _, spec = _parse_tribute_prefix(spec)
    path, _ = _parse_checkpoint_spec(spec)
    return Path(path)


def load_policy(spec: str, device: str = "cpu", margin: float = 0.0,
                tribute_policy: str | None = None) -> Policy:
    """Load random, greedy, a Borel checkpoint or its search wrapper.

    A checkpoint uses greedy play unless prefixed with ``sample:``. A
    ``tribute=<heuristic|learned>:`` prefix overrides its exchange rule.
    """
    if margin != 0:
        raise ValueError("a near-best margin is not supported for history policies")
    prefix, spec = _parse_tribute_prefix(spec)
    if prefix is not None:
        if tribute_policy is not None and tribute_policy != prefix:
            raise ValueError("conflicting tribute policy overrides")
        tribute_policy = prefix
    if tribute_policy not in (None, "heuristic", "learned"):
        raise ValueError("tribute_policy must be heuristic, learned or None")
    if spec in ("random", "greedy") and tribute_policy == "learned":
        raise ValueError(f"{spec} has no learned tribute")
    if spec == "random":
        return RandomPolicy()
    if spec == "greedy":
        return GreedyPolicy()
    if spec.startswith("search:") or spec.startswith("search@"):
        from .search import SearchConfig, SearchPolicy

        # search:<checkpoint>, or search@key=value,...:<checkpoint> with
        # SearchConfig fields, e.g. search@unseen_threshold=30:ckpt.pt.
        head, _, checkpoint_path = spec.partition(":")
        overrides = {}
        if head.startswith("search@"):
            types = {f.name: type(f.default) for f in fields(SearchConfig)}
            for item in head.removeprefix("search@").split(","):
                key, _, value = item.partition("=")
                if key not in types or not value:
                    raise ValueError(f"unknown search setting {item!r}")
                kind = types[key]
                if kind is str:
                    overrides[key] = value
                elif kind is bool and value.lower() in ("true", "false"):
                    overrides[key] = value.lower() == "true"
                else:
                    # Numbers keep the spelling rule existing specs rely on: a
                    # decimal point means float, otherwise int (so 30.0 stays a
                    # float threshold and 0/1 stay ints). Float fields also
                    # take scientific notation.
                    try:
                        overrides[key] = float(value) if "." in value else int(value)
                    except ValueError:
                        if kind is not float:
                            raise
                        overrides[key] = float(value)
                    if not math.isfinite(overrides[key]):
                        raise ValueError(f"search setting {item!r} must be finite")
        if not checkpoint_path:
            raise ValueError("search policy requires a checkpoint path")
        return SearchPolicy(load_policy(checkpoint_path, device, margin, tribute_policy),
                            SearchConfig(**overrides))
    from .history_policy import load_history_policy
    path, sample = _parse_checkpoint_spec(spec)
    return load_history_policy(path, device, sample=sample, tribute_policy=tribute_policy)


def choose_action(policy: Policy, engine: gd.Engine, state: gd.MatchState,
                  rng: random.Random) -> gd.Action:
    actions = engine.legal_actions(state)
    if not actions:
        raise RuntimeError(f"no legal actions in phase {state.phase}")
    index = policy.select(engine, state, actions, rng)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"{policy.name}: action index must be an integer")
    if not 0 <= index < len(actions):
        raise ValueError(f"{policy.name}: action index {index} outside legal set")
    return actions[index]
