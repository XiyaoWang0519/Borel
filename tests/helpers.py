"""Shared test helpers: device parameters, torch numerics settings, tiny model presets,
and the replay of recorded compiled-agent rounds (V1T and pure DanLM).

Not a test file. Import it as ``tests.helpers``; ``conftest.py`` builds the shared
fixtures (``device``, ``single_thread``, ``deterministic``, ``no_tf32``,
``exact_torch``) from it. Only torch, numpy and the engine load at import time so
that every test file, run alone by path, can use it; training modules load lazily.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from typing import Any, Iterator

import gd
import numpy as np
import pytest
import torch

FIXTURES = Path(__file__).parent / "fixtures"

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


def skip_without(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")


@contextmanager
def torch_mode(*, threads: int | None = None, deterministic: bool = False,
               warn_only: bool = False, tf32: bool | None = None) -> Iterator[None]:
    """Set the torch thread count, deterministic algorithms and TF32; restore all on exit."""
    previous = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    if threads is not None:
        torch.set_num_threads(threads)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    try:
        yield
    finally:
        torch.set_num_threads(previous[0])
        torch.use_deterministic_algorithms(previous[1], warn_only=previous[2])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous[3:]


def assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8),
                       expected.contiguous().view(torch.uint8))


# ---- tiny models ------------------------------------------------------------------------

TINY_DIMS = dict(width=16, layers=1, action_width=16, fusion_width=16, critic_width=16)


def tiny_config(**overrides: Any):
    from train.history_model import HistoryPolicyConfig

    return HistoryPolicyConfig(**(TINY_DIMS | overrides))


def tiny_actor(seed: int = 17, device: str = "cpu", **overrides: Any):
    from train.history_model import fresh_player

    return fresh_player(tiny_config(**overrides), seed)[0].to(device)


def small_trainer(**overrides: Any):
    """A one-update, one-epoch trainer config small enough for CPU tests."""
    from train.history_config import HistoryPPOConfig

    return HistoryPPOConfig(**(dict(width=32, layers=1, heads=4, num_envs=4, steps_per_update=90,
                                    seed=3, updates=1, epochs=1, minibatch_matches=2) | overrides))


# ---- external players -------------------------------------------------------------------

def danlm_arena_or_skip():
    """The lockstep DanLM arena module, or skip when DanLM or its checkpoint is absent."""
    pytest.importorskip("danzero.engine.game")
    from eval.danlm import arena

    if not (arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT).is_file():
        pytest.skip("DanLM checkpoint not present")
    return arena


def recorded_rounds(name: str) -> list[dict]:
    """Rounds recorded from a compiled agent, ``tests/fixtures/<name>``."""
    return json.loads(gzip.open(FIXTURES / name, "rt").read())["rounds"]


def assert_covers_every_tribute_kind(rounds: list[dict]) -> None:
    assert sorted(r["tribute"] for r in rounds) == ["anti", "double", "none", "single"]
    phases = {d["decision"]["phase"] for r in rounds for d in r["steps"] if "decision" in d}
    assert phases == {"play", "give", "back"}


def dense(sparse: list, size: int) -> np.ndarray:
    out = np.zeros(size, np.float32)
    out[sparse[0]] = sparse[1]
    return out


def replay(round_: dict, player):
    """Yield (player decision, recorded decision) along a recorded round."""
    from eval.danlm.plays import action_identity
    from eval.danlm.rounds import deal_from_json
    from eval.history_events import apply_and_observe

    deal = deal_from_json(round_["deal"])
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
    engine.auto_pass = False
    state = gd.MatchState()
    engine.set_deal(state, deal)
    player.begin_round(deal, state)
    player.start_match()
    for step in round_["steps"]:
        if "decision" in step:
            yield player.decide(state), step["decision"]
            continue
        kind, cards, key = step["action"]
        target = (kind, tuple(cards), key)
        action = next(a for a in engine.legal_actions(state) if action_identity(a) == target)
        apply_and_observe(engine, state, action, [player])
    assert state.phase == gd.Phase.RoundEnd
