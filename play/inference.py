"""Dedicated CPU processes for the public blind table, with one shared game registry."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

from eval.history_policy import HistoryPolicy, load_history_policy
from train.public_history import PublicStream

_policies: list[HistoryPolicy] = []


def _load(paths: list[Path], expected: list[str], ready: Any) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        _policies.extend(load_history_policy(p, tribute_policy="heuristic") for p in paths)
        if [p.policy_id for p in _policies] != expected:
            raise ValueError("Inference weights differ from the recorded lineup")
        ready.wait(timeout=120)
    except BaseException:
        ready.abort()
        raise


def _ready() -> bool:
    return bool(_policies)


def _choose(model: int, stream: PublicStream, seat: int, current_round: int,
            obs: np.ndarray, candidates: np.ndarray) -> int:
    policy = _policies[model]
    inputs = policy.batch_inputs([stream], np.array([0]), np.array([seat]),
                                 obs[None], candidates, np.array([0, len(candidates)]),
                                 round_index=np.array([current_round]))
    return int(policy.act(inputs)[0])


class BlindInference:
    """Keep request handling and model computation in separate interpreters."""

    def __init__(self, policies: list[HistoryPolicy], paths: list[Path], workers: int) -> None:
        self.indices = {p.actor: i for i, p in enumerate(policies)}
        context = multiprocessing.get_context("spawn")
        # Block each initializer until all workers have loaded both actors.
        # Otherwise the first players would pay for lazy process startup.
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=_load,
            initargs=(paths, [p.policy_id for p in policies], context.Barrier(workers)))
        try:
            jobs = [self.pool.submit(_ready) for _ in range(workers)]
            for job in jobs:
                if not job.result(timeout=150):
                    raise RuntimeError("No inference policies loaded")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)

    def select(self, game: Any, policy: HistoryPolicy, actions: Any) -> int:
        state = game.state
        policy.verify_stream(state)
        policy.decisions += 1
        seat = int(state.to_move)
        if len(actions) == 1:
            return 0
        obs = np.asarray(state.observation(seat), dtype=np.float32)
        candidates = np.stack([game.engine.encode_action(a, state, seat) for a in actions])
        # Only this seat's own inputs and public events cross the process boundary.
        return self.pool.submit(_choose, self.indices[policy.actor], policy.stream, seat,
                                int(state.round_index), obs, candidates).result()
