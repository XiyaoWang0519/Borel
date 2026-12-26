"""Ordered one-step prefetch. Only the owner thread samples or writes replay."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import gd
    import numpy as np


def lane_count(size: int, lanes: int, asynchronous: bool) -> int:
    """An explicit lane count partitions the process total, never multiplies it."""
    if type(lanes) is not int or lanes < 1:
        raise ValueError("rollout_lanes must be a positive integer")
    count = 2 if asynchronous and lanes == 1 else lanes
    if count > 1 and (size < count or size % count or size > 128 * count):
        raise ValueError("rollout lanes need equal groups of 1 to 128 environments")
    return count


def ordered_banks(size: int, count: int, prepare: Callable[[list[int]], list]
                  ) -> Iterator[tuple[list[int], list]]:
    """Yield prepared table lanes. The consumer leaves surviving IDs in each list."""
    width = size // count
    if count == 1:
        active = list(range(size))
        while active:
            yield active, prepare(active)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gd-table") as pool:
        queue = deque()
        for start in range(0, size, width):
            active = list(range(start, start + width))
            queue.append((active, pool.submit(prepare, active)))
        while queue:
            active, future = queue.popleft()
            yield active, future.result()
            if active:
                queue.append((active, pool.submit(prepare, active)))


class _GlobalRow:
    """Only the bank-local environment index changes. All other views are borrowed."""

    def __init__(self, row: Any, offset: int):
        self._row = row
        self.env_id = row.env_id + offset

    def __getattr__(self, name: str) -> Any:
        return getattr(self._row, name)


def _advance(env: gd.VecEnv, offset: int, choices: np.ndarray | None) -> tuple:
    if choices is None:
        env.reset()
    else:
        env.step(choices)
    batch = env.pending()
    events = env.drain_public_batch()
    events["env_id"] += offset
    results = [_GlobalRow(r, offset) for r in env.drain_finished_rounds()]
    return _GlobalRow(batch, offset), events, results


class AsyncVecEnv(AbstractContextManager):
    """One pending batch per bank, visited in fixed cyclic order.

    Consume all views (including row_state) before step. One worker is enough
    for the GIL-holding bindings. Each bank has its own native VecEnv pool.
    """

    def __init__(self, num_envs: int, num_threads: int = 1, *, seed: int = 0,
                 num_banks: int = 2, actions: gd.ActionConfig | None = None):
        import gd

        self.num_banks = lane_count(num_envs, num_banks, False)
        self.num_envs = num_envs
        width = num_envs // num_banks
        self.offsets = range(0, num_envs, width)
        # VecEnv::reset advances the SplitMix root once per environment.
        self.banks = [
            gd.VecEnv(num_envs=width, num_threads=num_threads,
                      seed=(seed + offset * 0x9E3779B97F4A7C15) % (1 << 64),
                      actions=actions if actions is not None else gd.ActionConfig.full(),
                      log_public_actions=True, log_env_limit=width)
            for offset in self.offsets
        ]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gd-bank")
        self.deferred = None
        self.futures = []
        self.frame = None
        self.index = 0

    def reset(self) -> None:
        self.flush()
        self.index = 0
        self.frame = None
        self.futures = [self.pool.submit(_advance, env, offset, None)
                        for env, offset in zip(self.banks, self.offsets)]

    def pending(self) -> Any:
        if not self.futures:
            raise RuntimeError("reset before pending")
        if self.deferred is not None and self.deferred[0] == self.index:
            self.dispatch()
        if self.frame is None:
            try:
                self.frame = list(self.futures[self.index].result())
            except BaseException:
                self.close()
                raise
        return self.frame[0]

    def drain_public_batch(self) -> dict:
        self.pending()
        batch = self.frame[1]
        self.frame[1] = None
        if batch is None:
            return {k: v[:0] for k, v in self.futures[self.index].result()[1].items()}
        return batch

    def drain_finished_rounds(self) -> list:
        self.pending()
        results, self.frame[2] = self.frame[2], []
        return results

    def row_state(self, row: int) -> gd.MatchState:
        if self.frame is None:
            raise RuntimeError("row_state requires pending")
        return self.banks[self.index].row_state(row)

    def dispatch(self) -> None:
        """Launch the previous lane after the next GPU forward has been enqueued."""
        if self.deferred is not None:
            i, choices = self.deferred
            self.futures[i] = self.pool.submit(_advance, self.banks[i], self.offsets[i], choices)
            self.deferred = None

    def step(self, choices: np.ndarray, *, defer: bool = False) -> None:
        if self.frame is None:
            raise RuntimeError("step requires pending")
        self.dispatch()
        self.deferred = self.index, choices.copy()
        self.frame = None
        self.index = (self.index + 1) % self.num_banks
        if not defer:
            self.dispatch()

    def flush(self) -> None:
        """Surface even last-step failures before handing a batch to PPO."""
        self.dispatch()
        try:
            for future in self.futures:
                future.result()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.futures.clear()
        self.deferred = None
        self.banks.clear()
        self.frame = None

    def __exit__(self, *exc: Any) -> None:
        try:
            if exc[0] is None:
                self.flush()
        finally:
            self.close()


def make_env(config: Any, seed: int) -> gd.VecEnv | AsyncVecEnv:
    import gd

    count = lane_count(config.num_envs, config.rollout_lanes, config.rollout_async_env)
    if count > 1:
        return AsyncVecEnv(config.num_envs, config.num_threads, seed=seed,
                           num_banks=count, actions=config.action_config())
    return gd.VecEnv(num_envs=config.num_envs, num_threads=config.num_threads,
                     seed=seed, actions=config.action_config(),
                     log_public_actions=True, log_env_limit=config.num_envs)
