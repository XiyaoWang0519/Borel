"""NumPy advantage estimation shared by the PPO rollout buffers.

Round-based history training uses the default zero bootstrap. Callers with
truncated trajectories may explicitly provide a final value.
"""
from __future__ import annotations

import numpy as np


def compute_gae(values: np.ndarray, rewards: np.ndarray, dones: np.ndarray,
                gamma: float = 1.0, lam: float = 0.95,
                mask: np.ndarray | None = None,
                last_value: np.ndarray | float | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation along the last axis (time).

    Arrays are `[..., T]`. `dones[t]` marks a terminal step: nothing is
    bootstrapped across it. `mask[t]` false marks padding; padded positions get
    zero advantage and return and do not feed into earlier steps. `last_value`
    bootstraps past the final column (default 0, i.e. treat it as terminal).
    Returns `(advantages, returns)` as float32 with `returns = adv + values`.
    """
    values = np.asarray(values, np.float64)
    rewards = np.asarray(rewards, np.float64)
    dones = np.asarray(dones, bool)
    if not (values.shape == rewards.shape == dones.shape):
        raise ValueError("values, rewards and dones must share a shape")
    valid = np.ones(values.shape, bool) if mask is None else np.asarray(mask, bool)
    if valid.shape != values.shape:
        raise ValueError("mask must match values")
    batch_shape = values.shape[:-1]
    advantages = np.zeros(values.shape, np.float64)
    next_adv = np.zeros(batch_shape, np.float64)
    next_value = np.broadcast_to(
        np.asarray(0.0 if last_value is None else last_value, np.float64),
        batch_shape).copy()
    for t in range(values.shape[-1] - 1, -1, -1):
        live = 1.0 - dones[..., t]
        delta = rewards[..., t] + gamma * next_value * live - values[..., t]
        adv = delta + gamma * lam * live * next_adv
        keep = valid[..., t]
        adv = np.where(keep, adv, 0.0)
        advantages[..., t] = adv
        next_adv = adv
        next_value = np.where(keep, values[..., t], 0.0)
    returns = np.where(valid, advantages + values, 0.0)
    return advantages.astype(np.float32), returns.astype(np.float32)


def compute_gae_simultaneous(values: np.ndarray, rewards: np.ndarray, dones: np.ndarray,
                             steps: np.ndarray, gamma: float = 1.0, lam: float = 0.95,
                             mask: np.ndarray | None = None
                             ) -> tuple[np.ndarray, np.ndarray]:
    """GAE where several consecutive rows may share one time step.

    Arrays are ``[B, T]`` rows in time order; ``steps[b, t]`` is the row's time
    step, non-decreasing along each valid row prefix. Rows with the same step
    are simultaneous decisions (a double tribute or double back-tribute by
    two teammates): each keeps its own value baseline ``V_r`` and bootstraps
    from the same next step, ``delta_r = r_t + gamma * V_next - V_r`` and
    ``A_r = delta_r + gamma * lam * A_next``, with no ``gamma * lam`` between
    the simultaneous rows. A step's reward and ``done`` are those of its rows
    (the terminal reward sits on one of them). An earlier step that bootstraps
    from a simultaneous step reads the mean of its rows' values and
    advantages, so the result does not depend on the rows' order.

    When every row is its own step this is ``compute_gae`` exactly (same
    float64 operations, same float32 results).
    """
    values = np.asarray(values, np.float64)
    rewards = np.asarray(rewards, np.float64)
    dones = np.asarray(dones, bool)
    steps = np.asarray(steps, np.int64)
    if not (values.shape == rewards.shape == dones.shape == steps.shape) or values.ndim != 2:
        raise ValueError("values, rewards, dones and steps must share a [B, T] shape")
    valid = np.ones(values.shape, bool) if mask is None else np.asarray(mask, bool)
    if valid.shape != values.shape:
        raise ValueError("mask must match values")
    batch, length = values.shape
    if not length:
        return compute_gae(values, rewards, dones, gamma, lam, mask=valid)
    lengths = valid.sum(1)
    if not np.array_equal(valid, np.arange(length)[None] < lengths[:, None]):
        raise ValueError("simultaneous GAE needs each trajectory's valid rows first")
    if (steps[:, 0][lengths > 0] != 0).any() or ((np.diff(steps, axis=1) < 0)
                                                 | (np.diff(steps, axis=1) > 1))[valid[:, 1:]].any():
        raise ValueError("time steps must start at 0 and grow by 0 or 1 per row")
    if np.array_equal(np.where(valid, steps, 0), np.where(valid, np.arange(length)[None], 0)):
        return compute_gae(values, rewards, dones, gamma, lam, mask=valid)
    # Collapse each simultaneous step into one column: the mean of its values,
    # the sum of its rewards (one terminal reward at most) and any done.
    count = np.where(lengths > 0, np.where(valid, steps, -1).max(1) + 1, 0)
    width = int(count.max())
    b = np.repeat(np.arange(batch), length).reshape(batch, length)[valid]
    s = steps[valid]
    members = np.zeros((batch, width), np.float64)
    step_value = np.zeros((batch, width), np.float64)
    step_reward = np.zeros((batch, width), np.float64)
    step_done = np.zeros((batch, width), bool)
    np.add.at(members, (b, s), 1.0)
    np.add.at(step_value, (b, s), values[valid])
    np.add.at(step_reward, (b, s), rewards[valid])
    np.logical_or.at(step_done, (b, s), dones[valid])
    step_valid = members > 0
    step_value = np.where(step_valid, step_value / np.maximum(members, 1.0), 0.0)
    step_adv = np.zeros((batch, width), np.float64)
    next_adv = np.zeros(batch, np.float64)
    next_value = np.zeros(batch, np.float64)
    following_value = np.zeros((batch, width), np.float64)
    following_adv = np.zeros((batch, width), np.float64)
    for t in range(width - 1, -1, -1):
        following_value[:, t] = next_value
        following_adv[:, t] = next_adv
        live = 1.0 - step_done[:, t]
        delta = step_reward[:, t] + gamma * next_value * live - step_value[:, t]
        adv = delta + gamma * lam * live * next_adv
        keep = step_valid[:, t]
        adv = np.where(keep, adv, 0.0)
        step_adv[:, t] = adv
        next_adv = adv
        next_value = np.where(keep, step_value[:, t], 0.0)
    # Every row: its own baseline against its step's shared successor.
    live = 1.0 - step_done[b, s]
    delta = step_reward[b, s] + gamma * following_value[b, s] * live - values[valid]
    row_adv = delta + gamma * lam * live * following_adv[b, s]
    advantages = np.zeros(values.shape, np.float64)
    advantages[valid] = row_adv
    returns = np.where(valid, advantages + values, 0.0)
    return advantages.astype(np.float32), returns.astype(np.float32)

