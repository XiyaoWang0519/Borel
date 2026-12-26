"""Frozen multi-step Q controls for the ordinary team GAE estimator."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from train.common.inputs import candidate_slices
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_learner import HistoryLearner


def future_trace(seats: np.ndarray, residual: np.ndarray, lam: float) -> np.ndarray:
    """One chronological round of learner actions. Each team owns its own clock."""
    trace = np.empty(len(seats), np.float64)
    tails = [0., 0.]
    for i in reversed(range(len(seats))):
        team = int(seats[i]) % 2
        trace[i] = tails[team]
        tails[team] = lam * (tails[team] + residual[i])
        tails[1 - team] -= residual[i]
    return trace


def centered(delta: Tensor, probs: Tensor, rows: Tensor, n: int) -> Tensor:
    """The state-only V cancels. Center in double precision even for long lists."""
    p = probs.double()
    mass = p.new_zeros(n).index_add_(0, rows, p)
    mean = p.new_zeros(n).index_add_(0, rows, p * delta.double()) / mass
    return (delta.double() - mean[rows]).to(delta.dtype)


def current_loss(logp: Tensor, chosen: Tensor, probs: Tensor, d: Tensor) -> Tensor:
    """Unclipped score-function control. Only the new policy receives gradients."""
    weighted = logp * d.detach()
    return (weighted[chosen].sum() - (probs.detach() * weighted).sum()) / len(chosen)


@torch.no_grad()
def frozen_values(learner: HistoryLearner, chunk: int = 512) -> np.ndarray:
    """Snapshot the previous update's predictions before any optimizer step.

    Incomplete rounds have never contributed a Q or V target. Save detached
    predictions, so later epochs cannot accidentally read the fitted head.
    """
    buf, critic = learner.buffer, learner.critic
    data = buf.compact()
    completed = np.sort(buf.completed_rows())
    values = np.zeros(len(buf), np.float32)
    data["cv_d"] = np.zeros(len(data["cand"]), np.float32)
    for begin in range(0, len(completed), chunk):
        ids = completed[begin:begin + chunk]
        counts = data["cand_count"][ids]
        src, _ = candidate_slices(data["cand_start"][ids], counts)
        obs, hidden, *seats = upload_arrays(learner._critic_host_arrays(data, ids), learner.device)
        feature = critic.features(obs, hidden, *seats)
        values[ids] = critic.head(feature).flatten().cpu().numpy()
        cand, p, rows = upload_arrays((data["cand"][src], data["cand_probs"][src],
                                       np.repeat(np.arange(len(ids)), counts)), learner.device)
        delta = critic.cv_delta(feature, obs, cand, rows)
        data["cv_d"][src] = centered(delta, p, rows, len(ids)).cpu().numpy()
    if not learner.config.q_cv_alpha_current:
        # Future-only runs need one scalar per row after centering.
        data["cv_chosen"] = data.pop("cv_d")[data["cand_start"] + data["chosen"]]
    return values


def correct(learner: HistoryLearner) -> dict[str, float]:
    """Change only policy advantages. Pool calibration moments across ranks."""
    cfg, buf = learner.config, learner.buffer
    data = buf.compact()
    d = (data["cv_chosen"] if "cv_chosen" in data else
         data["cv_d"][data["cand_start"] + data["chosen"]])
    rounds = {}
    for t in buf.trajectories:
        if t.complete:
            rounds.setdefault((t.env, t.match, t.round), []).extend(t.rows)
    future = np.zeros(len(buf), np.float64)
    for ids in rounds.values():
        ids.sort()
        future[ids] = future_trace(data["seat"][ids], d[ids], cfg.gae_lambda)
    x = future[buf.samples]
    y = buf.advantage[buf.samples].astype(np.float64)
    moments = torch.tensor([len(x), x.sum(), y.sum(), x @ x, x @ y], dtype=torch.float64)
    if learner.collective():
        torch.distributed.all_reduce(moments)
    n, sx, sy, xx, xy = moments.tolist()
    variance = xx - sx * sx / max(n, 1)
    estimate = (float(np.clip((xy - sx * sy / n) / variance, 0, 1)) if variance > 0 else 0.)
    alpha = cfg.q_cv_alpha_future
    if cfg.q_cv_auto_alpha:
        progress = learner.progress
        # Repeated diagnostics within this update must never consume its own fit.
        if progress.get("q_cv_update") != progress["updates"]:
            progress["q_cv_alpha"] = progress.get("q_cv_next_alpha", 0.)
            progress["q_cv_update"] = progress["updates"]
        alpha = progress["q_cv_alpha"]
        if n:
            progress["q_cv_next_alpha"] = estimate
    buf.advantage[buf.samples] = y - alpha * x
    return {"q_cv_alpha": alpha, "q_cv_optimal_alpha": estimate,
            "q_cv_future_rms": (xx / max(n, 1)) ** 0.5}
