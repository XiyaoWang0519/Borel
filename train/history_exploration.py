"""Exploration schedule: the entropy bonus weighted per decision (Borel 2 component 5).

Plan: docs/reports/borel2-components-brief-2026-12-16.md, section 8. The owner's
decision: adjust how strongly training rewards trying alternatives, never the
sampling law itself, so the stored ``logp`` still is the probability of the
executed draw and the PPO ratio is unchanged. Off unless ``entropy_floor < 1``.

Per decision ``d`` of a minibatch, from the current policy's own probabilities
(detached; no other seat, no snapshot disagreement)::

    clear(d)  = clamp((top_prob(d) - entropy_clear_low) / (entropy_clear_high - entropy_clear_low), 0, 1)
    stage     = clamp((D - entropy_tighten_start) / (entropy_tighten_end - entropy_tighten_start), 0, 1)
    weight(d) = 1 - (1 - entropy_floor) * stage * clear(d)

``D`` is the lineage's decision count before this update's collection
(``progress["decisions"]``, which counts every process under DDP and is saved
in checkpoints), so a resumed run continues the schedule where it stopped. A hesitant decision (top probability
up to ``entropy_clear_low``) keeps weight 1 at every stage; the weight never
falls below ``entropy_floor > 0``. The actor loss uses
``-entropy * mean(weight * entropy(d))``; with every weight 1 this is the global
``--entropy`` term exactly.

Periodic relaxation (``entropy_relax_period > 0``): updates are cut into
windows of that many updates; in window ``k`` the tables (environments) with
``uniform(seed, rank, k, table) < entropy_relax_share`` keep weight 1. A row's
window is that of the update that collected it (``version``).

Solo tables (``solo_learner_share``): the population puts the current model in
one seat and snapshots in the other three for that share of new tables, when
snapshots exist (``HistoryPopulation.assignment``).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

RELAX_TAG = 0x52454C58      # the relaxation draws' tag ("RELX")


def weighting(config: Any) -> bool:
    """The per-decision entropy weights are on."""
    return float(config.entropy_floor) < 1.0


def stage(config: Any, decisions: int) -> float:
    """Tightening progress in [0, 1] after ``decisions`` decisions (all processes)."""
    start, end = int(config.entropy_tighten_start), int(config.entropy_tighten_end)
    if end <= start:
        return 1.0 if decisions >= start else 0.0
    return float(min(1.0, max(0.0, (decisions - start) / (end - start))))


def relaxed_tables(seed: int, rank: int, window: int, tables: int, share: float) -> np.ndarray:
    """Which of ``tables`` environments keep weight 1 in relaxation ``window``."""
    draws = np.random.default_rng([int(seed), int(rank), int(window), RELAX_TAG]).random(int(tables))
    return draws < float(share)


def relaxed_rows(config: Any, rank: int, env: np.ndarray, version: np.ndarray) -> np.ndarray:
    """Per stored row: its table is relaxed in the window of the update that collected it."""
    env = np.asarray(env, np.int64)
    window = np.asarray(version, np.int64) // int(config.entropy_relax_period)
    out = np.zeros(len(env), bool)
    for k in np.unique(window).tolist():
        flags = relaxed_tables(config.seed, rank, k, config.num_envs, config.entropy_relax_share)
        mask = window == k
        out[mask] = flags[env[mask]]
    return out


def entropy_weights(log_probs: Tensor, rows: Tensor, decisions: int, config: Any,
                    progress: float, relaxed: Tensor | None = None) -> Tensor:
    """``[decisions]`` detached weights from the candidates' log-probabilities."""
    with torch.no_grad():
        top = torch.full((decisions,), float("-inf"), device=log_probs.device,
                         dtype=log_probs.dtype).scatter_reduce(0, rows, log_probs.detach(), "amax")
        top = top.exp()
        low, high = float(config.entropy_clear_low), float(config.entropy_clear_high)
        clear = ((top - low) / (high - low)).clamp(0.0, 1.0)
        weight = 1.0 - (1.0 - float(config.entropy_floor)) * float(progress) * clear
        if relaxed is not None:
            weight = torch.where(relaxed.bool(), torch.ones_like(weight), weight)
    return weight


def weighted_entropy(entropy: Tensor, weight: Tensor) -> dict[str, Tensor]:
    """The entropy term and its diagnostics (``entropy`` itself stays unweighted)."""
    return {"entropy_weighted": (weight * entropy).mean(),
            "entropy_weight_mean": weight.mean().detach(),
            "entropy_tightened_fraction": (weight < 1.0).float().mean().detach()}
