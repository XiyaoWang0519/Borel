"""Online 1-ply privileged critic counterfactual supervision for Borel 3.

The privileged critic is a training-only teacher. Each root candidate is
followed through forced single-action moves to the next real decision (never
a forced state) or to the end of the round, so every value is the critic's
estimate from the mover's team perspective. Targets are KL-regularized
distributions over the actor's top-K candidates and supervise only the
actor's move logits.
"""
from __future__ import annotations

from dataclasses import dataclass

import gd
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.rollout_targets import hidden_counts, team_return


@dataclass(frozen=True)
class CriticTarget:
    """Teacher distribution and values over local candidate indices at one root."""

    actions: tuple[int, ...]
    target_probs: tuple[float, ...]
    values: tuple[float, ...]


def _advance_forced(engine: gd.Engine, state: gd.MatchState) -> list[gd.Action]:
    """Advance forced actions and non-Play phases to the next real decision.

    Returns the legal actions of a Play decision with at least two choices,
    or an empty list once the round has ended. ``HistoryCritic`` is never
    queried on a forced single-action state.
    """
    while state.phase != gd.Phase.RoundEnd:
        if state.phase == gd.Phase.MatchEnd:
            raise ValueError("open a new match before requesting a decision")
        legal = engine.legal_actions(state)
        if not legal:
            raise ValueError("state has no legal actions")
        if state.phase != gd.Phase.Play:
            engine.apply(state, legal[engine.greedy(state)])
        elif len(legal) == 1:
            engine.apply(state, legal[0])
        else:
            return legal
    return []


def _module_device(module: nn.Module) -> torch.device:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(module.buffers(), None)
    return buffer.device if buffer is not None else torch.device("cpu")


def _logsumexp(values: np.ndarray) -> float:
    peak = float(values.max())
    return peak + float(np.log(np.exp(values - peak).sum()))


@torch.no_grad()
def evaluate_critic_targets(
    engine: gd.Engine,
    critic: nn.Module,
    roots: list[tuple[int, dict, np.ndarray]],
    *,
    top_k: int = 4,
    beta: float = 5.0,
    batch_size: int = 256,
) -> dict[int, CriticTarget]:
    """Score every root's top-K candidate children and build teacher targets.

    Each root is ``(row_index, table_record, root_logits)``. Terminal children
    use the exact ``team_return``; non-terminal children are advanced past
    forced actions and scored by one batched critic pass, with opponent-to-move
    values negated into the root seat's team perspective.
    """
    if top_k < 2:
        raise ValueError("critic distill top_k must be at least 2")
    if batch_size < 1:
        raise ValueError("critic distill batch_size must be positive")
    if beta < 0:
        raise ValueError("critic distill beta must be nonnegative")
    device = _module_device(critic)

    prepared = []
    queued_obs: list[np.ndarray] = []
    queued_hidden: list[np.ndarray] = []
    for row, record, root_logits in roots:
        state = gd.MatchState.deserialize(record["state"])
        root_seat = int(state.to_move)
        legal = engine.legal_actions(state)
        if len(legal) < 2:
            continue
        if isinstance(root_logits, torch.Tensor):
            root_logits = root_logits.detach().cpu().numpy()
        logits = np.asarray(root_logits, dtype=np.float64)
        if logits.ndim != 1 or len(logits) != len(legal):
            raise ValueError("root logits must match the legal action count")
        if not np.isfinite(logits).all():
            raise ValueError("root logits must be finite")
        candidates = np.argsort(-logits, kind="stable")[:min(top_k, len(legal))]
        values = np.empty(len(candidates), dtype=np.float64)
        pending: list[tuple[int, int, float]] = []
        for position, action in enumerate(candidates):
            child = gd.MatchState.deserialize(record["state"])
            engine.apply(child, legal[int(action)])
            next_legal = _advance_forced(engine, child)
            if child.phase == gd.Phase.RoundEnd:
                values[position] = team_return(
                    engine.end_round(child).seat_return, root_seat)
            else:
                if not next_legal:
                    raise RuntimeError("forced advance did not reach a decision")
                next_seat = int(child.to_move)
                sign = 1.0 if next_seat % 2 == root_seat % 2 else -1.0
                pending.append((position, len(queued_obs), sign))
                queued_obs.append(child.observation(next_seat))
                queued_hidden.append(hidden_counts(child, next_seat))
        prepared.append((row, candidates, logits, values, pending))

    if queued_obs:
        obs_tensor = torch.as_tensor(np.stack(queued_obs), device=device)
        hidden_tensor = torch.as_tensor(np.stack(queued_hidden), device=device)
        scored = []
        for start in range(0, len(queued_obs), batch_size):
            end = min(start + batch_size, len(queued_obs))
            scored.append(critic(obs_tensor[start:end], hidden_tensor[start:end])
                          .detach().reshape(-1).cpu().numpy())
        critic_values = np.concatenate(scored).astype(np.float64)
    else:
        critic_values = np.empty(0, dtype=np.float64)

    targets: dict[int, CriticTarget] = {}
    for row, candidates, logits, values, pending in prepared:
        for position, queued, sign in pending:
            values[position] = critic_values[queued] * sign
        log_pi = logits[candidates] - _logsumexp(logits)
        scores = log_pi + beta * values
        scores = scores - scores.max()
        probs = np.exp(scores)
        probs /= probs.sum()
        targets[row] = CriticTarget(
            actions=tuple(int(a) for a in candidates),
            target_probs=tuple(float(p) for p in probs),
            values=tuple(float(v) for v in values),
        )
    return targets


def critic_distill_loss(exit_logits: Tensor, offsets: Tensor,
                        local_indices: list[int],
                        targets: list[CriticTarget]) -> Tensor:
    """Per-root cross entropy between candidate logits and teacher targets.

    ``offsets`` indexes the chunk's ragged candidate lists; ``local_indices``
    and ``targets`` describe the rows that have a teacher target. All targets
    share one autograd graph through ``exit_logits``.
    """
    if len(local_indices) != len(targets):
        raise ValueError("one critic target per local row required")
    if not targets:
        return exit_logits.new_zeros(0)
    offsets = offsets.to(device=exit_logits.device, dtype=torch.long)
    losses = []
    for row, target in zip(local_indices, targets, strict=True):
        if not target.actions:
            raise ValueError("critic target requires at least one action")
        if (len(target.actions) != len(target.target_probs)
                or len(target.actions) != len(target.values)):
            raise ValueError("critic target fields must align")
        actions = torch.tensor(target.actions, dtype=torch.long,
                               device=exit_logits.device)
        logits = exit_logits[offsets[row] + actions]
        log_q = F.log_softmax(logits, dim=-1)
        probs = torch.tensor(target.target_probs, dtype=exit_logits.dtype,
                             device=exit_logits.device)
        losses.append(-(probs * log_q).sum())
    return torch.stack(losses)
