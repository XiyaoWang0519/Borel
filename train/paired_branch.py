"""On-policy endgame pairs. Only the simulator sees the copied match state."""
from __future__ import annotations

from copy import copy
from time import perf_counter
from typing import Any

import gd
import numpy as np
import torch

from train.history_branch import stream_prefix_record
from train.rerun import RerunBranch, SeatRerunner, seat_specs, stream_from_record


def pair_loss(logp1: torch.Tensor, logp2: torch.Tensor, g1: torch.Tensor,
              g2: torch.Tensor) -> torch.Tensor:
    """Per-root loss. Independent draws cancel cross terms by the score identity."""
    return -0.5 * (logp1 - logp2) * (g1 - g2).detach()


class PairedBranches:
    def __init__(self, trainer: Any) -> None:
        cfg = trainer.config
        self.budget = cfg.paired_branch_points
        self.greedy = cfg.snapshot_greedy
        self.rng = np.random.default_rng([cfg.seed, getattr(trainer, "rank", 0),
                                          trainer.progress["updates"], 0x50414952])
        self.roots: dict[int, RerunBranch] = {}
        self.seconds = 0.0

    def select(self, collector: Any, rows: Any) -> None:
        """First B eligible stopping times. Never evict a root based on later events."""
        if len(self.roots) == self.budget:
            return
        start = perf_counter()
        eligible = rows.acting & (rows.phase == int(gd.Phase.Play)) & (rows.counts >= 2)
        offset = int(gd.OBS_CARDS_LEFT)
        for i in np.flatnonzero(eligible):
            obs = rows.obs[i]
            left = obs[offset:offset + 84].reshape(3, 28).argmax(1).sum()
            if left + obs[int(gd.OBS_OWN_HAND):int(gd.OBS_OWN_HAND) + 108].sum() > 40:
                continue
            env, match = int(rows.env_id[i]), int(rows.match_id[i])
            ids = collector.assignment(env, match)
            specs = seat_specs([str(int(x)) for x in ids],
                               ["greedy" if x and self.greedy else "sample" for x in ids])
            stream = stream_prefix_record(collector.store.stream(env, match), int(rows.prefix[i]))
            row = len(collector.buffer) + int(rows.acting[:i].sum())
            self.roots[row] = RerunBranch(collector.env.row_state(int(i)),
                                          stream_from_record(stream), specs, rng=self.rng)
            if len(self.roots) == self.budget:
                break
        self.seconds += perf_counter() - start

    def settle(self, collector: Any, stats: Any) -> None:
        """Keep main weights frozen through settlement, even at a rollout cut."""
        if not self.roots:
            return
        start = perf_counter()
        pending = [t for t in collector.buffer.trajectories
                   if not t.complete and not self.roots.keys().isdisjoint(t.rows)]
        while any(not t.complete for t in pending):
            collector.step(stats)
        self.seconds += perf_counter() - start

    def backward(self, trainer: Any, stats: dict) -> None:
        """Add once before the first PPO step, at the actual behavior weights."""
        start = perf_counter()
        branches = list(self.roots.values())
        actors = {}
        for key in {s.model for b in branches for s in b.seats}:
            actor = trainer.resolve_rollout_policy(int(key))
            if actor.candidate_router_triton and actor.bos.device.type == "cpu":
                actor = copy(actor)
                actor.candidate_router_triton = False
            actors[key] = actor
        seats = [int(b.state.to_move) for b in branches]
        SeatRerunner(actors, trainer.config.action_config(), prepare=False).run(branches)
        rows = np.array(list(self.roots), np.int64)
        buffer = trainer.buffer
        inputs, first = buffer.decision_inputs(rows, trainer.store, trainer.device)
        logp = trainer.actor.candidate_log_probs(inputs)
        second = inputs.offsets[:-1] + first.new_tensor([b.choices[0] for b in branches])
        g1 = logp.new_tensor([buffer.trajectories[i].reward for i in buffer.compact()["traj"][rows]])
        g2 = logp.new_tensor([b.result[s] for b, s in zip(branches, seats, strict=True)])
        _backward(logp, inputs.offsets[:-1], first, second, g1, g2, self.budget, stats)
        stats["paired_branch_seconds"] = self.seconds + perf_counter() - start


def _backward(logp, base, first, second, g1, g2, budget, stats):
    # A random denominator could depend on the first action via later eligibility.
    loss = pair_loss(logp[first], logp[second], g1, g2).sum() / budget
    loss.backward()
    # Compare the same scalar score projection (first legal logit) across roots.
    with torch.no_grad():
        single = ((first == base).float() - logp[base].exp()) * g1
        paired = 0.5 * ((first == base).float() - (second == base).float()) * (g1 - g2)
        variance = float(single.var(unbiased=False))
        ratio = float(paired.var(unbiased=False)) / variance if variance else None
    stats.update(paired_branch_points=len(first), paired_branch_loss=float(loss.detach()),
                 paired_branch_var_ratio=ratio)


def borel3_backward(trainer: Any, rollout: Any, stats: dict) -> None:
    """Condition on the sampled root depth. Draw future depths just as in self-play."""
    from train.borel3 import DEPTHS
    from train.borel3.model import choose
    from train.borel3.play import Table, decision_inputs

    start = perf_counter()
    cfg, engine = trainer.config, trainer.engine
    rng = np.random.default_rng([cfg.seed, trainer.version, 0x50414952])
    sampler = torch.Generator(device=trainer.device).manual_seed(int(rng.integers(2**63)))
    data = rollout.buffer.compact()
    logs, offsets, first, second, g1, g2 = [], [], [], [], [], []
    offset = 0
    for row, record in rollout.paired_roots.items():
        table = Table.restore(record)
        legal = table.pending(engine)
        inputs = decision_inputs(engine, [table], [legal], trainer.device)
        out = trainer.actor(inputs, rollout.depths[row])
        logs.append(out.log_probs)
        offsets.append(offset)
        first.append(offset + int(data["chosen"][row]))
        with torch.no_grad():
            pick, _ = choose(out, inputs.offsets, greedy=False, generator=sampler)
            action = int(pick.item())
            second.append(offset + action)
            offset += len(legal)
            table.play(engine, legal[action])
            while legal := table.pending(engine):
                depth = cfg.depth or int(rng.choice(DEPTHS))
                inputs = decision_inputs(engine, [table], [legal], trainer.device)
                out = trainer.actor(inputs, depth)
                pick, _ = choose(out, inputs.offsets, greedy=False, generator=sampler)
                table.play(engine, legal[int(pick.item())])
            result = engine.end_round(table.state)
            g2.append(result.seat_return[int(data["seat"][row])])
            g1.append(rollout.buffer.trajectories[data["traj"][row]].reward)
    stats.update(paired_branch_points=0, paired_branch_var_ratio=None)
    if logs:
        tensors = [torch.tensor(x, device=trainer.device) for x in (offsets, first, second, g1, g2)]
        _backward(torch.cat(logs), *tensors, cfg.paired_branch_points, stats)
    stats["paired_branch_seconds"] = rollout.paired_seconds + perf_counter() - start
