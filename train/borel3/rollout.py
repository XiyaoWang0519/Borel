"""On-policy self-play in complete rounds, with a separate branch sampler."""
from __future__ import annotations

from dataclasses import dataclass, field

import gd
import numpy as np
import torch

from train.borel3 import DEPTHS
from train.borel3.attention import Candidates
from train.borel3.auxiliary import Future, Pair
from train.borel3.batched import RoundView, encode_rounds, prior_rounds
from train.borel3.history import PublicCache
from train.borel3.branch_history import BranchHistory
from train.borel3.critic_teacher import CriticTarget
from train.borel3.model import Borel3Actor, choose
from train.borel3.play import (Continuation, PlayRows, Table, continuation, decision_inputs,
                               depth_choices, play_rows)
from train.borel3.screening import DecisionProfile, classify_decision, screening_key
from train.common.buffer import MatchEventStore, SequenceRolloutBuffer
from train.history_transfers import download_tensors, upload_arrays
from train.rollout_targets import hidden_counts

_BRANCH_BATCH = 32
_GREEDY_TOL = 8 * np.finfo(np.float32).eps


@dataclass
class Rollout:
    buffer: SequenceRolloutBuffer = field(default_factory=SequenceRolloutBuffer)
    store: MatchEventStore = field(default_factory=MatchEventStore)
    depths: list[int] = field(default_factory=list)
    pairs: dict[int, Pair] = field(default_factory=dict)
    eligible: int = 0
    reasoning_rows: int = 0
    critic_targets: dict[int, CriticTarget] = field(default_factory=dict)
    critic_roots: list[tuple[int, dict, np.ndarray]] = field(default_factory=list)


@dataclass
class Root:
    row: int
    env: int
    record: dict
    logits: np.ndarray
    summaries: PublicCache | None
    disagreement: tuple[int, int] | None = None
    profile: DecisionProfile | None = None

    def gap(self) -> float:
        """Top-two gap in this row's already sampled depth, before sampling noise."""
        second, best = np.partition(self.logits, -2)[-2:]
        return float(best) - float(second)


def _prefer_disagreements(engine: gd.Engine, actor: Borel3Actor, roots: list[Root],
                          limit: int, quota: int, rng: np.random.Generator, *,
                          prioritize_close: bool = False,
                          prioritize_endgame: bool = False) -> list[Root]:
    """Keep uniform slots untouched. Screen only the rest of the reservoir."""
    rng.shuffle(roots)
    uniform = max(0, min(limit, len(roots)) - quota)
    selected = roots[:uniform]
    pool = roots[uniform:]
    # Order only the extra probes. A missed quota falls back to the
    # original shuffled order, without favoring ties for ordinary pairs.
    if prioritize_endgame:
        def screen_key(root: Root) -> tuple[int, float]:
            if root.profile is None:
                raise ValueError("endgame screening requires decision profiles")
            return screening_key(root.profile)

        probes = sorted(pool, key=screen_key)[:4 * quota]
    elif prioritize_close:
        probes = sorted(pool, key=Root.gap)[:4 * quota]
    else:
        probes = pool
    for root in probes:
        table = Table.restore(root.record)
        _, a, b = depth_choices(engine, actor, table, 1, 4, summaries=root.summaries)
        if a == b:
            continue
        root.disagreement = (a, b)
        selected.append(root)
        if len(selected) == limit:
            break
    if len(selected) < limit:
        fallback = [r for r in pool if r.disagreement is None]
        selected.extend(fallback[:limit - len(selected)])
    return selected


def pick_actions(logits: np.ndarray, rng: np.random.Generator) -> tuple[int, int, float]:
    """Greedy first, then a draw from the remainder, even if top rounded to 1."""
    if len(logits) < 2:
        raise ValueError("two distinct actions required")
    top = int(logits.argmax())
    weights = logits.astype(np.float64, copy=True)
    weights[top] = -np.inf
    weights = np.exp(weights - weights.max())
    weights /= weights.sum()
    other = int(rng.choice(len(weights), p=weights))
    return top, other, float(weights[other])


def _batched_play(actor: Borel3Actor, host: PlayRows, tables: list[Table], ids: list[int],
                  past: torch.Tensor, depths: list[int], sampler: torch.Generator | None,
                  early_exit: bool = False, *, greedy: bool = False,
                  cache: BranchHistory | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share the base pass across thinking depths. Sample in reference group order."""
    views = [RoundView.current(t.stream, int(s), int(r), t.stream.prefix)
             for t, s, r in zip(tables, host.seat, host.rounds)]
    live = (encode_rounds(actor.history, views, False) if cache is None
            else cache.read(actor.history, views))
    counts = np.diff(host.offsets)
    length = np.array([v.end - v.start + 1 for v in views])
    valid = np.arange(live.size(1)) < length[:, None]
    if past.size(1):
        valid = np.concatenate((np.arange(past.size(1)) < 4 * host.rounds[:, None], valid), 1)
    exits = tuple(dict.fromkeys(depths))
    # Compute all survivor indices on the host. No GPU nonzero or device
    # scalar reads between cycles. Keep the original group and RNG order.
    plan = {}
    if early_exit and len(exits) > 1:
        for k in sorted(exits)[:-1]:
            plan[k + 1] = np.flatnonzero(np.asarray(depths) > k)
    obs, cand, offsets, rows, sampled, prev, visible, *active = upload_arrays(
        (host.obs, host.cand, host.offsets, np.repeat(np.arange(len(tables)), counts),
         np.asarray(depths), 4 * np.asarray(ids) + host.seat, valid, *plan.values()), live.device)
    if past.size(1):
        summaries = past.index_select(0, prev).unsqueeze(2).expand(-1, -1, live.size(2), -1)
        live = torch.cat((summaries, live), 1)
    layout = Candidates.packed(offsets, rows, int(counts.max()))
    survivors = {k: (idx, int(counts[plan[k]].max())) for k, idx in zip(plan, active)}
    out = actor._score(obs, cand, rows, layout, live.unbind(2), visible, exits,
                       sampled=sampled, survivors=survivors)[0]
    if greedy:
        # Greedy continuations must not advance any random stream.
        logits, logp = download_tensors((out.logits, out.log_probs))
        scores = logits
    else:
        # CUDA generators advance per call. Keep one draw per original depth group.
        noise = torch.empty_like(out.logits)
        start = 0
        for k in exits:
            end = start + depths.count(k)
            noise[host.offsets[start]:host.offsets[end]].exponential_(generator=sampler)
            start = end
        logits, logp, scores = download_tensors((out.logits, out.log_probs, out.logits - noise.log()))
    if not np.isfinite(logp).all():
        raise FloatingPointError("non-finite Borel 3 policy")
    picks = np.array([scores[a:b].argmax() for a, b in zip(host.offsets, host.offsets[1:])])
    return picks, logp[host.offsets[:-1] + picks], logits


@torch.no_grad()
def greedy_play(engine: gd.Engine, actor: Borel3Actor, tables: list[Table],
                actions: list[list[gd.Action]], depths: list[int], cache: BranchHistory,
                *, past: torch.Tensor | None = None, ids: list[int] | None = None) -> list[int | None]:
    """Greedy, frozen play at each mover's depth. None requests scalar replay of that line."""
    if not tables or len(tables) != len(actions) or len(tables) != len(depths):
        raise ValueError("one legal list and depth per table required")
    if any(d not in DEPTHS for d in depths):
        raise ValueError("use depth 1, 2 or 4")
    if (past is None) != (ids is None) or (ids is not None and len(ids) != len(tables)):
        raise ValueError("completed rounds require a source table ID per line")
    host = play_rows(engine, tables, actions)
    if past is None:
        if host.rounds.any():
            raise ValueError("missing completed rounds for Borel 3 play")
        past = actor.history.bos.new_empty((0, 0, actor.config.width))
    if ids is None:
        ids = list(range(len(tables)))
    picks, _, logits = _batched_play(actor, host, tables, ids, past, depths, sampler=None,
                                      early_exit=True, greedy=True, cache=cache)
    choices: list[int | None] = []
    for k, lo, hi in zip(picks, host.offsets[:-1], host.offsets[1:], strict=True):
        if hi - lo > 1:
            second, best = np.partition(logits[lo:hi], -2)[-2:]
            if best - second <= _GREEDY_TOL * max(1., abs(best)):
                choices.append(None)
                continue
        choices.append(int(k))
    return choices


@torch.no_grad()
def _batched_continuations(engine: gd.Engine, actor: Borel3Actor, past: torch.Tensor,
                           requests: list[tuple[Root, int, bool]], *, depth: int,
                           plan_branches: bool) -> list[Future]:
    """Share completed rounds by original table and observer, never a live stream."""
    result = []
    for start in range(0, len(requests), _BRANCH_BATCH):
        batch = requests[start:start + _BRANCH_BATCH]
        lines = [Continuation(engine, root.record, action, depth=depth, to_end=full,
                              plan_branches=plan_branches) for root, action, full in batch]
        cache = None
        active = list(range(len(lines)))
        replayed = {}
        while active:
            ready = [(i, legal) for i in active if (legal := lines[i].pending(engine))]
            if not ready:
                break
            tables = [lines[i].table for i, _ in ready]
            if cache is None:
                cache = BranchHistory([t.stream for t in tables])
            ids = [batch[i][0].env for i, _ in ready]
            picks = greedy_play(engine, actor, tables, [actions for _, actions in ready],
                                [depth] * len(ready), cache, past=past, ids=ids)
            active = []
            for (i, actions), pick in zip(ready, picks, strict=True):
                if pick is None:
                    # A close choice can change all later labels. Rebuild this
                    # line from the root to reproduce the scalar cache order.
                    root, action, full = batch[i]
                    replayed[i] = continuation(engine, actor, root.record, action, depth=depth,
                                               to_end=full, plan_branches=plan_branches,
                                               summaries=root.summaries)
                else:
                    lines[i].table.play(engine, actions[pick])
                    active.append(i)
        result.extend(replayed[i] if i in replayed else line.finish(engine)
                      for i, line in enumerate(lines))
    return result


@torch.no_grad()
def collect(engine: gd.Engine, actor: Borel3Actor, tables: list[Table], *, version: int,
            depth: int, sampler: torch.Generator, rng: np.random.Generator,
            branch_rng: np.random.Generator, branch_points: int,
            branch_depth: int, finish_share: float, fast: bool = False,
            early_exit: bool = False, plan_branches: bool = False,
            batch_branches: bool = False, prioritize_close: bool = False,
            prioritize_endgame: bool = False,
            critic_distill_points: int = 0,
            critic_distill_deep_only: bool = False,
            critic_rng: np.random.Generator | None = None) -> Rollout:
    """One complete round per table. Depth zero selects an independent uniform draw."""
    if batch_branches and not fast:
        raise ValueError("batched continuations require fast collection")
    if prioritize_close and not plan_branches:
        raise ValueError("prioritizing close decisions requires planning branches")
    if prioritize_endgame and not plan_branches:
        raise ValueError("prioritizing endgame decisions requires planning branches")
    if critic_distill_points < 0:
        raise ValueError("critic distill points must be nonnegative")
    if critic_distill_points and critic_rng is None:
        raise ValueError("critic distill sampling requires critic_rng")
    result = Rollout()
    critic_eligible = 0
    roots: list[Root] = []
    # One round per table. Probes and continuations can reuse earlier public
    # rounds, never the main trajectory's current round or its inference cache.
    summaries = [PublicCache() if branch_points and t.state.round_index else None for t in tables]
    # Randomize the odd slot so even one pair per update mixes both kinds.
    quota = (branch_points + int(branch_rng.integers(2))) // 2 if plan_branches else 0
    # Draw a larger uniform reservoir for cheap gap ranking. The expensive
    # one- and four-cycle checks still cost at most four probes per slot.
    capacity = branch_points + (
        31 if (prioritize_close or prioritize_endgame) else 3) * quota
    device = actor.history.bos.device
    for i, table in enumerate(tables):
        result.store.streams[i, table.stream.match_id] = table.stream
    if fast:
        views = [RoundView.current(t.stream, s, int(t.state.round_index), t.stream.prefix)
                 for t in tables for s in range(4)]
        past = prior_rounds(actor.history, views)
    active = list(range(len(tables)))
    while active:
        groups: dict[int, list[tuple[int, list[gd.Action]]]] = {}
        for i in active:
            table = tables[i]
            actions = table.pending(engine)
            if not actions:
                settled = engine.end_round(table.state)
                result.buffer.finish_round(i, table.stream.match_id, int(settled.round_index),
                                           settled.seat_return)
                continue
            k = depth or int(rng.choice(DEPTHS))
            groups.setdefault(k, []).append((i, actions))
        active = []
        if fast and groups:
            depths = [k for k, group in groups.items() for _ in group]
            groups = {0: [item for group in groups.values() for item in group]}
        for k, group in groups.items():
            ids = [i for i, _ in group]
            batch = [tables[i] for i in ids]
            legal = [moves for _, moves in group]
            count = len(group)
            if fast:
                host = play_rows(engine, batch, legal)
                picks, logp, logits = _batched_play(actor, host, batch, ids, past, depths,
                                                     sampler, early_exit)
                result.reasoning_rows += sum(depths) if early_exit else count * max(depths)
            else:
                depths = [k] * count
                result.reasoning_rows += count * k
                inputs = decision_inputs(engine, batch, legal, device)
                out = actor(inputs, k, caches=[t.cache for t in batch])
                choices, chosen_logp = choose(out, inputs.offsets, greedy=False, generator=sampler)
                picks, logp = choices.cpu().numpy(), chosen_logp.cpu().numpy()
                logits = out.logits
                host = PlayRows(inputs.obs.cpu().numpy(), inputs.cand.cpu().numpy(),
                                inputs.offsets.cpu().numpy(), inputs.seat.cpu().numpy(),
                                inputs.round_index.cpu().numpy())
            offsets, seats = host.offsets, host.seat
            first = len(result.buffer)
            # The buffer keeps the full flat candidate encodings in
            # engine order and stores the local choice and the *actual* logp.
            result.buffer.add_step(
                keep=np.ones(count, bool), env_id=np.array(ids),
                match_id=np.array([t.stream.match_id for t in batch]),
                round_index=host.rounds, seat=seats,
                phase=np.full(count, int(gd.Phase.Play)), obs=host.obs,
                hidden=np.stack([hidden_counts(t.state, int(seats[j]))
                                 for j, t in enumerate(batch)]),
                cand=host.cand, offsets=offsets, chosen=picks,
                logp=logp, prefix=np.array([t.stream.prefix for t in batch]), version=version)
            result.depths.extend(depths)
            for j, table in enumerate(batch):
                # Uniform reservoir over every decision with a real choice.
                result.eligible += 1
                record = None
                if branch_points:
                    slot = (len(roots) if len(roots) < capacity
                            else int(branch_rng.integers(result.eligible)))
                    if slot < capacity:
                        scores = logits[offsets[j]:offsets[j + 1]]
                        if isinstance(scores, torch.Tensor):
                            scores = scores.cpu().numpy()
                        profile = (classify_decision(table.state, legal[j], scores,
                                                     obs=host.obs[j])
                                   if prioritize_endgame else None)
                        record = table.record()
                        root = Root(first + j, ids[j], record, scores.copy(),
                                    summaries[ids[j]], profile=profile)
                        if slot == len(roots):
                            roots.append(root)
                        else:
                            roots[slot] = root
                if critic_distill_points and (
                        not critic_distill_deep_only or int(depths[j]) == max(DEPTHS)):
                    # Independent reservoir; never consumes the main or branch RNG.
                    critic_eligible += 1
                    slot = (len(result.critic_roots)
                            if len(result.critic_roots) < critic_distill_points
                            else int(critic_rng.integers(critic_eligible)))
                    if slot < critic_distill_points:
                        if record is None:
                            record = table.record()
                        row_logits = logits[offsets[j]:offsets[j + 1]]
                        if isinstance(row_logits, torch.Tensor):
                            row_logits = row_logits.cpu().numpy()
                        entry = (first + j, record, row_logits.copy())
                        if slot == len(result.critic_roots):
                            result.critic_roots.append(entry)
                        else:
                            result.critic_roots[slot] = entry
                table.play(engine, legal[j][int(picks[j])])
            active.extend(ids)

    # Settle both copies under the same post-choice policy. No branch writes
    # to the main buffer or public history, or consumes its random draws.
    if quota:
        roots = _prefer_disagreements(engine, actor, roots, branch_points, quota, branch_rng,
                                      prioritize_close=prioritize_close,
                                      prioritize_endgame=prioritize_endgame)
    selected = []
    for root in roots:
        if root.disagreement is None:
            a, b, probability = pick_actions(root.logits, branch_rng)
        else:
            a, b = root.disagreement
            probability = None
        to_end = bool(branch_rng.random() < finish_share)
        selected.append((root, (a, b), probability, to_end))
    if batch_branches and selected:
        requests = [(root, action, full) for root, actions, _, full in selected for action in actions]
        futures = _batched_continuations(engine, actor, past, requests, depth=branch_depth,
                                         plan_branches=plan_branches)
    for i, (root, actions, probability, to_end) in enumerate(selected):
        if batch_branches:
            left, right = futures[2 * i:2 * i + 2]
        else:
            left, right = (continuation(engine, actor, root.record, action, depth=branch_depth,
                                        to_end=to_end, plan_branches=plan_branches,
                                        summaries=root.summaries)
                           for action in actions)
        result.pairs[root.row] = Pair(actions, probability, (left, right), to_end)
    return result
