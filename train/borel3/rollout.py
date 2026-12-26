"""On-policy self-play in complete rounds, with a separate branch sampler."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field

from time import perf_counter

import gd
import numpy as np
import torch

from train.borel3 import DEPTHS
from train.borel3.attention import Candidates
from train.borel3.auxiliary import Pair
from train.borel3.batched import RoundView, encode_rounds, prior_rounds
from train.borel3.model import Borel3Actor, choose
from train.borel3.play import ENDGAME_CARDS, PlayRows, Table, continuation, decision_inputs, play_rows
from train.common.async_env import lane_count, ordered_banks
from train.common.buffer import MatchEventStore, SequenceRolloutBuffer
from train.history_transfers import download_tensors, upload_arrays
from train.rollout_targets import hidden_counts


@dataclass
class Rollout:
    buffer: SequenceRolloutBuffer = field(default_factory=SequenceRolloutBuffer)
    store: MatchEventStore = field(default_factory=MatchEventStore)
    depths: list[int] = field(default_factory=list)
    pairs: dict[int, Pair] = field(default_factory=dict)
    paired_roots: dict[int, dict] = field(default_factory=dict)
    paired_seconds: float = 0.0
    eligible: int = 0
    reasoning_rows: int = 0


@dataclass
class Root:
    row: int
    record: dict
    logits: np.ndarray
    disagreement: tuple[int, int] | None = None


def _prefer_disagreements(engine: gd.Engine, actor: Borel3Actor, roots: list[Root],
                          limit: int, quota: int, rng: np.random.Generator) -> list[Root]:
    """Keep uniform slots untouched. Screen only the rest of the reservoir."""
    rng.shuffle(roots)
    uniform = max(0, min(limit, len(roots)) - quota)
    selected = roots[:uniform]
    fallback = []
    for root in roots[uniform:]:
        table = Table.restore(root.record)
        legal = engine.legal_actions(table.state)
        inputs = decision_inputs(engine, [table], [legal], actor.history.bos.device)
        exits = actor.exits(inputs, (1, 4))
        a, b = (int(exits[k].logits.argmax()) for k in (1, 4))
        if a == b:
            fallback.append(root)
            continue
        root.disagreement = (a, b)
        selected.append(root)
        if len(selected) == limit:
            break
    return selected + fallback[:limit - len(selected)]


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
                  past: torch.Tensor, depths: list[int], sampler: torch.Generator,
                  early_exit: bool = False, pinned: bool | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share the base pass across thinking depths. Sample in reference group order."""
    views = [RoundView.current(t.stream, int(s), int(r), t.stream.prefix)
             for t, s, r in zip(tables, host.seat, host.rounds)]
    live = encode_rounds(actor.history, views, False)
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
         np.asarray(depths), 4 * np.asarray(ids) + host.seat, valid, *plan.values()), live.device,
        pinned=pinned)
    if past.size(1):
        summaries = past.index_select(0, prev).unsqueeze(2).expand(-1, -1, live.size(2), -1)
        live = torch.cat((summaries, live), 1)
    layout = Candidates.packed(offsets, rows, int(counts.max()))
    survivors = {k: (idx, int(counts[plan[k]].max())) for k, idx in zip(plan, active)}
    out = actor._score(obs, cand, rows, layout, live.unbind(2), visible, exits,
                       sampled=sampled, survivors=survivors)[0]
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
def collect(engine: gd.Engine, actor: Borel3Actor, tables: list[Table], *, version: int,
            depth: int, sampler: torch.Generator, rng: np.random.Generator,
            branch_rng: np.random.Generator, branch_points: int,
            branch_depth: int, finish_share: float, fast: bool = False,
            early_exit: bool = False, plan_branches: bool = False,
            rollout_lanes: int = 1, rollout_async_env: bool = False,
            paired_branch_points: int = 0) -> Rollout:
    """One complete round per table. Depth zero selects an independent uniform draw."""
    result = Rollout()
    roots: list[Root] = []
    # Randomize the odd slot so even one pair per update mixes both kinds.
    quota = (branch_points + int(branch_rng.integers(2))) // 2 if plan_branches else 0
    capacity = branch_points + 3 * quota  # at most four probes per requested disagreement
    device = actor.history.bos.device
    for i, table in enumerate(tables):
        result.store.streams[i, table.stream.match_id] = table.stream
    if fast:
        views = [RoundView.current(t.stream, s, int(t.state.round_index), t.stream.prefix)
                 for t in tables for s in range(4)]
        past = prior_rounds(actor.history, views)
    # Each lane owns disjoint mutable tables. Keep RNG, settlement, branch
    # sampling and writes on this thread. VecEnv would auto-start the next
    # round and lose the checkpoint boundary and serialized branch states.
    lanes = lane_count(len(tables), rollout_lanes, rollout_async_env)

    def prepare(ids: list[int]) -> list:
        return [(i, tables[i].pending(engine)) for i in ids]

    with closing(ordered_banks(len(tables), lanes, prepare)) as banks:
        for active, pending in banks:
            groups: dict[int, list[tuple[int, list[gd.Action]]]] = {}
            for i, actions in pending:
                table = tables[i]
                if not actions:
                    settled = engine.end_round(table.state)
                    result.buffer.finish_round(i, table.stream.match_id, int(settled.round_index),
                                               settled.seat_return)
                    continue
                k = depth or int(rng.choice(DEPTHS))
                groups.setdefault(k, []).append((i, actions))
            active.clear()
            if fast and groups:
                depths = [k for k, group in groups.items() for _ in group]
                groups = {0: [item for group in groups.values() for item in group]}
            for k, group in groups.items():
                ids = [i for i, _ in group]
                batch = [tables[i] for i in ids]
                legal = [moves for _, moves in group]
                count = len(group)
                if len(result.paired_roots) < paired_branch_points:
                    start = perf_counter()
                    for j, table in enumerate(batch):
                        if sum(len(table.state.hand(s)) for s in range(4)) <= ENDGAME_CARDS:
                            result.paired_roots[len(result.buffer) + j] = table.record()
                            if len(result.paired_roots) == paired_branch_points:
                                break
                    result.paired_seconds += perf_counter() - start
                if fast:
                    host = play_rows(engine, batch, legal)
                    picks, logp, logits = _batched_play(actor, host, batch, ids, past, depths,
                                                         sampler, early_exit, True if lanes > 1 else None)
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
                    if branch_points:
                        slot = (len(roots) if len(roots) < capacity
                                else int(branch_rng.integers(result.eligible)))
                        if slot < capacity:
                            scores = logits[offsets[j]:offsets[j + 1]]
                            if isinstance(scores, torch.Tensor):
                                scores = scores.cpu().numpy()
                            root = Root(first + j, table.record(), scores.copy())
                            if slot == len(roots):
                                roots.append(root)
                            else:
                                roots[slot] = root
                    table.play(engine, legal[j][int(picks[j])])
                active.extend(ids)

    # Settle both copies under the same post-choice policy. No branch writes
    # to the main buffer or public history, or consumes its random draws.
    if quota:
        roots = _prefer_disagreements(engine, actor, roots, branch_points, quota, branch_rng)
    for root in roots:
        if root.disagreement is None:
            a, b, probability = pick_actions(root.logits, branch_rng)
        else:
            a, b = root.disagreement
            probability = None
        to_end = bool(branch_rng.random() < finish_share)
        left, right = (continuation(engine, actor, root.record, action, depth=branch_depth,
                                    to_end=to_end, plan_branches=plan_branches)
                       for action in (a, b))
        result.pairs[root.row] = Pair((a, b), probability, (left, right), to_end)
    return result
