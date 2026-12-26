"""Host decisions, grouped by policy in deterministic sampling order.

StepRows also carries privileged targets to storage. Group uploads are an
explicit allowlist. They never include hidden hands, previous choices or
unobserved future events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

from train.common.inputs import PLAY_PHASE, candidate_slices
from train.history_snapshot_layout import LAYOUT_FIELDS, MergedLayout, decoder_extra_arrays, merged_layout
from train.history_transfers import feature_rows
from train.rollout.cache import snapshot_slots
from train.rollout.seats import LEARNER

if TYPE_CHECKING:
    import gd
    import torch

    from train.history_model import HistoryActor
    from train.history_rollout import HistoryCollector
    from train.public_history import PublicStream


@dataclass
class PolicyBatch:
    identity: int
    rows: np.ndarray
    keys: list[tuple[int, int]]
    streams: list[PublicStream]
    one_decision_per_stream: bool
    max_candidates: int


@dataclass
class StepRows:
    """One vector step's pending rows as host arrays (collector-internal)."""

    env_id: np.ndarray
    match_id: np.ndarray
    round_index: np.ndarray
    seat: np.ndarray
    phase: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray
    obs: np.ndarray
    cand: np.ndarray
    hidden: np.ndarray
    choices: np.ndarray  # engine greedy choice, replaced on play rows
    logp: np.ndarray
    prefix: np.ndarray  # public tokens each row may read
    identities: np.ndarray  # policy identity of each row's seat
    acting: np.ndarray | None = None  # learner play rows: stored for PPO
    policy: np.ndarray | None = None  # rows a policy chooses (all identities)
    rule_choice: np.ndarray | None = None  # learned tribute: greedy_choice before replacement
    effective_prefix: np.ndarray | None = None  # length of the compact round context
    top_log_probs: np.ndarray | None = None  # branch points: learner rows' two best [n, 2]
    cand_probs: np.ndarray | None = None  # VRPO: learner rows' full candidate probabilities [sum_k]
    streams: list[PublicStream] | None = None


@dataclass
class StepPlan:
    """Identity groups of one step and their inputs in upload order."""

    groups: list[PolicyBatch] = field(default_factory=list)  # own actor call each
    merged: list[PolicyBatch] = field(default_factory=list)  # one merged snapshot call
    host_fields: list[np.ndarray] = field(default_factory=list)
    layout: MergedLayout | None = None
    merged_actors: list[HistoryActor] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)
    merged_names: tuple[str, ...] = LAYOUT_FIELDS

    def merged_fields(self, uploaded: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Read the suffix in the order decided when packing this step."""
        base = GROUP_FIELDS * len(self.groups)
        return dict(zip(self.merged_names, uploaded[base:], strict=True))


def policy_rows(phase: np.ndarray, counts: np.ndarray, tribute_policy: str) -> np.ndarray:
    """Forced exchanges keep the rule choice and never become training samples."""
    play = phase == PLAY_PHASE
    if tribute_policy == "learned":
        play = play | (counts > 1)
    return play


def read_rows(rollout: HistoryCollector, batch: gd.DecisionBatch) -> StepRows:
    """The pending rows as host arrays, with each row's policy identity and prefix."""
    n = int(batch.rows)
    if not n:
        raise RuntimeError("environment produced no pending decisions")
    offsets = np.asarray(batch.offsets, np.int64)
    # These two binary fields already travel to the actor and replay as
    # bytes. Packing before either gather avoids both FP32 intermediates.
    dtype = np.uint8 if rollout.host_bytes else None
    rows = StepRows(
        env_id=np.asarray(batch.env_id, np.int64),
        match_id=np.asarray(batch.match_id, np.int64),
        round_index=np.asarray(batch.round_index, np.int64),
        seat=np.asarray(batch.seat, np.int64),
        phase=np.asarray(batch.phase, np.int64),
        offsets=offsets,
        counts=offsets[1:] - offsets[:-1],
        obs=np.asarray(batch.obs, dtype=dtype),
        cand=np.asarray(batch.cand, dtype=dtype),
        hidden=np.asarray(batch.hidden_counts),
        choices=np.array(batch.greedy_choice, dtype=np.int32, copy=True),
        logp=np.zeros(n, np.float32),
        prefix=np.zeros(n, np.int64),
        identities=np.zeros(n, np.int64),
    )
    cfg = rollout.actor.config
    if rollout.round_summary:
        rows.effective_prefix = np.empty(n, np.int64)
    rows.streams = []
    for i, (env, match, seat) in enumerate(zip(
            rows.env_id.tolist(), rows.match_id.tolist(), rows.seat.tolist())):
        rows.identities[i] = rollout.assignment(env, match)[seat]
        stream = rollout.store.stream(env, match)
        rows.streams.append(stream)
        rows.prefix[i] = stream.prefix
        if rollout.round_summary:
            rnd = int(rows.round_index[i])
            cached = rollout._round_offset.get(env)
            if (
                cached is None
                or cached[0] is not stream
                or cached[1] != stream.generation
                or cached[2] != rnd
            ):
                start = int(np.searchsorted(stream.rounds, rnd))
                summaries = min(rnd, cfg.max_rounds) * cfg.round_summary_tokens
                cached = rollout._round_offset[env] = (stream, stream.generation, rnd, summaries - start)
            rows.effective_prefix[i] = stream.prefix + cached[3]
    rows.policy = policy_rows(rows.phase, rows.counts, rollout.tribute_policy)
    rows.acting = (rows.identities == LEARNER) & rows.policy
    if rollout.tribute_policy == "learned":
        rows.rule_choice = rows.choices.copy()
    return rows


# One tuple for each non-merged identity, in DecisionInputs order.
GROUP_FIELDS = 8


def group_fields(r: StepRows, group: PolicyBatch, keys: list[tuple[int, int]]) -> tuple[np.ndarray, ...]:
    """Pack all legal candidates and a row-to-stream map for a single identity."""
    rows = group.rows
    unique = group.keys
    if group.one_decision_per_stream:
        # Distinct keys keep first-row order: row i reads stream i.
        match_index = np.arange(len(keys), dtype=np.int64)
    else:
        index = {key: i for i, key in enumerate(unique)}
        match_index = np.asarray([index[k] for k in keys], np.int64)
    counts = r.counts[rows]
    src, local = candidate_slices(r.offsets[rows], counts)
    cand_rows = np.repeat(np.arange(len(rows), dtype=np.int64), counts)
    return (
        match_index,
        r.prefix[rows],
        feature_rows(r.obs, rows),
        r.seat[rows],
        feature_rows(r.cand, src),
        local,
        cand_rows,
        r.round_index[rows],
    )


def plan_step(rollout: HistoryCollector, r: StepRows) -> StepPlan:
    """Policy rows (Play, and multi-candidate exchange rows with learned
    tribute) grouped by policy identity (learner first), their host inputs
    in upload order, and the merged snapshot layout if that path is on."""
    plan = StepPlan()
    play = r.policy
    selected = np.flatnonzero(play)
    identities = r.identities[selected]
    if len(selected) and np.all(identities == identities[0]):
        grouped = [(identities[0], selected)]
    else:
        order = np.argsort(identities, kind="stable")
        starts = np.flatnonzero(np.diff(identities[order])) + 1
        grouped = [(r.identities[rows[0]], rows) for rows in np.split(selected[order], starts)
                   if len(rows)]
    for identity, rows in grouped:
        keys = list(zip(r.env_id[rows].tolist(), r.match_id[rows].tolist()))
        unique = list(dict.fromkeys(keys))
        if r.streams is not None and len(unique) == len(keys):
            streams = [r.streams[i] for i in rows.tolist()]
        else:
            streams = [rollout.store.stream(*k) for k in unique]
        group = PolicyBatch(
            int(identity), rows, unique, streams, len(keys) == len(unique), int(r.counts[rows].max())
        )
        if rollout.round_summary and not group.one_decision_per_stream:
            raise ValueError("round summaries need one decision per match in a vector step")
        if rollout.batch_snapshot_policies and (identity != LEARNER or rollout.joint_learner):
            plan.merged.append(group)
            continue
        plan.groups.append(group)
        plan.host_fields.extend(group_fields(r, group, keys))
    if plan.merged:
        plan.merged_actors, plan.slots = snapshot_slots(rollout, plan.merged)
        plan.layout = merged_layout(
            plan.merged,
            plan.slots,
            r.prefix,
            r.obs,
            r.seat,
            r.cand,
            r.offsets,
            r.counts,
            r.env_id,
            r.match_id,
            padded_candidates=rollout.actor.config.candidate_router_rounds == 0,
            context_prefix=r.effective_prefix,
        )
        plan.host_fields.extend(plan.layout.arrays)
        if rollout.actor.config.private_decoder_layers > 0:
            plan.host_fields.extend(decoder_extra_arrays(
                plan.layout, plan.slots, r.round_index, r.effective_prefix))
            plan.merged_names += ("round_index", "stream_pad")
            if r.effective_prefix is not None:
                plan.merged_names += ("eff_prefix",)
    return plan
