"""A frozen public self-play sample for comparing snapshot move distributions.

Sampling has its own generator. Each stratum alternates matches, then the
outer selection alternates strata. Forced moves only fill a shortfall.
"""
from __future__ import annotations

import copy
from itertools import islice
from typing import Any, Iterator, TYPE_CHECKING

import gd
import numpy as np
import torch

from train.common.inputs import DecisionInputs, StreamBatch
from train.config.options import DEFAULT_BEHAVIOR_PROBE_ROWS, DEFAULT_BEHAVIOR_PROBE_SEED, WILD_USAGES

if TYPE_CHECKING:
    from train.history_model import HistoryActor


# v2: a lone wild card or the two wild cards as a pair may be declared at any rank.
HOUSE_ACTION_SET = "full_face_multisets_v2"


def _clone_tensor_cpu(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.detach().to("cpu").contiguous().clone()


def freeze_decision_inputs(inputs: DecisionInputs) -> DecisionInputs:
    """Clone probe inputs to CPU, trim streams, and discard cached layouts."""
    max_prefix = int(inputs.prefix.max().item()) if inputs.decisions else 0
    s = inputs.streams
    streams = StreamBatch(
        tokens=_clone_tensor_cpu(s.tokens[:, :max_prefix]),
        rounds=_clone_tensor_cpu(s.rounds[:, :max_prefix]),
        phases=_clone_tensor_cpu(s.phases[:, :max_prefix]),
        lengths=_clone_tensor_cpu(s.lengths.clamp(max=max_prefix)),
        pos_seat=(_clone_tensor_cpu(s.pos_seat[:, : max_prefix + 1])
                  if s.pos_seat is not None else None),
        pos_round=(_clone_tensor_cpu(s.pos_round[:, : max_prefix + 1])
                   if s.pos_round is not None else None),
    )
    return DecisionInputs(streams=streams, **_probe_rows_on(inputs, _clone_tensor_cpu))


def _probe_rows_on(inputs: DecisionInputs, move) -> dict[str, Any]:
    # Only data needed to reconstruct the probe. Never include learner graphs,
    # match groups, cached activations or target labels.
    return dict(
        match_index=move(inputs.match_index),
        prefix=move(inputs.prefix),
        obs=move(inputs.obs),
        seat=move(inputs.seat),
        cand=move(inputs.cand),
        offsets=move(inputs.offsets),
        candidate_rows=move(inputs.candidate_rows),
        one_decision_per_stream=bool(inputs.one_decision_per_stream),
        match_rank=move(inputs.match_rank),
        match_slots=int(inputs.match_slots),
        round_index=move(inputs.round_index),
    )


def _probe_streams_on(s: StreamBatch, move) -> dict[str, Any]:
    return dict(
        tokens=move(s.tokens), rounds=move(s.rounds), phases=move(s.phases),
        lengths=move(s.lengths), pos_seat=move(s.pos_seat), pos_round=move(s.pos_round),
    )


def decision_inputs_on_device(inputs: DecisionInputs, device: str | torch.device) -> DecisionInputs:
    """Move ``DecisionInputs`` onto ``device`` (non-blocking on CUDA) without cached match groups."""
    target = torch.device(device)
    non_blocking = target.type == "cuda"

    def move(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        return tensor.to(target, non_blocking=non_blocking)

    streams = StreamBatch(**_probe_streams_on(inputs.streams, move))
    return DecisionInputs(streams=streams, **_probe_rows_on(inputs, move))


def serialize_decision_inputs(inputs: DecisionInputs) -> dict[str, Any]:
    """Freeze the same fields that the policy consumes, including optional positions."""
    return {
        "streams": _probe_streams_on(inputs.streams, _clone_tensor_cpu),
        **_probe_rows_on(inputs, _clone_tensor_cpu),
    }


def deserialize_decision_inputs(payload: dict[str, Any]) -> DecisionInputs:
    """Reconstruct ``DecisionInputs`` from a plain serialized dictionary."""
    sd = payload["streams"]
    streams = StreamBatch(
        tokens=_clone_tensor_cpu(sd["tokens"]),
        rounds=_clone_tensor_cpu(sd["rounds"]),
        phases=_clone_tensor_cpu(sd["phases"]),
        lengths=_clone_tensor_cpu(sd["lengths"]),
        pos_seat=_clone_tensor_cpu(sd.get("pos_seat")),
        pos_round=_clone_tensor_cpu(sd.get("pos_round")),
    )
    return DecisionInputs(
        streams=streams,
        match_index=_clone_tensor_cpu(payload["match_index"]),
        prefix=_clone_tensor_cpu(payload["prefix"]),
        obs=_clone_tensor_cpu(payload["obs"]),
        seat=_clone_tensor_cpu(payload["seat"]),
        cand=_clone_tensor_cpu(payload["cand"]),
        offsets=_clone_tensor_cpu(payload["offsets"]),
        candidate_rows=_clone_tensor_cpu(payload.get("candidate_rows")),
        one_decision_per_stream=bool(payload.get("one_decision_per_stream", False)),
        match_rank=_clone_tensor_cpu(payload.get("match_rank")),
        match_slots=int(payload.get("match_slots", 0)),
        round_index=_clone_tensor_cpu(payload.get("round_index")),
    )


def _round_robin(queues: list[list[int]]) -> Iterator[int]:
    """Consume reversed queues once each per pass, keeping their initial order."""
    while queues:
        active = []
        for queue in queues:
            yield queue.pop()
            if queue:
                active.append(queue)
        queues = active


def _interleave_stratum(
    indices: np.ndarray,
    env_arr: np.ndarray,
    match_arr: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    """Shuffle indices within a stratum and interleave distinct ``(env, match)`` keys."""
    if len(indices) == 0:
        return []
    by_match: dict[tuple[int, int], list[int]] = {}
    for idx in indices.tolist():
        key = (int(env_arr[idx]), int(match_arr[idx]))
        by_match.setdefault(key, []).append(idx)
    keys = list(by_match)
    key_order = rng.permutation(len(keys))
    queues: list[list[int]] = []
    for k_idx in key_order.tolist():
        bucket = by_match[keys[k_idx]]
        perm = rng.permutation(len(bucket))
        # Pop from tail in O(1), so reverse the shuffled order.
        queues.append([bucket[i] for i in perm.tolist()][::-1])
    return list(_round_robin(queues))


def _probe_rows(data: dict[str, np.ndarray], target_rows: int, seed: int) -> np.ndarray:
    """Prioritize non-forced decisions in every stage and across rounds."""
    rounds_arr = data["round"]
    counts_arr = data["cand_count"]
    env_arr = data["env"]
    match_arr = data["match"]
    own_cards = data["obs"][:, :108].sum(axis=1, dtype=np.int64)
    is_cross_round = (rounds_arr >= 1).astype(np.int64)
    stage = np.where(own_cards >= 19, 0, np.where(own_cards >= 10, 1, 2))
    stratum_id = is_cross_round * 3 + stage
    non_forced = counts_arr > 1

    sel_rng = np.random.default_rng(int(seed) + 202)
    picked: list[int] = []
    for mask in (non_forced, ~non_forced):
        strata = [
            _interleave_stratum(np.flatnonzero((stratum_id == i) & mask), env_arr, match_arr, sel_rng)
            for i in range(6)
        ]
        queues = [rows[::-1] for rows in strata if rows]
        picked.extend(islice(_round_robin(queues), target_rows - len(picked)))
        if len(picked) == target_rows:
            break
    # Very short probes repeat the sampled rows before restoring trajectory order.
    result = np.asarray(picked, dtype=np.int64)
    if len(result) < target_rows:
        result = np.resize(result, target_rows)
    return np.sort(result)


def build_behavior_probe(
    actor: HistoryActor,
    rows: int = DEFAULT_BEHAVIOR_PROBE_ROWS,
    *,
    seed: int = DEFAULT_BEHAVIOR_PROBE_SEED,
    num_envs: int = 8,
    max_steps: int = 1024,
    device: str | torch.device = "cpu",
    wild_usage: str = "all",
) -> tuple[DecisionInputs, dict[str, Any]]:
    """Build a deterministic, stratified self-play probe for behavior fingerprinting."""
    from train.common.buffer import MatchEventStore, SequenceRolloutBuffer
    from train.history_rollout import HistoryCollector

    target_rows = int(rows)
    if target_rows < 1:
        raise ValueError("behavior probe requires at least 1 row")
    if wild_usage not in WILD_USAGES:
        raise ValueError("wild_usage must be 'all' or 'minimal'")
    probe_device = torch.device(device)
    n_envs = max(2, min(int(num_envs), max(2, target_rows // 4)))
    actions = gd.ActionConfig.full()
    actions.wild_usage = (gd.WildUsage.Minimal if wild_usage == "minimal"
                          else gd.WildUsage.All)
    env = gd.VecEnv(
        num_envs=n_envs,
        num_threads=1,
        seed=int(seed),
        actions=actions,
        log_public_actions=True,
        log_env_limit=n_envs,
    )
    store = MatchEventStore()
    buffer = SequenceRolloutBuffer(obs_dim=actor.config.obs_dim, act_dim=actor.config.act_dim)
    gen = torch.Generator(device=probe_device).manual_seed(int(seed) + 101)
    probe_actor = copy.deepcopy(actor).to(probe_device).requires_grad_(False).train()
    collector = HistoryCollector(env, probe_actor, store, buffer, gen, device=probe_device,
                                 kv_cache=True)

    target_pool = max(target_rows * 4, 64)
    steps_done = 0
    step_limit = max(1, int(max_steps))
    while True:
        chunk_steps = min(64, step_limit - steps_done) if steps_done < step_limit else 64
        collector.collect(chunk_steps)
        steps_done += chunk_steps
        n_buf = len(buffer)
        if n_buf == 0:
            continue
        if steps_done >= step_limit:
            break
        has_cross_round = any(bool(np.any(c["round"] >= 1)) for c in buffer.chunks)
        if n_buf >= target_pool and has_cross_round:
            break

    picked_arr = _probe_rows(buffer.compact(), target_rows, seed)
    inputs, _ = buffer.decision_inputs(picked_arr, store, "cpu")
    frozen = freeze_decision_inputs(inputs)
    cross_round_decisions = (
        int((frozen.round_index >= 1).sum().item())
        if frozen.round_index is not None
        else 0
    )
    meta = {
        "seed": int(seed),
        "decisions": int(frozen.decisions),
        "matches": int(len(frozen.streams.lengths)),
        "cross_round_decisions": cross_round_decisions,
        "non_forced_decisions": int((frozen.counts > 1).sum().item()),
        "wild_usage": str(wild_usage),
        "action_set": HOUSE_ACTION_SET,
    }
    return frozen, meta


@torch.no_grad()
def behavior_fingerprint(actor: HistoryActor, inputs: DecisionInputs) -> np.ndarray:
    """Concatenated candidate probabilities on a fixed probe (float32)."""
    actor_device = next(actor.parameters()).device
    batch = decision_inputs_on_device(inputs, actor_device) if inputs.obs.device != actor_device else inputs
    logp = actor.candidate_log_probs(batch)
    return logp.exp().detach().cpu().numpy().astype(np.float32, copy=False)


def probe_matches(probe: DecisionInputs | None, meta: dict | None,
                  rows: int | None, seed: int | None, wild_usage: str | None) -> bool:
    if probe is None:
        return False
    meta = meta or {}
    return (
        (rows is None or int(probe.decisions) == int(rows))
        and (seed is None or "seed" not in meta or int(meta["seed"]) == int(seed))
        and (wild_usage is None or (
            meta.get("action_set") == HOUSE_ACTION_SET
            and ("wild_usage" not in meta or str(meta["wild_usage"]) == str(wild_usage))))
    )




def usable_probe(
    archive: list[int], behaviors: dict[int, np.ndarray], decisions: int,
    probe: DecisionInputs | None, meta: dict | None, rows: int | None,
    seed: int | None, wild_usage: str | None,
) -> bool:
    """Every retained opponent must have been scored on this same sample."""
    return (
        probe_matches(probe, meta, rows, seed, wild_usage)
        and all(i in behaviors for i in archive)
        and (not archive or decisions == int(probe.decisions))
    )
