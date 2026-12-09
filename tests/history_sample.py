"""Small CPU self-play sample in learner layout, shared by model-option tests.

Moved here from the removed ``eval/private_attention_audit.py`` (December 9, 2026).
"""
from __future__ import annotations

import gd
import numpy as np
import torch
from torch import Tensor

from train.history_aux import round_outcomes
from train.history_model import DecisionInputs, HistoryActor, StreamBatch
from train.history_rollout import HistoryCollector, MatchEventStore, SequenceRolloutBuffer

BATCH_FIELDS = ("tokens", "rounds", "phases", "lengths", "match_index", "prefix", "obs", "seat",
                "cand", "offsets", "chosen", "advantage", "outcome", "round")


def collect_sample(actor: HistoryActor, *, envs: int, steps: int, seed: int, matches: int,
                   minibatch_matches: int, rows_per_match: int) -> list[dict[str, Tensor]]:
    """Self-play on CPU with ``actor`` in all seats; whole-match minibatches.

    Rows of each match are its completed-round decisions, subsampled evenly in
    time to ``rows_per_match`` (0 keeps all) so every round stays represented.
    """
    env = gd.VecEnv(num_envs=envs, num_threads=1, seed=seed, log_public_actions=True,
                    log_env_limit=envs)
    store, buffer = MatchEventStore(), SequenceRolloutBuffer()
    collector = HistoryCollector(env, actor, store, buffer,
                                 torch.Generator().manual_seed(seed), kv_cache=True)
    with torch.no_grad():
        collector.collect(steps)
    buffer.finalize(np.zeros(len(buffer), np.float32))
    groups = buffer.match_groups()
    keys = sorted(groups)[:matches] if matches > 0 else sorted(groups)
    data = buffer.compact()
    batches = []
    for begin in range(0, len(keys), minibatch_matches):
        picked = []
        for key in keys[begin:begin + minibatch_matches]:
            rows = np.sort(groups[key])
            if rows_per_match and len(rows) > rows_per_match:
                rows = rows[np.unique(np.linspace(0, len(rows) - 1, rows_per_match).round()
                                      .astype(np.int64))]
            picked.append(rows)
        rows = np.concatenate(picked)
        extra = {"outcome": round_outcomes(buffer, rows).astype(np.float32),
                 "round": data["round"][rows].astype(np.int64)}
        batch = buffer.training_batch(rows, store, "cpu", fields=("advantage",), extra=extra)
        i = batch.inputs
        values = (i.streams.tokens, i.streams.rounds, i.streams.phases, i.streams.lengths,
                  i.match_index, i.prefix, i.obs, i.seat, i.cand, i.offsets, batch.chosen,
                  batch.fields["advantage"], batch.fields["outcome"], batch.fields["round"])
        batches.append({name: value.clone() for name, value in zip(BATCH_FIELDS, values)})
    return batches


def batch_inputs(batch: dict[str, Tensor]) -> DecisionInputs:
    return DecisionInputs(streams=StreamBatch(batch["tokens"], batch["rounds"], batch["phases"],
                                              batch["lengths"]),
                          match_index=batch["match_index"], prefix=batch["prefix"],
                          obs=batch["obs"], seat=batch["seat"], cand=batch["cand"],
                          offsets=batch["offsets"])
