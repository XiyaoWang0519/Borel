"""Positions and legal candidate lists from the rules engine."""
from __future__ import annotations

import gd
import numpy as np

from eval.history_policy import apply_and_observe, explicit_passes
from tests.support.snapshots import Step


def position(policy, deal):
    engine, state = gd.Engine(), gd.MatchState()
    engine.set_deal(state, deal)
    policy.start_match()
    with explicit_passes(engine, [policy]):
        apply_and_observe(engine, state, engine.legal_actions(state)[engine.greedy(state)],
                          [policy])
        actions = engine.legal_actions(state)
    return state, policy.decision_inputs(engine, state, actions)


def real_step(trainer, selected):
    """Present real buffer rows in the merged snapshot test helper's layout."""
    data = trainer.buffer.compact()
    step = Step.__new__(Step)
    for key, source in (("env_id", "env"), ("match_id", "match"), ("prefix", "prefix"),
                        ("obs", "obs"), ("seat", "seat"), ("counts", "cand_count"),
                        ("round_index", "round")):
        setattr(step, key, data[source][selected])
    step.identities = 1 + step.env_id % 2
    step.streams = {key: trainer.store.stream(*key)
                    for key in zip(step.env_id.tolist(), step.match_id.tolist())}
    step.offsets = np.r_[0, np.cumsum(step.counts)]
    step.cand = np.concatenate([data["cand"][start:start + count]
                                for start, count in zip(data["cand_start"][selected], step.counts)])
    return step
