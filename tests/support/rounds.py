"""Synthetic multi-round inputs and labeled response sequences."""
from __future__ import annotations

import random
from types import SimpleNamespace

import gd
import numpy as np
import torch

from eval.history_events import apply_and_observe
from tests.support.history import valid_token
from train.common.buffer import MatchEventStore
from train.history_inference import BatchedHistoryCache
from train.history_model import DecisionInputs, HistoryPolicyConfig, PublicStream, StreamBatch
from train.history_paged_cache import KVPagePool, PagedHistoryCache
from train.public_history import TOKEN_DIM

SMALL = dict(width=32, layers=2, heads=2, action_width=16, fusion_width=16, critic_width=16,
             critic_layers=1, max_rounds=4, private_decoder_layers=2)
PER_ROUND = (9, 14, 7, 11, 8, 10)       # events per round of the synthetic matches


def policy_config(tokens=4, **extra) -> HistoryPolicyConfig:
    return HistoryPolicyConfig(**{**SMALL, "round_summary_tokens": tokens, **extra})


def round_events(rounds: int, salt: int = 0) -> list[tuple[np.ndarray, int, int]]:
    out = []
    for r in range(rounds):
        for i in range(PER_ROUND[r % len(PER_ROUND)]):
            out.append((valid_token((i + r + salt) % 4, 7 + (i * 3 + r + salt) % 90, 27 - i % 28),
                        r, i % 4))
    return out


def build_stream(events, match_id=0, upto=None) -> PublicStream:
    stream = PublicStream(match_id)
    for event in events[:upto]:
        stream.append_token(*event)
    return stream


def round_start(events, r) -> int:
    return sum(1 for e in events if e[1] < r)


def cut(events, r, local) -> int:
    """Stream prefix of a decision of round ``r`` that has seen ``local`` of its events."""
    return round_start(events, r) + local


def decision_inputs(streams, picks, device="cpu", seed=0, **flags) -> DecisionInputs:
    """``picks``: ``(stream index, round, stream prefix)``. A pick's observation, seat and
    candidates depend only on the pick itself, never on its place in the batch."""
    n = len(picks)
    obs, cand = [], []
    for m, r, prefix in picks:
        gen = np.random.default_rng((seed, m, r, prefix))
        obs.append(gen.random(gd.OBS_DIM, dtype=np.float32))
        cand.append(gen.random((3, gd.ACT_DIM), dtype=np.float32))
    return DecisionInputs(
        streams=StreamBatch.from_streams(streams, device),
        match_index=torch.tensor([m for m, _, _ in picks], device=device),
        prefix=torch.tensor([p for _, _, p in picks], device=device),
        obs=torch.tensor(np.stack(obs), device=device),
        seat=torch.tensor([(m + r + p) % 4 for m, r, p in picks], device=device),
        cand=torch.tensor(np.concatenate(cand), device=device),
        offsets=torch.arange(n + 1, device=device) * 3,
        round_index=torch.tensor([r for _, r, _ in picks], device=device), **flags)


def make_caches(actor, kind, device):
    if kind == "batched":
        return BatchedHistoryCache(actor, chunk_size=16)
    layers = actor.config.private_decoder_layers if kind.endswith("decoder-kv") else 0
    pool = KVPagePool.for_actor(actor, page_tokens=8, pages=2, decoder_layers=layers)
    return PagedHistoryCache(actor, pool, chunk_size=16, page_span=kind.startswith("page-span"))


def action(kind=1):
    result = np.zeros(154, np.uint8)
    result[108 + kind] = 1
    return result


def add(stream, seat, kind=1, rnd=0, private_flags=False):
    token = np.zeros(TOKEN_DIM, np.uint8)
    token[seat] = token[158 + 10] = 1
    token[4:158] = action(kind)
    event = SimpleNamespace(seat=seat, cards_left=10, round_index=rnd, phase=0,
                            encoded_action=token[4:158].copy(), forced=private_flags)
    # An event's private engine flag must never affect the public target.
    stream.append(event)


def synthetic(following, complete=True):
    store = MatchEventStore()
    stream = store.stream(0, 0)
    add(stream, 3, 2)                  # past opponent action, not the target
    add(stream, 0, 1)                  # executed candidate at prefix=1
    for event in following:
        add(stream, **event)
    data = {key: np.array([value]) for key, value in
            dict(env=0, match=0, round=0, seat=0, prefix=1, phase=0,
                 traj=0, cand_start=0, chosen=0).items()}
    data['cand'] = np.stack([action(1)])
    buffer = SimpleNamespace(compact=lambda: data,
                             trajectories=[SimpleNamespace(complete=complete)])
    return buffer, store


def play_streams(count: int, steps: int, seed: int) -> list[list]:
    """Public event lists of ``count`` random rounds (``steps`` events at most each)."""
    rng = random.Random(seed)
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    engine.auto_pass = False
    out = []
    for r in range(count):
        state = gd.MatchState()
        engine.new_match(state, seed + r)
        events = []
        while len(events) < steps and int(state.phase) in (int(gd.Phase.Play), int(gd.Phase.Tribute),
                                                         int(gd.Phase.BackTribute)):
            actions = engine.legal_actions(state)
            events.append(apply_and_observe(engine, state, actions[rng.randrange(len(actions))]))
        out.append(events)
    return out
