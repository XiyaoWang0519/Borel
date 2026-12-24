"""Small Borel 2 configuration and three-round cache scenarios."""
from __future__ import annotations

from copy import deepcopy

import gd
import numpy as np
import pytest
import torch

from tests.support.history import make_env
from train.history_config import HistoryPPOConfig
from train.history_model import fresh_player
from train.history_paged_cache import KVPagePool, PagedHistoryCache
from train.history_rollout import _PolicyBatch
from train.history_snapshot_batch import (
    LAYOUT_FIELDS,
    SnapshotHeads,
    decoder_extra_arrays,
    merged_layout,
)
from train.public_history import PublicStream


def config(**changes):
    options = dict(width=32, heads=4, layers=1, private_hidden=32, trunk_hidden=64,
                   private_decoder_layers=2, private_query_slots=4, round_summary_tokens=4,
                   private_rank_layers=1, private_rank_width=16, private_rank_heads=4,
                   candidate_afterstate=True, candidate_rank_readout=True,
                   candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
                   candidate_router_slots=8, grid_layers=2, grid_width=16, critic_rank_layers=1,
                   critic_rank_width=32, critic_rank_heads=4, critic_teaching=True,
                   teaching_warmup_updates=2, aux_heads="next,belief,outcome,lead",
                   aux_coef=0.1, aux_warmup_updates=0, response_mode="auxiliary",
                   response_coef=0.1, num_envs=2, steps_per_update=96, epochs=1,
                   minibatch_matches=2, snapshot_updates=1, seed=11, updates=2)
    return HistoryPPOConfig(**{**options, **changes})


@pytest.fixture(name="match", scope="module")
def grid_match():
    """Actual engine prefixes and legal decisions from multiple rounds of one match."""
    env = make_env(1, seed=27)
    env.reset()
    stream = PublicStream()
    records = []
    seen = set()
    for _ in range(500):
        batch = env.pending()
        for event in env.drain_public_actions():
            stream.append(event)
        round_ = int(batch.round_index[0])
        if int(batch.phase[0]) == int(gd.Phase.Play) and round_ not in seen:
            cand = np.array(batch.cand[:batch.offsets[1]])
            passed = np.flatnonzero(~cand[:, :108].any(axis=1))
            if len(passed) and len(cand) >= 3:
                # Keep a small ragged subset of legal candidates, including pass.
                play = np.flatnonzero(cand[:, :108].any(axis=1))
                cand = cand[np.r_[passed[0], play[:2 + round_]]]
                records.append((round_, stream.prefix, int(batch.seat[0]),
                                np.array(batch.obs[0]), cand))
                seen.add(round_)
                if len(seen) == 3:
                    break
        env.step(np.array(batch.greedy_choice, dtype=np.int32))
    assert [r[0] for r in records] == [0, 1, 2]
    return stream, records


def grid_streams(history, prefixes):
    streams = [PublicStream(i) for i in range(len(prefixes))]
    advance_streams(streams, history, prefixes)
    return streams


def advance_streams(streams, history, prefixes):
    for stream, prefix in zip(streams, prefixes):
        stream.extend_tokens(*(a[stream.prefix:prefix] for a in history.arrays()))


def grid_layout(records, streams, sizes, slots, cfg, device, *, owners=None):
    rounds, prefixes, seats, obs, cand = zip(*records)
    counts = np.array([len(x) for x in cand])
    offsets = np.r_[0, counts.cumsum()]
    groups = []
    env = np.arange(len(records)) if owners is None else np.asarray(owners)
    end = 0
    for slot, count in zip(slots, sizes, strict=True):
        rows = np.arange(end, end + count)
        keys = [(i, i) for i in dict.fromkeys(env[rows])]
        groups.append(_PolicyBatch(slot, rows, keys, [streams[i] for i, _ in keys],
                                   len(keys) == count, int(counts[rows].max())))
        end += count
    effective = np.array([p - np.searchsorted(streams[i].rounds, r)
                          + min(r, cfg.max_rounds) * cfg.round_summary_tokens
                          for i, (r, p) in zip(env, zip(rounds, prefixes))])
    layout = merged_layout(
        groups, slots, np.array(prefixes), np.stack(obs), np.array(seats), np.concatenate(cand),
        offsets, counts, env, env, padded_candidates=False, context_prefix=effective)
    fields = dict(zip(LAYOUT_FIELDS, layout.arrays))
    fields.update(zip(("round_index", "stream_pad", "eff_prefix"),
                      decoder_extra_arrays(layout, slots, np.array(rounds), effective)))
    fields = {k: torch.as_tensor(v, device=device) for k, v in fields.items()}
    return groups, layout, fields


def setup_grid(cfg, slots, device, *, backend=None):
    actors = {slot: fresh_player(cfg, 100 + slot)[0].to(device).eval() for slot in slots}
    first = actors[slots[0]]
    pool = KVPagePool.for_actor(first, decoder_layers=cfg.private_decoder_layers, pages=2)
    heads = SnapshotHeads(encoder=True, device=device)
    stacked = {i: deepcopy(actor).cpu() for i, actor in actors.items()}
    # Interleave live policies with inactive slots, using no extra weight copies.
    for slot in range(max(slots) + 1):
        actor = stacked.get(slot, stacked[slots[0]])
        assert heads.slot(slot, actor) == slot
    heads.retain(slots)
    plain = {s: PagedHistoryCache(a, KVPagePool.for_actor(
        a, decoder_layers=cfg.private_decoder_layers), attention_backend=backend)
        for s, a in actors.items()}
    merged = {s: PagedHistoryCache(a, pool, device=device, attention_backend=backend)
              for s, a in stacked.items()}
    return actors, heads, pool, plain, merged
