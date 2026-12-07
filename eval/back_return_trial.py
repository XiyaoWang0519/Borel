"""Frozen sampled-play test of one return decision; see the preregistered report."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import time

import gd
import numpy as np
import torch

from eval.back_return_worlds import ReturnInfo, hidden_worlds, record, roots
from eval.batched import gather
from eval.danlm.batched_arena import SlabHistoryCache, Uploader
from eval.history_policy import HistoryPolicy, load_history_policy
from train.history_model import DecisionInputs
from train.history_rollout import MatchEventStore

PILOT = 20261129091
CONFIRM = 20261129092
CHECKPOINT = 'aacc8a86158ac2e0ecb6bdf10c8cf932af3871b77fc2ee9790c516757fbefeed'


def save(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def sampled_rows(logits: np.ndarray, offsets: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """One inverse-CDF draw per row, with the same uniform in paired branches."""
    if not np.isfinite(logits).all():
        raise FloatingPointError('nonfinite play logits')
    sizes = np.diff(offsets)
    weights = np.exp(logits.astype(np.float64) - np.repeat(np.maximum.reduceat(logits, offsets[:-1]), sizes))
    ends = np.cumsum(weights)
    before = np.r_[0., ends[offsets[1:-1]-1]]
    targets = before + uniform * (ends[offsets[1:]-1] - before)
    return np.minimum(np.searchsorted(ends, targets, side='right'), offsets[1:]-1) - offsets[:-1]


@torch.inference_mode()
def wave(policy: HistoryPolicy, info: ReturnInfo, jobs: Sequence[tuple[gd.DealSpec, int, int]],
         threads: int) -> list[int]:
    """A job contains an original four-hand deal, the face to return and play seed."""
    n = len(jobs)
    if policy.actor.config.round_summary_tokens > 0:
        raise ValueError("the back-return trial reads a round's full stream; round-summary "
                         "actors are not supported")
    env = gd.VecEnv(n, threads, log_public_actions=True, stop_at_round_end=True)
    env.reset([j[0] for j in jobs])
    store = MatchEventStore()
    upload = Uploader(policy.device)
    cache = SlabHistoryCache(policy.actor, n, upload, capacity=128)
    # Shared world/replicate seed, indexed by seat and that seat's decision number.
    uniforms = np.stack([np.random.default_rng(j[2]).random((4, 256)) for j in jobs])
    turns = np.zeros((n, 4), np.int32)
    intervened = np.zeros(n, bool)
    returns = np.full(n, -100, np.int16)
    for step in range(501):
        batch = env.pending()
        store.ingest_batch(env.drain_public_batch())
        for result in env.drain_finished_rounds():
            if returns[result.env_id] != -100:
                raise RuntimeError('duplicate terminal result')
            returns[result.env_id] = result.seat_return[info.seat]
        if not batch.rows:
            break
        ids, seats = np.asarray(batch.env_id), np.asarray(batch.seat)
        phase, off = np.asarray(batch.phase), np.asarray(batch.offsets)
        choices = np.asarray(batch.greedy_choice).copy()
        for row in np.flatnonzero((seats == info.seat) & (phase == int(gd.Phase.BackTribute))):
            slot = ids[row]
            encoded = np.asarray(batch.cand)[off[row]:off[row+1], :54]
            faces = tuple(encoded.argmax(axis=1).tolist())
            if faces != info.cards or faces[choices[row]] != info.greedy or intervened[slot]:
                raise RuntimeError('vector exchange disagrees with audited root')
            choices[row] = faces.index(jobs[slot][1])
            intervened[slot] = True
        rows = np.flatnonzero((phase == int(gd.Phase.Play)) & (np.diff(off) > 1))
        if len(rows):
            slots, acting = ids[rows].astype(np.int64), seats[rows].astype(np.int64)
            if not intervened[slots].all():
                raise RuntimeError('play before target return')
            streams = [store.stream(int(i), 0) for i in slots]
            prefix = np.array([s.prefix for s in streams], np.int64)
            obs, cand, offsets = gather(np.asarray(batch.obs), np.asarray(batch.cand), off, rows)
            slot_t, prefix_t, index_t, seat_t, obs_t, cand_t, off_t, round_t = upload([
                slots, prefix, np.arange(len(rows)), acting, obs, cand, offsets,
                np.asarray(batch.round_index)[rows].astype(np.int64)])
            stream_batch, encoded = cache.encode(slots.tolist(), streams, slot_t, prefix_t)
            inputs = DecisionInputs(streams=stream_batch, match_index=index_t, prefix=prefix_t,
                                    obs=obs_t, cand=cand_t, offsets=off_t, seat=seat_t,
                                    round_index=round_t, one_decision_per_stream=True)
            rank_out = policy.actor.rank_out()
            state = policy.actor.decision_states(encoded, inputs, rank_out=rank_out)
            logits = policy.actor.candidate_logits(state, cand_t, off_t, rows=inputs.rows, obs=obs_t,
                                                   rank_tokens=policy.actor.rank_tokens(rank_out))
            u = uniforms[slots, acting, turns[slots, acting]]
            choices[rows] = sampled_rows(logits.cpu().numpy(), offsets, u)
            turns[slots, acting] += 1
            upload.release()
        env.step(choices)
    if not intervened.all() or not (abs(returns) <= 3).all():
        raise RuntimeError('incomplete branch')
    return returns.tolist()


def evaluate(directory: Path, stage: str, policy: HistoryPolicy, info: ReturnInfo,
             deals: Sequence[gd.DealSpec], cards: list[int], seed: int, batch: int,
             threads: int) -> np.ndarray:
    """Persist every terminal score and the exact hands used before advancing."""
    plan = [dict(hands=d.hands, seed=int(s)) for d, s in zip(deals,
            np.random.default_rng(seed).integers(2**62, size=len(deals)))]
    spec = dict(cards=cards, worlds=plan)
    target = directory / (stage + '-worlds.json')
    if target.exists() and json.loads(target.read_text()) != spec:
        raise RuntimeError('incompatible saved worlds')
    save(target, spec)
    jobs = [(deal, c, w['seed']) for deal, w in zip(deals, plan) for c in cards]
    path = directory / (stage + '-scores.json')
    values = json.loads(path.read_text()) if path.exists() else []
    for i in range(len(values), len(jobs), batch):
        values.extend(wave(policy, info, jobs[i:i+batch], threads))
        save(path, values)
    return np.array(values).reshape(len(deals), len(cards))


def rank(values: np.ndarray, cards: list[int], greedy: int) -> list[int]:
    totals = values.sum(axis=0)
    order = sorted(range(len(cards)), key=lambda i: (-int(totals[i]), cards[i] != greedy, i))
    return [cards[i] for i in order]


def experiment(args: argparse.Namespace, policy: HistoryPolicy,
               entry: tuple[str, int, ReturnInfo, gd.DealSpec]) -> None:
    name, ident, info, real = entry
    directory = args.output / args.split / name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'result.json').exists():
        return
    base = (PILOT if args.split == 'pilot' else CONFIRM) * 100000 + ident * 10
    start = time.monotonic()
    save(directory / 'public.json', dict(deal_index=ident, **record(info)))
    cards = list(info.cards)

    def stage(label: str, count: int, offset: int, candidate: list[int]) -> np.ndarray:
        deals, attempts = hidden_worlds(info, count, base + offset)
        save(directory / (label + '-sampler.json'), dict(attempts=attempts, accepted=count))
        return evaluate(directory, label, policy, info, deals, candidate, base + offset + 1,
                        args.batch, args.engine_threads)

    screen = stage('screen', 48, 0, cards)
    finalists = {}
    for budget, count in [('small', 24), ('large', 48)]:
        finalists[budget] = list(dict.fromkeys(rank(screen[:count], cards, info.greedy)[:2] + [info.greedy]))
    union = [c for c in cards if any(c in f for f in finalists.values())]
    rerank = stage('rerank', 200, 2, union)
    picked = {}
    for budget, count in [('small', 100), ('large', 200)]:
        eligible = [card for card in cards if card in finalists[budget]]
        columns = [union.index(card) for card in eligible]
        picked[budget] = rank(rerank[:count, columns], eligible, info.greedy)[0]
    save(directory / 'selection.json', dict(finalists=finalists, picked=picked))
    # Open the real hidden deal only after both choices are on disk.
    real_cards = list(dict.fromkeys([info.greedy, *picked.values()]))
    if len(real_cards) > 1:
        scores = evaluate(directory, 'real', policy, info, [real] * 32, real_cards,
                          base + 5, args.batch, args.engine_threads)
        deltas = {k: (scores[:, real_cards.index(c)] - scores[:, 0]).tolist() for k, c in picked.items()}
    else:
        deltas = {k: [0] * 32 for k in picked}
    save(directory / 'real-deal.json', dict(hands=real.hands, level=info.level, order=info.order))
    result = dict(name=name, kind=record(info)['kind'], greedy=info.greedy, picked=picked,
                  deltas=deltas, elapsed_seconds=time.monotonic() - start)
    save(directory / 'result.json', result)
    print(name, picked, {k: np.mean(v) for k, v in deltas.items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['pilot', 'confirm'], default='pilot')
    p.add_argument('--root', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--engine-threads', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if min(args.batch, args.threads, args.engine_threads) < 1:
        p.error('batch size and thread counts must be positive')
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    with args.checkpoint.open('rb') as stream:
        identity = hashlib.file_digest(stream, 'sha256').hexdigest()
    if identity != CHECKPOINT:
        raise ValueError('unexpected checkpoint')
    policy = load_history_policy(args.checkpoint, args.device, sample=True)
    candidates = roots(4 if args.split == 'pilot' else 64, PILOT if args.split == 'pilot' else CONFIRM)
    by_name = {entry[0]: entry for entry in candidates}
    if args.root not in by_name:
        p.error(f'unknown root {args.root!r} for {args.split}')
    entry = by_name[args.root]
    if args.smoke:
        _, _, info, real = entry
        start = time.monotonic()
        jobs = [(real, info.greedy, i // 2 + 211) for i in range(args.batch)]
        scores = wave(policy, info, jobs, args.engine_threads)
        if scores[:2 * (len(scores) // 2):2] != scores[1::2]:
            raise RuntimeError('identical deals, choices and paired seeds gave different results')
        print(dict(seconds=time.monotonic() - start, scores=scores), flush=True)
    else:
        split_dir = args.output / args.split
        split_dir.mkdir(parents=True, exist_ok=True)
        with (split_dir / (args.root + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            experiment(args, policy, entry)


if __name__ == '__main__':
    main()
