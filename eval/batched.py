"""Evaluation-only VecEnv runner; scalar duplicate/arena remain the reference.

Batching changes stochastic draw order. Fixed seeds and batch configuration
replay, but sampled policies need distributional comparisons with scalar runs.
Deterministic policies retain candidate order/tie breaking (subject to floating
point differences between batch-1 and batch-N inference).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Iterable

import gd
import numpy as np

from .duplicate import DuplicateScore, RoundScore
from .history_events import HistoryStreamStore, needs_history
from .history_policy import HistoryPolicy
from .policies import GreedyPolicy, Policy, RandomPolicy

PLAY = int(gd.Phase.Play)
# Soft limit on the temporary tensors of a wide CPU actor. One legal
# action list always stays together, even if it exceeds this many rows.
_CPU_CANDIDATES = 8192


@dataclass(frozen=True)
class EvalConfig:
    backend: str = "batched"
    batch_size: int = 256  # deals (two slots each), or full matches
    engine_threads: int = 1
    # Full-history actors encode public streams incrementally (the collector's
    # KV cache) instead of recomputing every prefix: equal up to floating point.
    kv_cache: bool = False

    def __post_init__(self):
        if self.backend not in ("batched", "scalar"):
            raise ValueError("backend must be batched or scalar")
        if self.batch_size < 1 or self.engine_threads < 1:
            raise ValueError("eval batch size and engine threads must be positive")

    def metadata(self) -> dict:
        return {"backend": self.backend, "batch_size": self.batch_size,
                "engine_threads": self.engine_threads, "kv_cache": self.kv_cache,
                "sampling_note": "batched random draws differ from scalar; compare distributions"}


def add_eval_arguments(parser) -> None:
    parser.add_argument("--eval-backend", choices=("batched", "scalar"), default="batched")
    parser.add_argument("--eval-batch-size", type=int, default=256,
                        help="maximum duplicate deals or full matches per VecEnv wave")
    parser.add_argument("--engine-threads", type=int, default=1, help="VecEnv threads per worker")


def config_from_args(args) -> EvalConfig:
    return EvalConfig(args.eval_backend, args.eval_batch_size, args.engine_threads)


def gather(obs, cand, offsets, index):
    """Compact selected ragged rows without changing candidate order."""
    from train.common.inputs import candidate_slices

    starts = offsets[index].astype(np.int64)
    sizes = offsets[index + 1].astype(np.int64) - starts
    flat, sub = candidate_slices(starts, sizes)
    return obs[index], cand[flat], sub


def _greedy_history_choices(policy: HistoryPolicy, inputs, encoded, streams) -> np.ndarray:
    """Score the batch normally and replay ambiguous FP32 rows at scalar shape."""
    import torch
    from train.common.inputs import DecisionInputs, StreamBatch
    from train.model import select_actions

    actor = policy.actor
    logits, rows = actor.score_candidates(inputs, encoded)
    if not torch.isfinite(logits).all():
        raise ValueError(f"{policy.name}: policy must produce finite logits")
    choices = select_actions(logits, inputs.offsets)
    chosen = inputs.offsets[:-1] + choices
    best = logits[chosen]
    logits[chosen] = -torch.inf
    second = torch.full_like(best, -torch.inf).scatter_reduce_(0, rows, logits, reduce="amax")
    # This margin only selects rows to replay. Every replay takes the strict
    # argmax of the uncached, single-decision logits used by scalar evaluation.
    margin = 8 * torch.finfo(logits.dtype).eps * best.abs().clamp_min(1.0)
    for index in torch.nonzero(best - second <= margin, as_tuple=True)[0].tolist():
        row = slice(index, index + 1)
        begin, end = inputs.offsets[index:index + 2].tolist()
        scalar = DecisionInputs(
            streams=StreamBatch.from_streams([streams[int(inputs.match_index[index])]], policy.device),
            match_index=torch.zeros_like(inputs.match_index[row]),
            prefix=inputs.prefix[row], obs=inputs.obs[row], seat=inputs.seat[row],
            cand=inputs.cand[begin:end], offsets=inputs.offsets[index:index + 2] - begin,
            round_index=inputs.round_index[row],
        )
        choices[index] = int(policy.act(scalar)[0])
    return choices.cpu().numpy()


class BatchActor:
    def __init__(self, policy: Policy, seed: int, streams: HistoryStreamStore | None = None,
                 kv_cache: bool = False):
        # Exact types avoid silently ignoring a custom subclass's select().
        if type(policy) not in (GreedyPolicy, RandomPolicy, HistoryPolicy):
            raise TypeError(f"unsupported batched policy {type(policy).__name__}; use scalar backend")
        if isinstance(policy, HistoryPolicy) and streams is None:
            raise ValueError("a history policy needs the runner's per-slot stream store")
        self.policy = policy
        self.streams = streams
        self.rng = np.random.default_rng(seed % (1 << 64))
        self.cache = None
        if kv_cache and isinstance(policy, HistoryPolicy):
            from train.history_inference import BatchedHistoryCache
            self.cache = BatchedHistoryCache(policy.actor)
        self.generator = None
        if isinstance(policy, HistoryPolicy):
            import torch
            self.generator = torch.Generator(device=policy.device).manual_seed(seed % (1 << 63))

    def act(self, batch, index):
        policy = self.policy
        out = np.asarray(batch.greedy_choice)[index].copy()
        if isinstance(policy, GreedyPolicy):
            return out
        phases = np.asarray(batch.phase)
        if getattr(policy, "heuristic_tribute", True):
            rows = index[phases[index] == PLAY]
        else:
            # Learned exchanges: a forced one-candidate exchange keeps choice 0
            # without a forward pass, as HistoryPolicy.select does. A double
            # exchange's second row reads a stream without the first's choice:
            # VecEnv holds it until the phase settles.
            counts = np.diff(np.asarray(batch.offsets))[index]
            rows = index[(phases[index] == PLAY) | (counts > 1)]
        if not len(rows):
            return out
        positions = np.searchsorted(index, rows)
        if isinstance(policy, RandomPolicy):
            offsets = np.asarray(batch.offsets)
            out[positions] = self.rng.integers(offsets[rows + 1] - offsets[rows])
            return out
        # The store was fed from drain_public_actions() right after
        # pending(); a slot whose match restarted since its last event
        # shows a newer match_id here and gets a fresh stream.
        env_ids = np.asarray(batch.env_id)[rows]
        self.streams.sync(env_ids, np.asarray(batch.match_id)[rows])
        config = policy.actor.config
        rounds = (np.asarray(batch.round_index)[rows]
                  if config.private_hidden or config.round_summary_tokens else None)
        out[positions] = self.act_history(
            env_ids, np.asarray(batch.seat)[rows], np.asarray(batch.obs), np.asarray(batch.cand),
            np.asarray(batch.offsets), rounds, source_rows=rows)
        return out

    def act_history(self, env_ids: np.ndarray, seats: np.ndarray, obs: np.ndarray,
                    cand: np.ndarray, offsets: np.ndarray, round_index: np.ndarray | None, *,
                    source_rows: np.ndarray | None = None) -> np.ndarray:
        """Score selected decisions. VecEnv keeps obs, cand and offsets in the original batch."""
        def score(start: int, stop: int) -> np.ndarray:
            rows = slice(start, stop)
            if source_rows is not None:
                inputs = gather(obs, cand, offsets, source_rows[rows])
            elif start == 0 and stop == len(env_ids):
                inputs = obs, cand, offsets
            else:
                first = offsets[start]
                inputs = obs[rows], cand[first:offsets[stop]], offsets[start:stop + 1] - first
            rounds = None if round_index is None else round_index[rows]
            return self._history_block(env_ids[rows], seats[rows], *inputs, rounds)

        policy = self.policy
        if (len(cand) <= _CPU_CANDIDATES or len(env_ids) == 1 or policy.sample
                or policy.device.type != "cpu" or not policy.actor.config.private_hidden):
            return score(0, len(env_ids))

        # Find block boundaries before copying candidate features. The source
        # rows can have gaps when other policies share this wave.
        limits = offsets
        if source_rows is not None:
            limits = np.empty(len(env_ids) + 1, dtype=np.int64)
            limits[0] = 0
            np.cumsum(np.diff(offsets)[source_rows], out=limits[1:])
        choices = []
        start = 0
        while start < len(env_ids):
            first = int(limits[start])
            # Even an oversized legal list stays together.
            stop = max(start + 1, int(limits.searchsorted(first + _CPU_CANDIDATES, side="right")) - 1)
            choices.append(score(start, stop))
            start = stop
        return np.concatenate(choices)

    def _history_block(self, env_ids, seats, obs, cand, offsets, round_index):
        policy = self.policy
        streams, match_index = self.streams.select_streams(env_ids)
        encoded = stream_batch = None
        if self.cache is not None:
            unique_envs = np.unique(env_ids)
            keys = [(int(e), s.match_id) for e, s in zip(unique_envs, streams)]
            # Entries of finished matches go; slots not deciding now keep theirs.
            self.cache.prune({(e, s.match_id) for e, s in enumerate(self.streams.streams)})
            extra = {}
            if policy.actor.config.round_summary_tokens:
                env_round = dict(zip(env_ids.tolist(), round_index.tolist()))
                extra["decision_rounds"] = [env_round[int(e)] for e in unique_envs]
            stream_batch, encoded = self.cache.encode(keys, streams, **extra)
        inputs = policy.batch_inputs(streams, match_index, seats, obs, cand, offsets,
                                     stream_batch=stream_batch, round_index=round_index)
        if policy.actor.config.private_hidden and not policy.sample and policy.device.type == "cpu":
            import torch
            with torch.inference_mode():
                return _greedy_history_choices(policy, inputs, encoded, streams)
        return policy.act(inputs, self.generator if policy.sample else None, encoded=encoded)


def _waves(items: Iterable, size: int):
    iterator = iter(items)
    while wave := list(islice(iterator, size)):
        yield wave


def _play(env, seats, seed, *, matches=False, max_rounds=1000, max_decisions=2000, kv_cache=False):
    """Yield (slot, RoundScore, match_winner); ignore restarted/completed slots."""
    policies = []
    assignment = np.empty((len(seats), 4), np.int32)
    for e, lineup in enumerate(seats):
        for seat, policy in enumerate(lineup):
            if not any(policy is p for p in policies):
                policies.append(policy)
            assignment[e, seat] = next(i for i, p in enumerate(policies) if policy is p)
    # One public stream per slot, shared by every history policy in the wave
    # (the events are public; each policy still encodes them with its own weights).
    streams = HistoryStreamStore(env.num_envs) if any(needs_history(p) for p in policies) else None
    actors = [BatchActor(p, seed + i, streams, kv_cache) for i, p in enumerate(policies)]
    done = np.zeros(len(seats), bool)
    decisions = np.zeros(len(seats), np.int64)
    rounds = np.zeros(len(seats), np.int64)
    while not done.all():
        batch = env.pending()
        if streams is not None:
            # Every action applied by step() and every pass the engine
            # resolved inside pending(), in per-slot order, before anyone acts.
            streams.ingest(env.drain_public_actions())
        for result in env.drain_finished_rounds():
            e = result.env_id
            if done[e] or result.match_id != 0:
                continue
            score = RoundScore(tuple(result.order), result.winning_team, result.gain,
                               tuple(result.seat_return), int(decisions[e]))
            decisions[e] = 0
            rounds[e] += 1
            done[e] = not matches or result.match_winner >= 0
            yield e, score, result.match_winner
            if not done[e] and rounds[e] >= max_rounds:
                raise RuntimeError(f"match slot {e} exceeded {max_rounds} rounds")
        if done.all():
            break
        ids, seat = np.asarray(batch.env_id), np.asarray(batch.seat)
        live = ~done[ids]
        if np.any(decisions[ids[live]] >= max_decisions):
            raise RuntimeError(f"round exceeded {max_decisions} decisions")
        choices = np.asarray(batch.greedy_choice).copy()
        owners = assignment[ids, seat]
        for i, actor in enumerate(actors):
            rows = np.flatnonzero(live & (owners == i))
            if len(rows):
                choices[rows] = actor.act(batch, rows)
        decisions[ids[live]] += 1
        env.step(choices)


RoundSeats = tuple[gd.DealSpec, tuple[Policy, Policy, Policy, Policy]]


def play_round_pairs_batch(pairs: Iterable[tuple[RoundSeats, RoundSeats]], rules: gd.RuleConfig,
                           seed: int = 0, config: EvalConfig = EvalConfig(),
                           max_decisions: int = 2000) -> list[DuplicateScore]:
    """Play two independent legs per pair. Results keep the actual seat numbers."""
    if max_decisions < 1:
        raise ValueError("max_decisions must be positive")
    scores = []
    for wave in _waves(pairs, config.batch_size):
        deals, seats = zip(*(leg for a, b in wave for leg in (a, b)))
        if any(len(lineup) != 4 for lineup in seats):
            raise ValueError("one policy per seat required")
        # Scripted policies use choices and offsets, so the engine can skip features.
        history = any(needs_history(p) for lineup in seats for p in lineup)
        env = gd.VecEnv(len(deals), config.engine_threads, seed % (1 << 64), rules=rules,
                        encode=history, log_public_actions=history)
        env.reset(deals)
        results = [None] * len(seats)
        for e, score, _ in _play(env, seats, seed + len(scores), max_decisions=max_decisions,
                                 kv_cache=config.kv_cache):
            results[e] = score
        scores.extend(DuplicateScore(results[i], results[i + 1]) for i in range(0, len(results), 2))
    return scores


def play_duplicate_batch(deals: Iterable[gd.DealSpec], team: tuple[Policy, Policy],
                         opponents: tuple[Policy, Policy], seed: int = 0,
                         config: EvalConfig = EvalConfig(), max_decisions: int = 2000) -> list[DuplicateScore]:
    first = (team[0], opponents[0], team[1], opponents[1])
    swapped = (opponents[0], team[0], opponents[1], team[1])
    pairs = (((deal, first), (deal, swapped)) for deal in deals)
    return play_round_pairs_batch(pairs, gd.RuleConfig.house(), seed, config, max_decisions)


def play_matches_batch(agent: Policy, opponent: Policy, indices: Iterable[int], seed: int = 0,
                       max_rounds: int = 1000, config: EvalConfig = EvalConfig()) -> dict:
    from .arena import MATCH_COUNTERS
    if max_rounds < 1:
        raise ValueError("match round bound must be positive")
    totals = dict.fromkeys(MATCH_COUNTERS, 0)
    totals["records"] = []
    # Keep observation/action encoding when either side runs a network.
    history = needs_history(agent) or needs_history(opponent)
    for wave in _waves(indices, config.batch_size):
        env = gd.VecEnv(len(wave), config.engine_threads, seed % (1 << 64), encode=history,
                        log_public_actions=history)
        env.reset(match_seeds=[seed + m for m in wave])
        seats = [(agent, opponent, agent, opponent) if m % 2 == 0 else
                 (opponent, agent, opponent, agent) for m in wave]
        rounds = [0] * len(wave)
        records = [None] * len(wave)
        for e, score, winner in _play(env, seats, seed + wave[0], matches=True, max_rounds=max_rounds,
                                      kv_cache=config.kv_cache):
            team = wave[e] % 2
            rounds[e] += 1
            totals["rounds"] += 1
            totals["bankers"] += score.winning_team == team
            totals["double_wins"] += score.double_win(team)
            totals["opponent_doubles"] += score.double_win(1 - team)
            totals["awarded"] += score.gain if score.winning_team == team else 0
            totals["net"] += score.net_gain(team)
            if winner >= 0:
                won = winner == team
                totals["matches"] += 1
                totals["wins"] += won
                records[e] = {"seed": seed + wave[e], "agent_team": team, "winner": winner,
                              "agent_won": won, "rounds": rounds[e]}
        totals["records"].extend(records)
    return totals


def play_match_slots_batch(agent: Policy, opponent: Policy, slots: Iterable[tuple[int, int]],
                           max_rounds: int = 1000, config: EvalConfig = EvalConfig()) -> list[dict]:
    """One full match per ``(engine_seed, agent_team)`` slot, batched across slots.

    Each returned dict equals ``play_matches(agent, opponent, [team], seed=engine_seed - team)``
    for a deterministic pair of policies: the same engine seed and team, so pairs that
    replay one seed with swapped teams batch into a single wave.
    """
    from .arena import MATCH_COUNTERS
    if max_rounds < 1:
        raise ValueError("match round bound must be positive")
    history = needs_history(agent) or needs_history(opponent)
    out = []
    for wave in _waves(slots, config.batch_size):
        env = gd.VecEnv(len(wave), config.engine_threads, wave[0][0] % (1 << 64), encode=history,
                        log_public_actions=history)
        env.reset(match_seeds=[engine_seed for engine_seed, _ in wave])
        seats = [(agent, opponent, agent, opponent) if team == 0 else
                 (opponent, agent, opponent, agent) for _, team in wave]
        totals = [dict(dict.fromkeys(MATCH_COUNTERS, 0), records=[]) for _ in wave]
        for e, score, winner in _play(env, seats, wave[0][0], matches=True, max_rounds=max_rounds,
                                      kv_cache=config.kv_cache):
            engine_seed, team = wave[e]
            t = totals[e]
            t["rounds"] += 1
            t["bankers"] += score.winning_team == team
            t["double_wins"] += score.double_win(team)
            t["opponent_doubles"] += score.double_win(1 - team)
            t["awarded"] += score.gain if score.winning_team == team else 0
            t["net"] += score.net_gain(team)
            if winner >= 0:
                won = winner == team
                t["matches"] = 1
                t["wins"] = int(won)
                t["records"] = [{"seed": engine_seed, "agent_team": team, "winner": winner,
                                 "agent_won": won, "rounds": t["rounds"]}]
        out.extend(totals)
    return out
