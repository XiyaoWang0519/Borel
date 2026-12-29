"""Public match streams, stored decision rows and round-based PPO targets."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Iterator, Sequence

import gd
import numpy as np
import torch

from train.advantages import compute_gae as _compute_gae
from train.advantages import compute_gae_simultaneous
from train.common.inputs import DecisionInputs, MatchGroup, PLAY_PHASE, StreamBatch, candidate_slices
from train.common.inputs import length_groups as plan_groups
from train.history_transfers import feature_rows, upload_arrays
from train.public_history import PublicStream
from train.rollout_targets import HIDDEN_DIM

EXCHANGE_PHASES = (int(gd.Phase.Tribute), int(gd.Phase.BackTribute))


class MatchEventStore:
    """Raw public token streams keyed by ``(env_id, match_id)``.

    Streams outlive collection chunks and stay available while any stored row
    cites them. A pending decision can establish a stream before its first
    event. The store only appends public tokens and never reads an event's
    forced flag.
    """

    def __init__(self) -> None:
        self.streams: dict[tuple[int, int], PublicStream] = {}
        self.current: dict[int, int] = {}

    def stream(self, env_id: int, match_id: int) -> PublicStream:
        """The stream of that match, created empty when first seen."""
        key = (int(env_id), int(match_id))
        stream = self.streams.get(key)
        if stream is None:
            latest = self.current.get(key[0], -1)
            if key[1] < latest:
                raise ValueError(f"match id went backwards for environment {key[0]}: "
                                 f"{key[1]} after {latest}")
            stream = PublicStream(key[1])
            self.streams[key] = stream
            self.current[key[0]] = key[1]
        return stream

    def ingest(self, events: Sequence[Any]) -> int:
        """Append drained public events, in order, to their match streams."""
        for event in events:
            self.stream(event.env_id, event.match_id).append(event)
        return len(events)

    def ingest_batch(self, batch: dict[str, np.ndarray]) -> int:
        """Append the public-only arrays returned by ``VecEnv.drain_public_batch``.

        Validate the complete batch once, then copy contiguous match runs into
        their own streams. Run order preserves the scalar API's per-match event
        order, including a round or match ending between two drained events.
        """
        tokens, rounds, phases = PublicStream._validated_batch(
            batch["tokens"], batch["round_index"], batch["phase"])
        env_id = np.asarray(batch["env_id"], np.int64)
        match_id = np.asarray(batch["match_id"], np.int64)
        n = len(tokens)
        if env_id.shape != (n,) or match_id.shape != (n,):
            raise ValueError("environment and match ids need one entry per public token")
        if not n:
            return 0
        cuts = np.flatnonzero((env_id[1:] != env_id[:-1])
                             | (match_id[1:] != match_id[:-1])) + 1
        # A bad final run must not create a stream or append earlier runs.
        # Match stream() exactly: an existing older match remains readable;
        # only a newly encountered key advances/checks the latest match id.
        runs = []
        new_keys: set[tuple[int, int]] = set()
        latest: dict[int, int] = {}
        start = 0
        for end in (*cuts.tolist(), n):
            key = (int(env_id[start]), int(match_id[start]))
            if key not in self.streams and key not in new_keys:
                previous = latest.get(key[0], self.current.get(key[0], -1))
                if key[1] < previous:
                    raise ValueError(f"match id went backwards for environment {key[0]}: "
                                     f"{key[1]} after {previous}")
                new_keys.add(key)
                latest[key[0]] = key[1]
            runs.append((key, start, end))
            start = end
        for key, start, end in runs:
            self.stream(*key)._extend_validated(
                tokens[start:end], rounds[start:end], phases[start:end])
        return n

    def prefix(self, env_id: int, match_id: int) -> int:
        return self.stream(env_id, match_id).prefix

    def prune(self, cited: set[tuple[int, int]]) -> int:
        """Drop streams of past matches no retained row cites. Returns the count."""
        stale = [key for key in self.streams
                 if key not in cited and self.current.get(key[0]) != key[1]]
        for key in stale:
            del self.streams[key]
        return len(stale)

    @property
    def tokens(self) -> int:
        return sum(stream.prefix for stream in self.streams.values())

    def __len__(self) -> int:
        return len(self.streams)


# ---- GAE --------------------------------------------------------------------------

def compute_gae(values: np.ndarray, rewards: np.ndarray, dones: np.ndarray,
                gamma: float = 1.0, lam: float = 0.95,
                mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation along the last axis, ``[..., T]``.

    Same semantics as the Stage B buffer: ``dones[t]`` is a terminal step and
    nothing is bootstrapped across it, padding (``mask`` false) contributes
    nothing, and the value past the last column is zero, so a trajectory that
    ends with its round is terminal. Returns float32 ``(advantages, returns)``
    with ``returns = advantages + values``.
    """
    return _compute_gae(values, rewards, dones, gamma, lam, mask=mask)


# ---- rollout buffer ----------------------------------------------------------------

ROW_FIELDS = ("env", "match", "round", "seat", "version", "prefix", "phase", "traj",
              "chosen", "logp", "cand_count")


def ragged_index(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Flat source indices of the ragged slices ``starts[i]:starts[i]+counts[i]``."""
    return candidate_slices(starts, counts)[0]


# Per-row learner tensors of a PPO minibatch besides the actor inputs.
TRAINING_FIELDS = ("logp", "advantage", "returns", "hidden")


@dataclass
class TrainingBatch:
    """One PPO minibatch on the learner device (``SequenceRolloutBuffer.training_batch``)."""
    inputs: DecisionInputs
    chosen: torch.Tensor                 # flat index of each row's chosen candidate
    fields: dict[str, torch.Tensor]      # TRAINING_FIELDS and extras, one row each


@dataclass
class Trajectory:
    env: int
    team: int
    match: int
    round: int
    rows: list[int] = field(default_factory=list)
    complete: bool = False
    reward: float = 0.0


def balance_full_batches(order: np.ndarray, costs: np.ndarray, size: int, target: int) -> int:
    """Reorder match IDs in place and return the number of whole-match swaps.

    Leave the random short tail alone. Each accepted exchange strictly reduces
    the two loads' gap. Limit work to one attempt per full batch on average.
    """
    n = len(order) // size
    swaps = 0
    batches = order[:n * size].reshape(n, size)
    for _ in range(n):
        loads = costs[batches].sum(axis=1)
        heavy, light = loads.argmax(), loads.argmin()
        gap = loads[heavy] - loads[light]
        if loads[heavy] <= target or loads[light] >= target:
            break
        change = costs[batches[heavy]][:, None] - costs[batches[light]][None, :]
        # The receiving batch must fit. Never turn one overload into two.
        score = np.where(change <= target - loads[light], np.abs(gap - 2 * change), gap)
        i, j = divmod(np.argmin(score), size)
        if score[i, j] >= gap:
            break
        swaps += 1
        batches[heavy, i], batches[light, j] = batches[light, j], batches[heavy, i]
    return swaps


class SequenceRolloutBuffer:
    """Learner rows grouped into ``(env, team, round)`` trajectories.

    Rows are appended per vector step as small array chunks and concatenated
    once by ``finalize``; that is fine for the CPU trainer and keeps every row
    addressable by one global index. ``values`` are written by the learner
    (current critic, at ``learn`` time) right before ``finalize``.
    """

    def __init__(self, obs_dim: int = int(gd.OBS_DIM), act_dim: int = int(gd.ACT_DIM)) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.chunks: list[dict[str, np.ndarray]] = []
        self.n_rows = 0
        self.candidate_swaps = 0
        self.trajectories: list[Trajectory] = []
        self.open: dict[tuple[int, int], int] = {}
        self.data: dict[str, np.ndarray] | None = None
        self._match_layout: tuple[list[tuple[int, int]], np.ndarray] | None = None
        self.samples = np.zeros(0, np.int64)
        self.value = np.zeros(0, np.float32)
        self.reward = np.zeros(0, np.float32)
        self.done = np.zeros(0, bool)
        self.advantage = np.zeros(0, np.float32)
        self.returns = np.zeros(0, np.float32)
        # Branch learning (train/history_branch.py): row -> (candidates, net-level
        # differences to the first), carried with rows of rounds in progress.
        self.branch_labels: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # -- collection -----------------------------------------------------------

    def add_step(self, *, keep: np.ndarray, env_id: np.ndarray, match_id: np.ndarray,
                 round_index: np.ndarray, seat: np.ndarray, phase: np.ndarray,
                 obs: np.ndarray, hidden: np.ndarray, cand: np.ndarray, offsets: np.ndarray,
                 chosen: np.ndarray, logp: np.ndarray, prefix: np.ndarray,
                 version: int, rule_choice: np.ndarray | None = None,
                 cand_probs: np.ndarray | None = None) -> int:
        """Store the batch rows where ``keep`` is true. ``obs``/``cand`` are the
        batch's arrays (uint8 or the engine's binary float32), ``offsets`` the
        batch's ragged candidate offsets, ``chosen`` the local candidate index
        of every batch row and ``prefix`` the history length each row read.
        Optional ``rule_choice`` records the engine's ``greedy_choice`` of every
        row (learned tribute: agreement of the policy with the fixed rule).
        Optional ``cand_probs`` records the behaviour probability of every
        candidate in ``cand`` (VRPO: float32 aligned with ``cand``)."""
        rows = np.flatnonzero(np.asarray(keep, bool))
        if rows.size == 0:
            return 0
        env = np.asarray(env_id, np.int64)[rows]
        match = np.asarray(match_id, np.int64)[rows]
        rnd = np.asarray(round_index, np.int64)[rows]
        seats = np.asarray(seat, np.int64)[rows]
        offsets = np.asarray(offsets, np.int64)
        counts = offsets[rows + 1] - offsets[rows]
        chosen = np.asarray(chosen, np.int64)[rows]
        if ((chosen < 0) | (chosen >= counts)).any():
            raise ValueError("chosen index outside the row's candidate set")
        traj = np.empty(rows.size, np.int64)
        src = ragged_index(offsets[rows], counts)
        chunk = {
            "env": env, "match": match, "round": rnd, "seat": seats,
            "version": np.full(rows.size, int(version), np.int64),
            "prefix": np.asarray(prefix, np.int64)[rows],
            "phase": np.asarray(phase, np.int64)[rows], "traj": traj, "chosen": chosen,
            "logp": np.asarray(logp, np.float32)[rows], "cand_count": counts,
            "obs": feature_rows(np.asarray(obs), rows),
            "hidden": np.asarray(hidden).reshape(len(offsets) - 1, HIDDEN_DIM)[rows]
            .astype(np.uint8, copy=False),
            "cand": feature_rows(np.asarray(cand), src),
        }
        if rule_choice is not None:
            rule_choice = np.asarray(rule_choice, np.int64)[rows]
            if ((rule_choice < 0) | (rule_choice >= counts)).any():
                raise ValueError("rule choice outside the row's candidate set")
            chunk["rule_choice"] = rule_choice.astype(np.int32)
        if cand_probs is not None:
            probs = np.asarray(cand_probs, np.float32)[src]
            if not np.isfinite(probs).all():
                raise FloatingPointError("non-finite candidate probability")
            chunk["cand_probs"] = probs
        # Resolve the full step before attaching any row. A rejected batch
        # must not leave dangling row numbers or open a partial trajectory.
        opened: dict[tuple[int, int], tuple[int, Trajectory]] = {}
        for i, (e, s, m, r) in enumerate(zip(env.tolist(), seats.tolist(), match.tolist(),
                                             rnd.tolist(), strict=True)):
            key = (e, s % 2)
            if key in self.open:
                t = self.open[key]
                record = self.trajectories[t]
            else:
                if key not in opened:
                    opened[key] = (len(self.trajectories) + len(opened), Trajectory(e, key[1], m, r))
                t, record = opened[key]
            if record.match != m or record.round != r:
                raise ValueError("finish_round was not called before the next round's decisions")
            traj[i] = t

        for key, (t, record) in opened.items():
            self.open[key] = t
            self.trajectories.append(record)
        for row, t in enumerate(traj.tolist(), self.n_rows):
            self.trajectories[t].rows.append(row)
        self.chunks.append(chunk)
        self.n_rows += rows.size
        self.data = None
        return rows.size

    def finish_round(self, env_id: int, match_id: int, round_index: int, seat_return) -> None:
        """Close both teams' trajectories of a finished round with the team's
        return (``seat_return[team]``; seats 0/2 are team 0, 1/3 team 1)."""
        closing = []
        for team in (0, 1):
            t = self.open.get((int(env_id), team))
            if t is None:
                continue        # this team had no learner decision in the round
            record = self.trajectories[t]
            if record.match != int(match_id) or record.round != int(round_index):
                raise ValueError("finished round does not match the open trajectory")
            closing.append((team, record, float(seat_return[team])))
        for team, record, reward in closing:
            record.reward = reward
            record.complete = True
            del self.open[(int(env_id), team)]

    def finish_rounds(self, results: Sequence[Any]) -> None:
        for r in results:
            self.finish_round(int(r.env_id), int(r.match_id), int(r.round_index), r.seat_return)

    # -- storage -----------------------------------------------------------

    def compact(self) -> dict[str, np.ndarray]:
        """All rows as contiguous arrays (cached until the next append)."""
        if self.data is None:
            self._match_layout = None
            if len(self.chunks) == 1:
                data = self.chunks[0].copy()
            elif self.chunks:
                data = {name: np.concatenate([c[name] for c in self.chunks])
                        for name in (*ROW_FIELDS, "obs", "hidden", "cand")}
                for name in ("rule_choice", "cand_probs"):
                    present = [chunk[name] for chunk in self.chunks if name in chunk]
                    if present:
                        if len(present) != len(self.chunks):
                            raise ValueError(f"cannot mix rows with and without {name}")
                        data[name] = np.concatenate(present)
                # Retain one copy of the row arrays through learning. The
                # separate mapping excludes derived fields such as cand_start
                # and the Borel 3 learner's old_value on a later append.
                self.chunks = [data.copy()]
            else:
                data = {name: np.zeros(0, np.int64) for name in ROW_FIELDS}
                data["logp"] = np.zeros(0, np.float32)
                data["obs"] = np.zeros((0, self.obs_dim), np.uint8)
                data["hidden"] = np.zeros((0, HIDDEN_DIM), np.uint8)
                data["cand"] = np.zeros((0, self.act_dim), np.uint8)
            data["cand_start"] = np.cumsum(data["cand_count"]) - data["cand_count"]
            self.data = data
        return self.data

    def __len__(self) -> int:
        return self.n_rows

    def completed_rows(self) -> np.ndarray:
        """Rows of completed trajectories, trajectory-major, time order within."""
        return np.asarray([r for t in self.trajectories if t.complete for r in t.rows], np.int64)

    def cited_matches(self) -> set[tuple[int, int]]:
        data = self.compact()
        return set(zip(data["env"].tolist(), data["match"].tolist()))

    # -- learning -----------------------------------------------------------

    def _prepare_targets(self, values: np.ndarray) -> list[Trajectory]:
        """Reset training targets and mark the last learner row of each finished trajectory."""
        self.compact()
        self.value = values
        self.reward = np.zeros(self.n_rows, np.float32)
        self.done = np.zeros(self.n_rows, bool)
        self.advantage = np.zeros(self.n_rows, np.float32)
        self.returns = np.zeros(self.n_rows, np.float32)
        complete = [t for t in self.trajectories if t.complete]
        for t in complete:
            last = t.rows[-1]
            self.reward[last] = t.reward
            self.done[last] = True
        self.samples = self.completed_rows()
        return complete

    def finalize(self, values: np.ndarray, gamma: float = 1.0, lam: float = 0.95) -> int:
        """GAE over completed trajectories. ``values`` is one value per stored
        row (``len(self)``); only completed rows are read. Returns the number
        of trainable samples.

        Consecutive rows of one trajectory in the same exchange phase (a
        double tribute or double back-tribute, both teammates learners) are
        one simultaneous time step: each row bootstraps from the first row
        after the phase, never from its teammate, and the result does not
        depend on the order the engine asked them in
        (``train.advantages.compute_gae_simultaneous``). Play rows and single
        exchange rows are their own time steps, computed exactly as before."""
        values = np.asarray(values, np.float32)
        if values.shape != (self.n_rows,):
            raise ValueError("one value per stored row is required")
        complete = self._prepare_targets(values)
        if not complete:
            return 0
        longest = max(len(t.rows) for t in complete)
        shape = (len(complete), longest)
        v = np.zeros(shape, np.float32)
        r = np.zeros(shape, np.float32)
        d = np.zeros(shape, bool)
        m = np.zeros(shape, bool)
        ph = np.full(shape, PLAY_PHASE, np.int64)
        st = np.full(shape, -1, np.int64)
        data = self.data
        for i, t in enumerate(complete):
            rows = np.asarray(t.rows, np.int64)
            n = rows.size
            v[i, :n] = values[rows]
            r[i, :n] = self.reward[rows]
            d[i, :n] = self.done[rows]
            m[i, :n] = True
            ph[i, :n] = data["phase"][rows]
            st[i, :n] = data["seat"][rows]
        # A row continues the previous row's time step when both are exchange
        # rows of the same phase taken by different seats (the two teammates).
        joined = ((ph[:, 1:] == ph[:, :-1]) & np.isin(ph[:, 1:], EXCHANGE_PHASES)
                  & (st[:, 1:] != st[:, :-1]) & m[:, 1:])
        if joined.any():
            steps = np.concatenate([np.zeros((len(complete), 1), np.int64),
                                    np.cumsum(~joined, axis=1)], axis=1)
            adv, ret = compute_gae_simultaneous(v, r, d, steps, gamma, lam, mask=m)
        else:
            adv, ret = compute_gae(v, r, d, gamma, lam, mask=m)
        for i, t in enumerate(complete):
            rows = np.asarray(t.rows, np.int64)
            self.advantage[rows] = adv[i, :rows.size]
            self.returns[rows] = ret[i, :rows.size]
        return int(self.samples.size)

    def finalize_vrpo(self, q_chosen: np.ndarray, v_pi: np.ndarray,
                      gamma: float = 1.0, lam: float = 0.95) -> int:
        """VRPO / Q-boosting over completed rounds, chaining both teams' learner rows
        in chronological order (``train.q_boost.q_boost_advantages``).

        ``q_chosen`` and ``v_pi`` are per stored row, each in its acting team's view.
        Leaves the existing GAE path (``finalize``) untouched. Returns the number of
        trainable samples.
        """
        from train.q_boost import q_boost_advantages

        q_chosen = np.asarray(q_chosen, np.float32)
        v_pi = np.asarray(v_pi, np.float32)
        if q_chosen.shape != (self.n_rows,) or v_pi.shape != (self.n_rows,):
            raise ValueError("one q_chosen and v_pi value per stored row is required")
        complete = self._prepare_targets(q_chosen)
        data = self.data
        if not complete:
            return 0
        by_round: dict[tuple[int, int, int], list[Trajectory]] = {}
        for t in complete:
            by_round.setdefault((t.env, t.match, t.round), []).append(t)
        for key, trajs in by_round.items():
            rewards_by_team: dict[int, float] = {}
            for t in trajs:
                if t.team in rewards_by_team:
                    raise ValueError(f"duplicate completed trajectory for {key} team {t.team}")
                rewards_by_team[t.team] = float(t.reward)
            if 0 in rewards_by_team and 1 in rewards_by_team:
                if abs(rewards_by_team[0] + rewards_by_team[1]) > 1e-6:
                    raise ValueError(f"round {key} returns are not zero-sum: {rewards_by_team}")
            team_reward = {
                0: rewards_by_team[0] if 0 in rewards_by_team else -rewards_by_team[1],
                1: rewards_by_team[1] if 1 in rewards_by_team else -rewards_by_team[0],
            }
            # Buffer row indices are strictly chronological within one env/round.
            rows = np.sort(np.asarray([r for t in trajs for r in t.rows], np.int64))
            teams = data["seat"][rows] % 2
            q_r = q_chosen[rows].astype(np.float64)
            v_r = v_pi[rows].astype(np.float64)
            n = rows.size
            dones = np.zeros((1, n), bool)
            dones[0, -1] = True
            for team in (0, 1):
                mine = teams == team
                if not mine.any():
                    continue
                sign = np.where(mine, 1.0, -1.0)
                rew = np.zeros((1, n), np.float64)
                rew[0, -1] = team_reward[team]
                adv, tgt = q_boost_advantages(
                    (sign * q_r)[None], (sign * v_r)[None], rew, dones, gamma, lam)
                self.advantage[rows[mine]] = adv[0, mine]
                self.returns[rows[mine]] = tgt[0, mine]
        return int(self.samples.size)

    def match_groups(self) -> dict[tuple[int, int], np.ndarray]:
        """Completed sample rows grouped by ``(env, match)``."""
        keys, index = self._group_rows(self.samples)
        order = np.argsort(index, kind="stable")
        ends = np.cumsum(np.bincount(index, minlength=len(keys)))
        return {key: self.samples[order[start:end]]
                for key, start, end in zip(keys, np.r_[0, ends[:-1]], ends)}

    def _group_rows(self, rows: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Match keys in first-row order, and each row's index into those keys.

        A trajectory belongs to one match and round. Factor those few keys
        once per compact buffer, then gather integer IDs for later minibatches
        instead of rebuilding Python tuples for every decision and epoch.
        """
        data = self.compact()
        if self._match_layout is None:
            lookup: dict[tuple[int, int], int] = {}
            trajectory_ids = np.empty(len(self.trajectories), np.int64)
            for i, trajectory in enumerate(self.trajectories):
                trajectory_ids[i] = lookup.setdefault((trajectory.env, trajectory.match),
                                                      len(lookup))
            self._match_layout = (list(lookup), trajectory_ids[data["traj"]])
        keys, row_ids = self._match_layout
        ids, first, inverse = np.unique(row_ids[rows], return_index=True, return_inverse=True)
        order = np.argsort(first)
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        return [keys[i] for i in ids[order]], remap[inverse]

    def minibatches(self, matches_per_batch: int, rng: np.random.Generator,
                    balance_to: int = 0) -> Iterator[np.ndarray]:
        """Row index arrays, each covering ``matches_per_batch`` whole matches."""
        groups = self.match_groups()
        keys = list(groups)
        order = rng.permutation(len(keys))
        if balance_to and len(keys) >= 2 * matches_per_batch:
            counts = self.compact()["cand_count"]
            costs = np.array([counts[groups[k]].sum() for k in keys], np.int64)
            self.candidate_swaps += balance_full_batches(order, costs, matches_per_batch, balance_to)
        for begin in range(0, len(keys), max(1, int(matches_per_batch))):
            picked = [keys[i] for i in order[begin:begin + max(1, int(matches_per_batch))]]
            yield np.concatenate([groups[key] for key in picked])

    def match_chunks(self, rows: np.ndarray, matches_per_chunk: int,
                     candidates: int = 0) -> list[np.ndarray]:
        """Pack whole matches in minibatch order, never cut a legal action list.

        The candidate target bounds router activations except when a single
        match already exceeds it. Both limits are optional.
        """
        if not len(rows) or (matches_per_chunk <= 0 and not candidates):
            return [rows]
        keys, index = self._group_rows(rows)
        limit = matches_per_chunk if matches_per_chunk > 0 else len(keys)
        if not candidates:
            if len(keys) <= limit:
                return [rows]
            return [rows[(index >= start) & (index < start + limit)]
                    for start in range(0, len(keys), limit)]
        counts = np.bincount(index, weights=self.compact()["cand_count"][rows])
        chunks = []
        start, total = 0, 0
        for i, count in enumerate(counts):
            if i > start and (i - start == limit or total + count > candidates):
                chunks.append(rows[(index >= start) & (index < i)])
                start, total = i, 0
            total += count
        return [*chunks, rows[index >= start]] if chunks else [rows]

    def next_iteration(self) -> set[tuple[int, int]]:
        """Discard completed trajectories, carry rows of rounds still in progress
        and return the ``(env, match)`` keys those rows still cite."""
        data = self.compact()
        keep_traj = [i for i, t in enumerate(self.trajectories) if not t.complete]
        remap = {old: new for new, old in enumerate(keep_traj)}
        rows = np.asarray([r for i in keep_traj for r in self.trajectories[i].rows], np.int64)
        rows.sort()
        row_remap = {int(old): new for new, old in enumerate(rows.tolist())}
        kept = []
        for i in keep_traj:
            t = self.trajectories[i]
            kept.append(Trajectory(t.env, t.team, t.match, t.round,
                                   [row_remap[r] for r in t.rows], False, 0.0))
        self.trajectories = kept
        self.open = {key: remap[t] for key, t in self.open.items()}
        if self.branch_labels:
            self.branch_labels = {row_remap[row]: label for row, label in self.branch_labels.items()
                                  if row in row_remap}
        if rows.size:
            counts = data["cand_count"][rows]
            src = ragged_index(data["cand_start"][rows], counts)
            chunk = {name: data[name][rows] for name in (*ROW_FIELDS, "obs", "hidden")}
            chunk["traj"] = np.asarray([remap[int(t)] for t in data["traj"][rows]], np.int64)
            chunk["cand"] = data["cand"][src]
            if "rule_choice" in data:
                chunk["rule_choice"] = data["rule_choice"][rows]
            if "cand_probs" in data:
                chunk["cand_probs"] = data["cand_probs"][src]
            self.chunks = [chunk]
        else:
            self.chunks = []
        self.n_rows = int(rows.size)
        self.data = None
        self.samples = np.zeros(0, np.int64)
        self.value = self.reward = self.advantage = self.returns = np.zeros(0, np.float32)
        self.done = np.zeros(0, bool)
        return self.cited_matches()

    # -- actor inputs -----------------------------------------------------------

    def decision_inputs(self, rows: np.ndarray, store: MatchEventStore, device,
                        streams: dict[tuple[int, int], PublicStream] | None = None
                        ) -> tuple[DecisionInputs, torch.Tensor]:
        """``DecisionInputs`` for stored rows against the store's current
        streams, plus the flat index of each row's chosen candidate. Each
        row's ``prefix`` is what it read at collection, however many tokens
        the match has gained since. ``streams`` overrides the store's streams
        per match (tests truncate them to check prefix invariance)."""
        batch = self.training_batch(rows, store, device, streams, fields=())
        return batch.inputs, batch.chosen

    def training_batch(self, rows: np.ndarray, store: MatchEventStore, device,
                       streams: dict[tuple[int, int], PublicStream] | None = None, *,
                       fields: Sequence[str] = TRAINING_FIELDS,
                       extra: dict[str, np.ndarray] | None = None,
                       length_groups: int = 0, width: int = 0,
                       round_summary: tuple[int, int] | None = None) -> "TrainingBatch":
        """``decision_inputs`` plus the rows' ``fields`` (stored row data, or
        ``advantage``/``returns`` from ``finalize``) and ``extra`` host arrays,
        all uploaded with one packed copy. ``length_groups > 0`` plans the
        learner's grouped encode (``DecisionInputs.match_groups``) for an actor
        of ``width``; streams are then only uploaded as far as a row reads.
        A round-summary actor instead uses a per-round layout, specified by
        ``round_summary=(tokens, max_rounds)``."""
        if length_groups > 0 and width < 1:
            raise ValueError("length groups need the actor width for their cost model")
        data = self.compact()
        rows = np.asarray(rows, np.int64)
        unique, match_index = self._group_rows(rows)
        picked = [(streams or {}).get(key) or store.stream(*key) for key in unique]
        prefix = data["prefix"][rows]
        lengths = np.asarray([stream.prefix for stream in picked], np.int64)
        if np.any(prefix > lengths[match_index]):
            raise ValueError("a stored row cites more history than its match has")
        counts = data["cand_count"][rows]
        src, offsets = candidate_slices(data["cand_start"][rows], counts)
        named = {name: (getattr(self, name) if name in ("advantage", "returns") else data[name])[rows]
                 for name in fields}
        named.update(extra or {})
        # Batched match attention's layout, planned here instead of on the
        # device: each row's rank among its match's rows, in row order.
        order = np.argsort(match_index, kind="stable")
        per_match = np.bincount(match_index, minlength=len(unique))
        starts = np.cumsum(per_match) - per_match
        match_rank = np.empty_like(match_index)
        match_rank[order] = np.arange(len(rows)) - starts[match_index[order]]
        arrays = [stream.arrays() for stream in picked]
        plan = []
        if length_groups > 0 and len(rows):
            cited = np.zeros(len(unique), np.int64)
            np.maximum.at(cited, match_index, prefix)
            # Causal encoding: tokens past every row's prefix are never read.
            arrays = [tuple(a[:n] for a in arrs) for arrs, n in zip(arrays, cited.tolist())]
        if length_groups > 0 and len(rows) and round_summary is None:
            local = np.zeros(len(unique), np.int64)
            for matches in plan_groups(cited, length_groups, width):
                local[matches] = np.arange(len(matches))
                members = np.flatnonzero(np.isin(match_index, matches))
                plan.append(((int(cited[matches].max()), int(per_match[matches].max())),
                             (matches.astype(np.int64), members, local[match_index[members]],
                              match_rank[members])))
        rounds = data["round"][rows]
        round_plan = None
        if round_summary is not None:
            from train.history_round_summary import plan_rounds, round_plan_host_arrays

            tokens, max_rounds = round_summary
            round_plan = plan_rounds(
                [(r, len(r)) for _, r, _ in arrays], match_index, prefix, rounds,
                summary_tokens=tokens, max_summary_rounds=max_rounds)
        # One packed transfer. Keep the actor allowlist separate from labels,
        # even when a caller supplies an extra field with the same name.
        public = StreamBatch.host_arrays(arrays)
        actor_host = dict(match_index=match_index, prefix=prefix, obs=data["obs"][rows],
                          seat=data["seat"][rows], cand=data["cand"][src], offsets=offsets)
        host = (*public, *actor_host.values(), offsets[:-1] + data["chosen"][rows],
                *named.values(), match_rank, rounds, *(a for _, group in plan for a in group))
        if round_plan is not None and len(round_plan.entry_length):
            host += round_plan_host_arrays(round_plan)

        uploaded = iter(upload_arrays(host, device))
        stream_batch = StreamBatch(*islice(uploaded, len(public)))
        actor_fields = {key: next(uploaded) for key in actor_host}
        chosen = next(uploaded)
        targets = {key: next(uploaded) for key in named}
        inputs = DecisionInputs(streams=stream_batch, **actor_fields, match_rank=next(uploaded),
                                match_slots=int(per_match.max(initial=0)),
                                round_index=next(uploaded), round_plan=round_plan)
        if plan:
            inputs.match_groups = []
            for (tokens, slots), group in plan:
                matches, members, local_match, rank = islice(uploaded, len(group))
                inputs.match_groups.append(MatchGroup(matches, members, local_match, tokens, rank, slots))
        if round_plan is not None:
            round_plan.device_tensors = tuple(uploaded) or None
        return TrainingBatch(inputs, chosen, targets)
