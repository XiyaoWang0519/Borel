"""History PPO learning over completed trajectories.

The single-process learner defines the scheduling and backward hooks that
HistoryDDPTrainer overrides. Keep all calls through the instance, including
when a rank participates in a collective with no local rows.
"""
from __future__ import annotations

from functools import partial
from itertools import chain, pairwise
import math
from typing import Any, Callable, Iterator

import gd
import numpy as np
import torch

from train.common import precision
from train.common.learner_fusion import learner_only
from train import history_exploration as exploration
from train import history_losses as losses
from train import history_reporting as reporting
from train import history_runtime as runtime
from train.common.buffer import EXCHANGE_PHASES, MatchEventStore, SequenceRolloutBuffer
from train.common.critic import HistoryCritic
from train.common.critic_updates import CriticHistory, backward_rows
from train.common.inputs import candidate_slices
from train.common.segments import segment_entropy
from train.history_aux import can_beat_targets, round_outcomes, select_label_candidates
from train.history_config import HistoryPPOConfig
from train.history_learner_graphs import LearnerGraphs
from train.history_losses import PreparedInputs, branch_learning
from train.history_model import HistoryActor
from train.history_optimizer import make_optimizers
from train.history_response import next_leader_labels, opponent_response_labels
from train.history_rollout import HistoryCollector
from train.rollout.metrics import CollectStats, PhaseTimer
from train.history_transfers import upload_arrays


def borel2_stat_keys(config: HistoryPPOConfig) -> tuple[str, ...]:
    """Statistics of the Borel 2 options that are on (none when all are off)."""
    heads = config.policy_config().aux_head_names
    keys: tuple[str, ...] = ()
    if config.q_cv:
        keys += ("q_cv_loss",)
        if config.q_cv_alpha_current:
            keys += ("q_cv_current_loss",)
    if config.snapshot_static_aux:
        keys += tuple(f"snapshot_{name}_loss" for name in ("belief", "rank_count") if name in heads)
    if config.critic_teaching:
        keys += ("teaching_loss", "teaching_coefficient")
    if "rank_count" in heads:
        keys += ("rank_count_loss", "rank_count_baseline", "rank_count_accuracy")
    if "can_beat" in heads:
        keys += ("can_beat_loss", "can_beat_class_loss", "can_beat_finish_loss",
                 "can_beat_accuracy", "can_beat_baseline", "can_beat_labels_per_row")
    if branch_learning(config):
        keys += ("branch_loss", "branch_zero_loss", "branch_pairs_per_row", "branch_coefficient")
    if exploration.weighting(config):
        keys += ("entropy_weighted", "entropy_weight_mean", "entropy_tightened_fraction")
    return keys


class HistoryLearner:
    """Own the networks, optimizer steps and minibatch lifecycle.

    The training session binds its collector, public history and trajectory
    buffer after restoring any saved weights, moments and random state.
    """

    collector: HistoryCollector
    store: MatchEventStore
    buffer: SequenceRolloutBuffer

    STAT_KEYS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                 "ratio_deviation", "actor_grad_norm", "encoder_grad_norm", "critic_grad_norm",
                 "response_loss", "response_accuracy", "response_event_fraction",
                 "aux_loss", "aux_coefficient", "next_loss", "next_type_accuracy",
                 "next_seat_accuracy", "next_cards_exact", "belief_loss", "belief_baseline",
                 "outcome_loss", "outcome_baseline",
                 "lead_loss", "lead_accuracy", "lead_baseline")
    # (mean, std) of the whole data-parallel minibatch's advantages, else None
    advantage_moments: tuple[float, float] | None = None
    # Profile mode (``profile_learn``): synchronized wall time per learn phase.
    learn_mark = staticmethod(lambda name: None)

    def __init__(self, config: HistoryPPOConfig, device: torch.device,
                 actor: HistoryActor, critic: HistoryCritic) -> None:
        self.config = config
        self.device = device
        self.STAT_KEYS = HistoryLearner.STAT_KEYS + borel2_stat_keys(config)
        self.actor = runtime.configure_actor(actor, critic, config, device)
        self.precision = precision.resolve(config, device)
        precision.prepare(self.precision, actor, critic)
        with precision.scope(self.precision):
            self.learner_graphs = self.make_learner_graphs()
        self.microbatches = 0
        self.critic = critic.to(device).train()
        self.critic_history = CriticHistory(maxlen=config.critic_replay_updates)
        self.actor_optimizer, self.critic_optimizer = make_optimizers(
            self.actor, self.critic, config, device)
        self.rng = np.random.default_rng(config.seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(config.seed)
        self.progress: dict[str, Any] = {"updates": 0, "decisions": 0, "rounds": 0,
                                         "matches": 0, "samples": 0, "learner_rows": 0,
                                         "elapsed_seconds": 0.0}

    def make_learner_graphs(self) -> LearnerGraphs | None:
        return runtime.make_learner_graphs(self.config, self.actor, self.device)

    def critic_seats(self, rows: np.ndarray | slice) -> np.ndarray | None:
        """Per-row critic seat input, or ``None`` without ``critic_seat_identity``."""
        if not self.critic.config.critic_seat_identity:
            return None
        data = self.buffer.compact()
        return self.collector.seat_features(data["env"][rows], data["match"][rows],
                                            data["seat"][rows], data["version"][rows])

    def _critic_host_arrays(self, data: dict[str, np.ndarray], rows: np.ndarray
                            ) -> tuple[np.ndarray, ...]:
        inputs = (data["obs"][rows], data["hidden"][rows])
        seats = self.critic_seats(rows)
        return inputs if seats is None else (*inputs, seats)

    @torch.no_grad()
    @precision.trainer_precision
    def refresh_values(self, chunk: int = 1024) -> np.ndarray:
        """Current critic value of completed rows, and zero for unfinished rows."""
        data = self.buffer.compact()
        values = np.zeros(len(self.buffer), np.float32)
        completed = np.sort(self.buffer.completed_rows())
        for begin in range(0, len(completed), chunk):
            rows = completed[begin:begin + chunk]
            obs, hidden, *seats = upload_arrays(self._critic_host_arrays(data, rows), self.device)
            values[rows] = self.critic(obs, hidden, seats[0] if seats else None).float().cpu().numpy()
        return values

    @torch.no_grad()
    @precision.trainer_precision
    def refresh_vrpo_values(self, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Current ``(Q(s, a_chosen), V^pi(s))`` on completed rows, zero elsewhere."""
        from train.q_critic import expected_value

        data = self.buffer.compact()
        n = len(self.buffer)
        q_chosen = np.zeros(n, np.float32)
        v_pi = np.zeros(n, np.float32)
        completed = np.sort(self.buffer.completed_rows())
        if not len(completed):
            return q_chosen, v_pi
        if "cand_probs" not in data:
            raise RuntimeError("VRPO requires stored learner candidate probabilities")
        for begin in range(0, len(completed), chunk):
            rows = completed[begin:begin + chunk]
            counts_h = data["cand_count"][rows].astype(np.int64, copy=False)
            src, offsets = candidate_slices(data["cand_start"][rows], counts_h)
            picks_h = offsets[:-1] + data["chosen"][rows]
            cand, probs, counts, picks, obs, hidden, *seats = upload_arrays(
                (data["cand"][src], data["cand_probs"][src].astype(np.float32, copy=False),
                 counts_h, picks_h, *self._critic_host_arrays(data, rows)), self.device)
            q_flat = self.critic.forward_all(obs, hidden, cand, counts, seats[0] if seats else None)
            v_pi[rows] = expected_value(q_flat, probs.to(q_flat.dtype), counts).float().cpu().numpy()
            q_chosen[rows] = q_flat[picks].float().cpu().numpy()
        return q_chosen, v_pi

    @precision.trainer_precision
    def recompute_log_probs(self, rows: np.ndarray, streams=None
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        """Current-actor log-probability of each stored row's chosen candidate
        and the entropy over its full candidate set, from raw tokens."""
        inputs, chosen = self.buffer.decision_inputs(rows, self.store, self.device, streams)
        log_probs = self.actor.candidate_log_probs(inputs)
        return log_probs[chosen], segment_entropy(log_probs, inputs.rows, inputs.decisions)

    def minibatches(self) -> Iterator[np.ndarray]:
        cfg = self.config
        return self.buffer.minibatches(cfg.minibatch_matches, self.rng,
                                       cfg.microbatch_candidates if cfg.balance_candidates else 0)

    def branch_pairs(self, rows: np.ndarray) -> int:
        """Count each labelled candidate paired with the highest-scored play."""
        labels = self.buffer.branch_labels
        return sum(len(labels[r][0]) - 1 for r in rows.tolist() if r in labels)

    def _play_labels(self, label: Callable, rows: np.ndarray) -> np.ndarray:
        """Only completed Play rows can reach these two auxiliary losses."""
        cache = getattr(self, "_play_label_cache", None)
        if cache is None:
            return label(self.buffer, self.store, rows)
        if label not in cache:
            # Valid targets include zero. A missing label needs a distinct sentinel.
            cache[label] = np.full(len(self.buffer), -1, np.int64)
        table = cache[label]
        targets = table[rows]
        missing = targets < 0
        if missing.any():
            ids = rows[missing]
            targets[missing] = label(self.buffer, self.store, ids)
            table[ids] = targets[missing]
        return targets

    def _prepare_inputs(self, rows: np.ndarray) -> PreparedInputs:
        """Read only the finalized rollout and configuration. No model evaluation."""
        cfg = self.config
        predict = cfg.response_mode != "none"
        # The response and lead targets are defined for executed Play actions only:
        # labels, losses and accuracies use Play rows (learned tribute stores
        # exchange rows too). ``play_row`` is uploaded only when a row is not Play,
        # so a Play-only minibatch is packed and computed exactly as before.
        play = ~np.isin(self.buffer.compact()["phase"][rows], EXCHANGE_PHASES)
        all_play = bool(play.all())
        play_rows = rows if all_play else rows[play]

        def on_play(labels: np.ndarray, fill: int) -> np.ndarray:
            if all_play:
                return labels
            full = np.full(len(rows), fill, np.int64)
            full[play] = labels
            return full

        extra = ({"response_target": on_play(self._play_labels(
            opponent_response_labels, play_rows), 0)} if predict else {})
        if "outcome" in self.actor.aux_head_names:
            extra["outcome_target"] = round_outcomes(self.buffer, rows)
        if "lead" in self.actor.aux_head_names:
            extra["lead_target"] = on_play(self._play_labels(next_leader_labels, play_rows), 0)
        if not all_play and (predict or "lead" in self.actor.aux_head_names):
            extra["play_row"] = play.astype(np.int64)
        seats = self.critic_seats(rows)
        if seats is not None:
            extra["critic_seats"] = seats
        if exploration.weighting(cfg) and cfg.entropy_relax_period:
            data = self.buffer.compact()
            extra["entropy_relaxed"] = exploration.relaxed_rows(
                cfg, getattr(self, "rank", 0), data["env"][rows], data["version"][rows]
            ).astype(np.int64)
        # Actor inputs, stored row data and response targets: one packed upload.
        summary = (cfg.round_summary_tokens, cfg.max_rounds) if cfg.round_summary_tokens else None
        batch = self.buffer.training_batch(rows, self.store, self.device, extra=extra or None,
                                           length_groups=cfg.learner_length_groups,
                                           width=cfg.width, round_summary=summary)
        return PreparedInputs(rows, batch, None if all_play else play)

    @precision.trainer_precision
    def minibatch_loss(self, rows: np.ndarray, *, graphs: LearnerGraphs | None = None,
                       branch_pairs_per_row: float | None = None,
                       value_backward_scale: float | None = None,
                       prepared: PreparedInputs | None = None,
                       chunk_weights: dict[str, float] | None = None
                       ) -> dict[str, torch.Tensor]:
        if prepared is None:
            prepared = self._prepare_inputs(rows)
            self.learn_mark("batch_and_upload")
        elif not np.array_equal(prepared.rows, rows):
            raise RuntimeError("learner prefetch does not match the scheduled rows")
        return losses.minibatch_loss(self, prepared, graphs=graphs,
                                     branch_pairs_per_row=branch_pairs_per_row,
                                     value_backward_scale=value_backward_scale, chunk_weights=chunk_weights)

    def aux_coefficient(self) -> float:
        """This update's auxiliary-loss weight: ``aux_coef`` ramped linearly over
        ``aux_warmup_updates`` updates from the heads' insertion."""
        cfg = self.config
        if not cfg.aux_warmup_updates:
            return cfg.aux_coef
        since = int(self.progress["updates"]) - int(self.progress.get("aux_start_update", 0)) + 1
        return cfg.aux_coef * min(1.0, since / cfg.aux_warmup_updates)

    def entropy_stage(self) -> float:
        """Tightening progress of the exploration schedule at this update: the lineage's
        decisions before its collection (``progress["decisions"]`` counts every
        process under DDP; train/history_exploration.py)."""
        return exploration.stage(self.config, int(self.progress["decisions"]))

    def branch_coefficient(self) -> float:
        """``branch_coef`` ramped over ``branch_warmup_updates`` from the update
        branching started (``progress["branch_start_update"]``)."""
        cfg = self.config
        if cfg.branch_warmup_updates == 0:
            return cfg.branch_coef
        start = int(self.progress.get("branch_start_update", self.progress["updates"]))
        since = int(self.progress["updates"]) - start + 1
        return cfg.branch_coef * min(1.0, since / cfg.branch_warmup_updates)

    def can_beat_selector(self, inputs, chosen: torch.Tensor, play: np.ndarray | None):
        """``beat_select`` for ``candidate_outputs``: the executed and most probable
        candidates of the Play rows (``play`` None: every row is Play)."""
        is_pass = inputs.cand[:, int(gd.ACT_TYPE)] > 0.5      # type 0 is Pass
        decisions = (None if play is None else
                     torch.as_tensor(np.flatnonzero(play), device=inputs.cand.device))

        def select(logits: torch.Tensor) -> torch.Tensor:
            return select_label_candidates(logits, inputs.rows, inputs.offsets, chosen, is_pass,
                                           self.config.can_beat_candidates, decisions)
        return select

    def can_beat_labels(self, inputs, row: dict[str, torch.Tensor], picked: torch.Tensor
                        ) -> torch.Tensor:
        """``[k, 3, 2]`` labels of the picked candidates from the engine (on the host)."""
        decision = inputs.rows[picked]
        levels = self.round_levels(inputs.obs[decision])
        labels = can_beat_targets(inputs.cand[picked].float().cpu().numpy(),
                                  row["hidden"][decision].cpu().numpy(),
                                  levels.cpu().numpy())
        return torch.as_tensor(labels, device=picked.device)

    round_levels = staticmethod(losses.round_levels)

    def auxiliary_losses(self, state: torch.Tensor, inputs, row: dict[str, torch.Tensor],
                         encoded_streams: list, lead_logits: torch.Tensor | None = None,
                         beat: tuple[torch.Tensor, torch.Tensor] | None = None
                         ) -> dict[str, torch.Tensor]:
        return losses.auxiliary_losses(self.actor, self.aux_coefficient(), state, inputs, row,
                                       encoded_streams, lead_logits, beat)

    CALIBRATION_BUCKETS = reporting.CALIBRATION_BUCKETS

    def critic_calibration(self, values: np.ndarray) -> dict[str, dict[str, Any]]:
        return reporting.critic_calibration(self.buffer, values)

    def learn_summary(self) -> tuple[dict[str, Any], int]:
        """Values, GAE (or VRPO) and the update's data statistics; returns ``(stats, samples)``.

        ``stats`` holds every learning key (``None`` until ``learn`` fills it).
        """
        cfg = self.config
        self.collector.invalidate_learner_cache()
        if cfg.vrpo:
            q_chosen, v_pi = self.refresh_vrpo_values()
            values = q_chosen
            samples = self.buffer.finalize_vrpo(q_chosen, v_pi, cfg.gamma, cfg.gae_lambda)
        else:
            v_pi = None
            if cfg.q_cv:
                from train.q_control_variate import frozen_values
                values = frozen_values(self)
            else:
                values = self.refresh_values()
            samples = self.buffer.finalize(values, cfg.gamma, cfg.gae_lambda)
        stats: dict[str, Any] = {"update_samples": samples, "minibatches": 0, "microbatches": 0}
        stats.update({key: None for key in self.STAT_KEYS})
        stats.update({"mean_reward": None, "mean_abs_reward": None, "mean_return": None,
                      "explained_variance": None})
        if cfg.vrpo:
            stats["vrpo_q_v_abs_diff"] = None
        if cfg.q_cv:
            from train.q_control_variate import correct
            stats.update(correct(self))
        if cfg.snapshot_static_aux:
            static = self.collector.static_buffer
            static.samples = static.completed_rows()
            self.static_matches = static.match_groups() if len(static.samples) else {}
        if cfg.critic_calibration:
            stats["critic_calibration"] = self.critic_calibration(v_pi if cfg.vrpo else values)
        if cfg.tribute_policy == "learned":
            stats["exchange"] = None    # filled below (all buckets empty without samples)
        if samples == 0:
            if cfg.tribute_policy == "learned":
                stats["exchange"] = self.exchange_metrics()
            return stats, samples
        rows = self.buffer.samples
        if cfg.vrpo:
            stats["vrpo_q_v_abs_diff"] = float(np.abs(values[rows] - v_pi[rows]).mean())
        returns = self.buffer.returns[rows]
        variance = float(np.var(returns))
        stats["explained_variance"] = (1.0 - float(np.var(returns - values[rows])) / variance
                                       if variance > 0 else 0.0)
        stats["mean_return"] = float(returns.mean())
        prefixes = self.buffer.compact()["prefix"][rows]
        stats["learn_mean_prefix"] = float(prefixes.mean())
        stats["learn_max_prefix"] = int(prefixes.max())
        terminal = self.buffer.done[rows]
        rewards = self.buffer.reward[rows][terminal]
        # All four seats are the learner, so the signed mean is zero-sum noise;
        # the magnitude is the levels at stake per finished trajectory.
        stats["mean_reward"] = float(rewards.mean()) if rewards.size else None
        stats["mean_abs_reward"] = float(np.abs(rewards).mean()) if rewards.size else None
        if cfg.tribute_policy == "learned":
            stats["exchange"] = self.exchange_metrics()
        return stats, samples

    EXCHANGE_BUCKETS = reporting.EXCHANGE_BUCKETS

    def exchange_metrics(self, chunk: int = 2048) -> dict[str, dict[str, Any]]:
        return reporting.exchange_metrics(self.buffer, self.store, self.actor, self.device, chunk)

    # Hooks that data-parallel training overrides (train/history_ddp.py).

    def epoch_batches(self, samples: int) -> Iterator[tuple[np.ndarray | None, np.ndarray | None]]:
        """Yield minibatch rows and optional global advantage statistics for this epoch."""
        return ((rows, None) for rows in self.minibatches())

    def _batch_schedule(self, samples: int
                        ) -> Iterator[tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]]:
        """Yield the current step and optional next local rows, within this epoch."""
        batches = self.epoch_batches(samples)
        if self.config.learner_prefetch:
            # The permutation and DDP moments are fixed before the first step.
            # Padding on either side still participates in every reduction.
            for (rows, moments), (following, _) in pairwise(chain(batches, [(None, None)])):
                yield rows, moments, following
        else:
            for rows, moments in batches:
                yield rows, moments, None

    def _chunks(self, rows: np.ndarray) -> list[np.ndarray]:
        cfg = self.config
        budget = cfg.microbatch_candidates
        chunks = self.buffer.match_chunks(rows, cfg.microbatch_matches, budget)
        if not cfg.microbatch_adaptive:
            return chunks
        # Only a single oversized match can exceed the ordinary packing limit.
        # Keep each decision's complete legal set, even if it alone exceeds it.
        counts = self.buffer.compact()["cand_count"]
        result = []
        for chunk in chunks:
            sizes = counts[chunk]
            if sizes.sum() > budget:
                start = total = 0
                for i, size in enumerate(sizes):
                    if i > start and total + size > budget:
                        result.append(chunk[start:i])
                        start, total = i, 0
                    total += size
                chunk = chunk[start:]
            result.append(chunk)
        return result

    def _chunk_weights(self, chunks: list[np.ndarray]) -> list[dict[str, float]]:
        """Convert row weighting to each auxiliary head's minibatch denominator."""
        data = self.buffer.compact()
        heads = self.actor.aux_head_names
        counts = []
        # A split match occurs alone. Its longest prefix contains all the
        # next-token targets, so count them just once, even with tied prefixes.
        owners = {}
        for i, rows in enumerate(chunks):
            play = ~np.isin(data["phase"][rows], EXCHANGE_PHASES)
            count = dict(lead=int(play.sum()), response=int(play.sum()), next=0)
            if "next" in heads:
                keys, index = self.buffer._group_rows(rows)
                lengths = np.zeros(len(keys), dtype=np.int64)
                np.maximum.at(lengths, index, data["prefix"][rows])
                for key, length in zip(keys, lengths):
                    owners[key] = max(owners.get(key, (0, i)), (int(length), i))
            if set(heads).intersection(("belief", "rank_count", "can_beat")):
                hands = data["hidden"][rows].reshape(len(rows), 3, 54).sum(-1)
                count["belief"] = int(hands.sum())
                seats = (hands > 0).sum(-1)
                count["rank_count"] = int(seats.sum())
                if "can_beat" in heads:
                    starts = data["cand_start"][rows]
                    sizes = data["cand_count"][rows]
                    passes = data["cand"][:, int(gd.ACT_TYPE)]
                    k = self.config.can_beat_candidates
                    picked = [min(k, n - (passes[s:s+n] > .5).sum()) for s, n in zip(starts, sizes)]
                    count["can_beat"] = int(np.dot(seats * play, picked))
            counts.append(count)
        for length, i in owners.values():
            counts[i]["next"] += length
        total = sum(map(len, chunks))
        totals = {k: max(1, sum(c[k] for c in counts)) for k in counts[0]}
        return [{k: n * total / (totals[k] * len(rows)) for k, n in c.items()}
                for rows, c in zip(chunks, counts)]

    def _accumulate_chunks(self, rows: np.ndarray, scale: float = 1.0, *,
                           prepared: PreparedInputs | None = None,
                           branch_pairs_per_row: float | None = None) -> dict[str, torch.Tensor]:
        """Forward and backward over ``rows``, splitting into match microbatches when configured."""
        # A replay reuses its output storage. Restrict it to the path where
        # backward finishes before the next forward, including across chunks.
        loss = self.minibatch_loss
        if self.learner_graphs is not None:
            loss = partial(loss, graphs=self.learner_graphs)
        chunks = self._chunks(rows)
        overlap = None if self.config.paired_branch_points else getattr(self, "router_overlap", None)
        if branch_learning(self.config):
            if branch_pairs_per_row is None:
                branch_pairs_per_row = self.branch_pairs(rows) / len(rows)
            loss = partial(loss, branch_pairs_per_row=branch_pairs_per_row)
        self.microbatches += len(chunks)
        if len(chunks) == 1:
            terms = loss(rows, value_backward_scale=scale, prepared=prepared)
            objective = terms["policy_total"] if scale == 1.0 else scale * terms["policy_total"]
            if overlap is None:
                objective.backward()
            else:
                with overlap.watch():
                    objective.backward()
            self.learn_mark("backward")
            return terms
        # Keep advantage normalization over the full minibatch when single-process
        # microbatching runs (DDP sets advantage_moments across ranks beforehand).
        own_moments = self.advantage_moments is None
        if own_moments and len(rows) > 1:
            advantage = self.buffer.advantage[rows].astype(np.float64)
            self.advantage_moments = (float(advantage.mean()), float(advantage.std(ddof=1)))
        total_rows = float(len(rows))
        combined: dict[str, torch.Tensor] = {}
        try:
            weights = self._chunk_weights(chunks) if self.config.microbatch_adaptive else None
            for i, chunk in enumerate(chunks):
                weight = float(len(chunk)) / total_rows
                chunk_scale = scale * weight
                terms = loss(chunk, value_backward_scale=chunk_scale, prepared=prepared,
                             chunk_weights=weights[i] if weights else None)
                prepared = None
                objective = chunk_scale * terms["policy_total"]
                if overlap is not None and i == len(chunks) - 1:
                    with overlap.watch(accumulated=True):
                        objective.backward()
                else:
                    objective.backward()
                self.learn_mark("backward")
                for key, value in terms.items():
                    if key in ("policy_total", "value_total"):
                        continue
                    detached = value.detach()
                    if key == "ratio_deviation":
                        combined[key] = (torch.maximum(combined[key], detached)
                                         if key in combined else detached)
                    elif key in ("aux_coefficient", "branch_coefficient", "teaching_coefficient"):
                        combined[key] = detached
                    else:
                        combined[key] = (combined[key] + weight * detached
                                         if key in combined else weight * detached)
        finally:
            if own_moments:
                self.advantage_moments = None
        return combined

    @precision.trainer_precision
    def backward_minibatch(self, rows: np.ndarray | None, totals: np.ndarray | None = None, *,
                           prepared: PreparedInputs | None = None
                           ) -> dict[str, torch.Tensor] | None:
        """Loss terms of ``rows`` with their gradients accumulated."""
        assert rows is not None
        return self._accumulate_chunks(rows, scale=1.0, prepared=prepared)

    def reduce_gradients(self, real: bool) -> int:
        """Number of minibatches in the gradient about to be applied (0 skips the step)."""
        return 1

    def collective(self) -> bool:
        """Whether learning runs collectives, so every step happens on every rank."""
        return False

    @precision.trainer_precision
    @learner_only
    def learn(self) -> dict[str, Any]:
        if not self.config.learner_reuse_labels or self.config.epochs < 2:
            return self._learn()
        # A row index is meaningful only inside this finalized learner buffer.
        # Never keep future public outcomes for collection or a new update.
        self._play_label_cache: dict[Callable, np.ndarray] | None = {}
        try:
            return self._learn()
        finally:
            self._play_label_cache = None

    def reduce_critic(self, rows: int) -> int:
        return rows

    def _critic_step(self, batch: tuple | None, parameters: tuple) -> int:
        self.critic_optimizer.zero_grad(set_to_none=True)
        n = len(batch[-1]) if batch is not None else 0
        if n:
            backward_rows(self.critic, batch, self.device, self.config.value_coef)
        if not self.reduce_critic(n):
            return 0
        torch.nn.utils.clip_grad_norm_(parameters, self.config.grad_clip,
                                       error_if_nonfinite=True)
        self.critic_optimizer.step()
        return 1

    def _learn(self) -> dict[str, Any]:
        cfg = self.config
        phases = CollectStats()
        mark = self.learn_mark = PhaseTimer(phases, self.device, cfg.profile_learn)
        stats, samples = self.learn_summary()
        self.microbatches = 0
        self.buffer.candidate_swaps = 0
        stats["learn_phase_seconds"] = phases.phase_seconds
        paired = getattr(self, "paired", None)
        if paired is not None:
            self.paired = None
            stats.update(paired_branch_seconds=paired.seconds, paired_branch_var_ratio=None,
                         paired_branch_points=0)
        mark("values_and_gae")
        if samples == 0 and not self.collective():
            return stats
        # Loss terms and gradient norms stay on the device until one transfer per
        # minibatch, which also carries the finiteness check before the step.
        # Each value is the same FP32 number the per-term float() reads gave, and
        # the totals add them in the same order in double precision.
        keys = [key for key in self.STAT_KEYS
                if key not in ("actor_grad_norm", "encoder_grad_norm", "critic_grad_norm")]
        totals = {key: 0.0 for key in self.STAT_KEYS}
        count = steps = 0
        from train.history_gradients import ActorGradientClipper
        clip_actor = ActorGradientClipper(self.actor.parameters(), self.actor.stream.parameters())
        from train.history_clip_graph import clip_critic
        critic_params = tuple(self.critic.parameters())
        q_params = len(tuple(self.critic.cv_head.parameters())) if cfg.q_cv else 0
        clip_graph = None
        fixed = getattr(self, "shared_reducer", None) is not None
        if cfg.learner_clip_graph:
            from train.history_clip_graph import GradientClipGraph
            clip_graph = GradientClipGraph(clip_actor, critic_params, cfg.grad_clip, q_params=q_params,
                                           fixed_grads=fixed, graph_pool=self.collector.graph_pool)
        adam_graph = None
        shared_adam = getattr(self, "shared_adam", None)
        if cfg.learner_adam_graph:
            from train.history_adam_graph import AdamStepGraph
            adam_graph = AdamStepGraph(self.actor_optimizer, self.critic_optimizer,
                                       fixed_grads=fixed or clip_graph is not None,
                                       graph_pool=self.collector.graph_pool)
        actor_epochs = cfg.actor_epochs or cfg.epochs
        critic_epochs = cfg.critic_epochs or cfg.epochs
        # Reuse the last permutation, including DDP padding, without consuming actor RNG.
        extra_batches = []
        for epoch in range(actor_epochs):
            prepared = None
            for rows, moments, following in self._batch_schedule(samples):
                if epoch == actor_epochs - 1 and critic_epochs > actor_epochs:
                    extra_batches.append(rows)
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)
                mark("minibatch_setup")
                if paired is not None and paired.roots:
                    paired.backward(self, stats)
                    paired = None
                terms = self.backward_minibatch(rows, moments, prepared=prepared)
                prepared = None
                if following is not None:
                    # Host packing can overlap queued backward kernels. The single
                    # upload is ordered on this stream. Both networks wait for step().
                    first = self._chunks(following)[0]
                    prepared = self._prepare_inputs(first)
                    mark("batch_and_upload")
                reduced = self.reduce_gradients(terms is not None)
                mark("gradient_reduce")
                if reduced == 0:
                    continue
                # Reuse the actor's tensor norms for encoder diagnostics; retain
                # their original order and the existing FP32 overflow guard.
                if clip_graph is not None:
                    actor, critic, encoder = clip_graph()
                else:
                    actor, encoder = clip_actor(cfg.grad_clip)
                    critic = clip_critic(critic_params, cfg.grad_clip, q_params)
                present = [key for key in keys if terms is not None and key in terms]
                # clip_grad_norm_ returns a CPU zero when a module has no gradient.
                host = torch.stack([value.detach().to(self.device, torch.float32) for value in
                                    (actor, critic, *encoder,
                                     *(terms[key] for key in present))]).tolist()
                actor, critic = host[0], host[1]
                if not (math.isfinite(actor) and math.isfinite(critic)):
                    raise FloatingPointError("non-finite gradient; stopping before the step")
                mark("norms_clip_and_stats")
                if adam_graph is None:
                    self.actor_optimizer.step()
                    if epoch < critic_epochs:
                        self.critic_optimizer.step()
                elif shared_adam is not None:
                    shared_adam.step(adam_graph)
                else:
                    adam_graph.step()
                mark("optimizer")
                steps += 1
                if terms is None:
                    continue
                encoder_total = 0.0
                for value in host[2:2 + len(encoder)]:
                    encoder_total += value
                for key, value in zip(present, host[2 + len(encoder):]):
                    totals[key] += value
                totals["actor_grad_norm"] += actor
                totals["encoder_grad_norm"] += math.sqrt(encoder_total)
                totals["critic_grad_norm"] += critic
                count += 1
        if extra_batches or cfg.critic_replay_updates:
            extra_steps = 0
            data = self.buffer.compact()
            for _ in range(critic_epochs - actor_epochs):
                for rows in extra_batches:
                    batch = None if rows is None else (
                        data["obs"][rows], data["hidden"][rows],
                        self.critic_seats(rows), self.buffer.returns[rows])
                    extra_steps += self._critic_step(batch, critic_params)
            for batch in self.critic_history:
                extra_steps += self._critic_step(batch, critic_params)
            if cfg.critic_replay_updates:
                self.critic_history.remember(self.buffer, self.critic_seats(self.buffer.samples))
            stats["critic_only_steps"] = extra_steps
        # Every rank took the same optimizer steps; snapshot decisions use this count.
        if clip_graph is not None:
            stats["clip_graph_counts"] = {"replay": clip_graph.replays,
                                          "eager": steps - clip_graph.replays}
        if adam_graph is not None:
            stats["adam_graph_counts"] = {"replay": adam_graph.replays,
                                          "eager": steps - adam_graph.replays}
            if shared_adam is not None:
                stats["adam_graph_counts"]["eager"] -= shared_adam.received
                stats["adam_graph_counts"]["received"] = shared_adam.received
                stats["adam_graph_counts"]["shared"] = shared_adam.shared
        if self.learner_graphs is not None:
            stats["learner_graph_counts"] = dict(self.learner_graphs.counts)
            self.learner_graphs.counts.clear()
        stats["minibatches"] = steps
        stats["microbatches"] = self.microbatches
        if cfg.balance_candidates:
            stats["candidate_swaps"] = self.buffer.candidate_swaps
        if self.collective():
            stats["local_minibatches"] = count
        if count:
            for key in self.STAT_KEYS:
                stats[key] = totals[key] / count
        self.progress["samples"] += samples
        return stats
