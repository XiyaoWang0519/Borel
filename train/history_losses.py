"""PPO objectives for one prepared history minibatch.

The actor sees only public history and its own observations. Private cards
are confined to the value network and supervision targets. An optional early
critic backward releases its intermediates before the actor forward.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import gd
import numpy as np
import torch
from torch.nn import functional as F

from train import history_exploration as exploration
from train.common.buffer import TrainingBatch
from train.common.inputs import DecisionInputs
from train.common.segments import segment_entropy, segment_log_softmax
from train.history_aux import (belief_loss, can_beat_loss, lead_loss, next_token_loss,
                               outcome_loss, rank_count_loss)
from train.history_branch import branch_batch, branch_loss
from train.history_config import HistoryPPOConfig
from train.history_rank_encoder import rank_features
from train.history_round_summary import RoundNextTargets

if TYPE_CHECKING:
    from train.history_learner import HistoryLearner
    from train.history_learner_graphs import LearnerGraphs
    from train.history_model import HistoryActor


class PreparedInputs(NamedTuple):
    rows: np.ndarray
    batch: TrainingBatch
    play: np.ndarray | None


def branch_learning(config: HistoryPPOConfig) -> bool:
    """Branch labels are collected and their loss is on."""
    return config.branch_points > 0 and config.branch_coef > 0


def response_loss(prediction: torch.Tensor, targets: torch.Tensor,
                  play_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Score the opponent response only on executed Play actions."""
    if play_mask is not None:
        prediction, targets = prediction[play_mask], targets[play_mask]
    if len(targets):
        response_stats = {
            "response_loss": F.cross_entropy(prediction, targets),
            "response_accuracy": (prediction.argmax(-1) == targets).float().mean(),
            "response_event_fraction": (targets != 0).float().mean()}
    else:   # no Play row: a zero loss that keeps the graph
        zero = prediction.float().sum() * 0.0
        response_stats = {"response_loss": zero,
                          "response_accuracy": zero.detach(),
                          "response_event_fraction": zero.detach()}
    return response_stats


def clipped_surrogate(log_prob: torch.Tensor, old: torch.Tensor, advantage: torch.Tensor,
                      clip: float, moments: tuple[float, float] | None
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the surrogate loss, ratio and log ratio without detaching the policy."""
    log_ratio = log_prob - old
    ratio = log_ratio.exp()
    if moments is not None:   # data parallel: the cross-rank minibatch
        advantage = (advantage - moments[0]) / (moments[1] + 1e-8)
    elif len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    clipped = torch.minimum(ratio * advantage,
                            ratio.clamp(1 - clip, 1 + clip) * advantage)
    surrogate = -clipped.mean()
    return surrogate, ratio, log_ratio


def critic_loss(learner: HistoryLearner, batch: TrainingBatch,
                shared_rank: tuple[torch.Tensor, ...] | None,
                value_backward_scale: float | None
                ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
    """Evaluate V or the chosen Q and optionally accumulate scaled gradients."""
    cfg = learner.config
    inputs, chosen, row = batch.inputs, batch.chosen, batch.fields
    critic_targets = [] if cfg.critic_teaching else None
    if cfg.q_cv:
        feature = learner.critic.rank_encoder(
            inputs.obs, row["hidden"], row.get("critic_seats"),
            targets=critic_targets, precomputed=shared_rank)
        value_pred = learner.critic.head(feature).flatten()
        delta = learner.critic.cv_delta(feature, inputs.obs, inputs.cand[chosen],
                                        torch.arange(len(chosen), device=chosen.device))
        q_loss = F.mse_loss(value_pred.detach() + delta, row["returns"])
    elif cfg.vrpo:
        value_pred = learner.critic.forward_chosen(
            inputs.obs, row["hidden"], inputs.cand[chosen], row.get("critic_seats"),
            precomputed_rank_features=shared_rank)
    elif critic_targets is not None or shared_rank is not None:
        value_pred = learner.critic(
            inputs.obs, row["hidden"], row.get("critic_seats"),
            targets=critic_targets, precomputed_rank_features=shared_rank)
    else:
        value_pred = learner.critic(inputs.obs, row["hidden"], row.get("critic_seats"))
    value_loss = F.mse_loss(value_pred, row["returns"])
    value_total = cfg.value_coef * value_loss
    if cfg.q_cv:
        value_total = value_total + q_loss
        row["q_cv_loss"] = q_loss.detach()
    if value_backward_scale is not None:
        learner.learn_mark("forward")
        (value_total if value_backward_scale == 1.0 else value_backward_scale * value_total).backward()
        learner.learn_mark("backward")
        value_loss, value_total = value_loss.detach(), value_total.detach()
        del value_pred
    return value_loss, value_total, critic_targets


def minibatch_loss(learner: HistoryLearner, prepared: PreparedInputs, *,
                   graphs: LearnerGraphs | None, branch_pairs_per_row: float | None,
                   value_backward_scale: float | None, chunk_weights: dict[str, float] | None = None) -> dict[str, torch.Tensor]:
    """Compute the same loss terms for eager, prefetched and graph-backed batches."""
    cfg = learner.config
    predict = cfg.response_mode != "none"
    rows = prepared.rows
    batch = prepared.batch
    inputs, chosen, row = batch.inputs, batch.chosen, batch.fields
    inputs.learner_graphs = graphs
    shared_rank = None
    rank_encoder = learner.actor.rank_encoder
    # Rank graph replay takes the original observation and owns its feature extraction.
    if (graphs is None and rank_encoder is not None and learner.actor.config.private_obs_mode == "full"
            and getattr(learner.critic, "rank_encoder", None) is not None):
        shared_rank = rank_features(inputs.obs.float(), rank_encoder.card_index,
                                    rank_encoder.global_index)
    value_loss, value_total, critic_targets = critic_loss(
        learner, batch, shared_rank, value_backward_scale)

    inputs.candidate_rows = inputs.rows  # shared by the router, log-softmax and entropy
    play_mask = row["play_row"].bool() if "play_row" in row else None
    response_stats = {}
    aux_stats = {}
    aux_branch = {}
    heads = learner.actor.aux_head_names
    teaching = [] if cfg.critic_teaching else None
    if not predict and not heads and teaching is None:
        all_log_probs = learner.actor.candidate_log_probs(inputs, precomputed_rank_features=shared_rank)
    else:
        encoded_streams: list = []
        rank_out = learner.actor.rank_out()
        state = learner.actor.decision_states(
            None, inputs, encoded_streams if heads else None,
            rank_out=rank_out, precomputed_rank_features=shared_rank)
        chosen_only = cfg.learner_chosen_response
        lead_logits: list = []
        beat_out: list = []
        beat_select = (learner.can_beat_selector(inputs, chosen, prepared.play)
                       if "can_beat" in heads else None)
        value_out: list = []
        value_rows = pairs = None
        if branch_learning(cfg):
            flat, *pairs = branch_batch(rows, learner.buffer.compact()["cand_count"][rows],
                                        learner.buffer.branch_labels)
            value_rows = torch.as_tensor(flat, device=inputs.cand.device)
            pairs = [torch.as_tensor(a, device=inputs.cand.device) for a in pairs]
        logits, response = learner.actor.candidate_outputs(
            state, inputs.cand, inputs.offsets, predict=predict,
            response_rows=chosen if (predict and chosen_only) else None, rows=inputs.rows,
            obs=inputs.obs, lead_rows=chosen if "lead" in heads else None,
            teaching_out=teaching, lead_out=lead_logits, rank_tokens=learner.actor.rank_tokens(rank_out),
            beat_select=beat_select, beat_out=beat_out if beat_select else None,
            value_rows=value_rows, value_out=value_out if value_rows is not None else None)
        all_log_probs = segment_log_softmax(logits, inputs.rows, inputs.decisions)
        if value_rows is not None:
            aux_branch = branch_loss(value_out[0], *pairs, len(rows),
                                     pairs_per_row=branch_pairs_per_row)
            aux_branch["branch_coefficient"] = aux_branch["branch_loss"].new_tensor(
                learner.branch_coefficient()).detach()
        if predict:
            prediction = response if chosen_only else response[chosen]
            response_stats = response_loss(prediction, row["response_target"], play_mask)
        if heads:
            lead = lead_logits[0] if lead_logits else None
            if lead is not None and play_mask is not None:
                lead = lead[play_mask]
                row = {**row, "lead_target": row["lead_target"][play_mask]}
            beat = None
            if beat_out:
                picked, beat_logits = beat_out[0]
                beat = (beat_logits, learner.can_beat_labels(inputs, row, picked))
            aux_stats = learner.auxiliary_losses(state, inputs, row, encoded_streams, lead, beat)
    log_prob = all_log_probs[chosen]
    entropy = segment_entropy(all_log_probs, inputs.rows, inputs.decisions)
    old = row["logp"]
    advantage = row["advantage"]
    surrogate, ratio, log_ratio = clipped_surrogate(
        log_prob, old, advantage, cfg.clip, learner.advantage_moments)
    mean_entropy = entropy.mean()
    explore = {}
    if exploration.weighting(cfg):
        weight = exploration.entropy_weights(all_log_probs, inputs.rows, inputs.decisions, cfg,
                                             learner.entropy_stage(), row.get("entropy_relaxed"))
        explore = exploration.weighted_entropy(entropy, weight)
        policy_total = surrogate - cfg.entropy * explore["entropy_weighted"]
    else:
        policy_total = surrogate - cfg.entropy * mean_entropy
    if chunk_weights is not None:
        for name, factor in chunk_weights.items():
            stats = response_stats if name == "response" else aux_stats
            for key in stats:
                if key.startswith(name + "_") and key != "can_beat_labels_per_row":
                    stats[key] = stats[key] * factor
        if heads:
            aux_stats["aux_loss"] = sum((aux_stats[name + "_loss"] for name in heads
                                         if name != "branch"), state.new_zeros(()))
    if cfg.q_cv:
        aux_stats["q_cv_loss"] = row["q_cv_loss"]
        if cfg.q_cv_alpha_current:
            from train.q_control_variate import current_loss
            control = current_loss(all_log_probs, chosen, row["cand_probs"], row["cv_d"])
            policy_total = policy_total + cfg.q_cv_alpha_current * control
            aux_stats["q_cv_current_loss"] = control.detach()
    if cfg.snapshot_static_aux and cfg.snapshot_static_aux_weight:
        static = snapshot_losses(learner, rows)
        aux_stats.update(static)
        if static:
            weight = cfg.snapshot_static_aux_weight * learner.aux_coefficient()
            policy_total = policy_total + weight * sum(static.values())
    if response_stats:
        policy_total = policy_total + cfg.response_coef * response_stats["response_loss"]
    if "aux_loss" in aux_stats:
        policy_total = policy_total + aux_stats["aux_coefficient"] * aux_stats["aux_loss"]
    if aux_branch:
        policy_total = policy_total + aux_branch["branch_coefficient"] * aux_branch["branch_loss"]
    if teaching is not None:
        loss = F.mse_loss(teaching[0], critic_targets[0])
        warmup = max(1, cfg.teaching_warmup_updates)
        weight = 0.10 * min(1.0, (learner.progress["teaching_updates"] + 1) / warmup)
        policy_total = policy_total + weight * loss
        aux_stats.update(teaching_loss=loss, teaching_coefficient=loss.new_tensor(weight))
    with torch.no_grad():
        delta = ratio - 1
        approx_kl = (delta - log_ratio).mean()
        deviation = delta.abs()
        clip_fraction = (deviation > cfg.clip).float().mean()
        ratio_deviation = deviation.max()
    learner.learn_mark("forward")
    return {"policy_total": policy_total, "value_total": value_total,
            "policy_loss": surrogate, "value_loss": value_loss, "entropy": mean_entropy,
            "approx_kl": approx_kl, "clip_fraction": clip_fraction,
            "ratio_deviation": ratio_deviation, **response_stats, **aux_stats, **aux_branch,
            **explore}


def round_levels(obs: torch.Tensor) -> torch.Tensor:
    """The round's level rank of each observation (public)."""
    start = int(gd.OBS_LEVELS)
    return obs[:, start:start + 13].argmax(-1)


def auxiliary_losses(actor: HistoryActor, coefficient: float, state: torch.Tensor,
                     inputs: DecisionInputs, row: dict[str, torch.Tensor], encoded_streams: list,
                     lead_logits: torch.Tensor | None,
                     beat: tuple[torch.Tensor, torch.Tensor] | None) -> dict[str, torch.Tensor]:
    """The configured heads' losses and diagnostics (train/history_aux.py);
    ``aux_loss`` is their sum and ``aux_coefficient`` this update's weight."""
    heads = actor.aux_head_names
    stats: dict[str, torch.Tensor] = {}
    total = state.new_zeros(())
    if "next" in heads:
        if not encoded_streams:
            raise RuntimeError("the next-token head needs the encoded streams")
        s = inputs.streams
        parts = []
        for encoded, group in encoded_streams:
            if isinstance(group, RoundNextTargets):
                # Round-summary actor: every encoded round predicts its own events
                # (position s of a round has seen that round's first s events);
                # ``valid`` is cut to the events some decision of the minibatch reads.
                logits = actor.next_logits(encoded[:, :group.tokens.shape[1]])
                parts.append((logits.reshape(-1, logits.shape[-1]),
                              group.tokens.reshape(-1, group.tokens.shape[-1]),
                              group.valid.reshape(-1)))
                continue
            # Positions up to each match's longest cited prefix count (the tokens
            # some decision of the minibatch read), so the loss is the same set
            # of positions whether or not the learner encodes in length groups.
            if group is None:
                tokens, lengths = s.tokens, s.lengths
                cited = torch.zeros_like(lengths).scatter_reduce(
                    0, inputs.match_index, inputs.prefix, reduce="amax")
            else:
                n = group.tokens
                tokens = s.tokens[group.matches, :n]
                lengths = s.lengths[group.matches].clamp(max=n)
                cited = torch.zeros_like(lengths).scatter_reduce(
                    0, group.local_match, inputs.prefix[group.rows], reduce="amax")
            count = tokens.shape[1]
            # Position s has seen s tokens and predicts token s; positions at or
            # past a stream's length are padding.
            limit = torch.minimum(lengths, cited)
            valid = torch.arange(count, device=tokens.device)[None] < limit[:, None]
            logits = actor.next_logits(encoded[:, :count])
            parts.append((logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1, tokens.shape[-1]),
                          valid.reshape(-1)))
        # A single encoded group is already flat and contiguous. Avoid
        # cloning its logits, labels and mask just to concatenate one part.
        next_inputs = (parts[0] if len(parts) == 1 else
                       tuple(torch.cat([part[i] for part in parts]) for i in range(3)))
        stats.update(next_token_loss(*next_inputs))
        total = total + stats["next_loss"]
    if "belief" in heads:
        stats.update(belief_loss(actor.belief_logits(state), row["hidden"]))
        total = total + stats["belief_loss"]
    if "outcome" in heads:
        stats.update(outcome_loss(actor.outcome_value(state), row["outcome_target"]))
        total = total + stats["outcome_loss"]
    if "lead" in heads:
        if lead_logits is None:
            raise RuntimeError("the lead head needs the executed candidates' logits")
        stats.update(lead_loss(lead_logits, row["lead_target"]))
        total = total + stats["lead_loss"]
    if "rank_count" in heads:
        stats.update(rank_count_loss(actor.rank_count_logits(state), row["hidden"],
                                     round_levels(inputs.obs)))
        total = total + stats["rank_count_loss"]
    if "can_beat" in heads:
        if beat is None:
            raise RuntimeError("the can_beat head needs the picked candidates' logits")
        stats.update(can_beat_loss(*beat))
        labelled = (beat[1][..., 0] >= 0).sum().to(state.dtype)
        stats["can_beat_labels_per_row"] = labelled / max(len(state), 1)
        total = total + stats["can_beat_loss"]
    stats["aux_loss"] = total
    stats["aux_coefficient"] = state.new_tensor(coefficient)
    return stats


def snapshot_losses(learner: HistoryLearner, rows: np.ndarray) -> dict[str, torch.Tensor]:
    """Replay only public prefixes and own observations for snapshot play rows."""
    keys, _ = learner.buffer._group_rows(rows)
    groups = [learner.static_matches[k] for k in keys if k in learner.static_matches]
    if not groups:
        return {}
    cfg, actor = learner.config, learner.actor
    summary = (cfg.round_summary_tokens, cfg.max_rounds) if cfg.round_summary_tokens else None
    batch = learner.collector.static_buffer.training_batch(
        np.concatenate(groups), learner.store, learner.device, fields=("hidden",),
        length_groups=cfg.learner_length_groups, width=cfg.width, round_summary=summary)
    state = actor.decision_states(None, batch.inputs)
    hidden = batch.fields["hidden"]
    stats = {}
    if "belief" in actor.aux_head_names:
        stats["snapshot_belief_loss"] = belief_loss(actor.belief_logits(state), hidden)["belief_loss"]
    if "rank_count" in actor.aux_head_names:
        stats["snapshot_rank_count_loss"] = rank_count_loss(
            actor.rank_count_logits(state), hidden, round_levels(batch.inputs.obs))["rank_count_loss"]
    return stats
