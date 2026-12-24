"""How private queries read a causal public prefix, with optional length grouping.

The actor owns projections and decoder layers. A group only encodes up to
its last visible token. Every query still has its individual prefix mask.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from train.common.inputs import DecisionInputs, StreamBatch
from train.history_decoder import extract_stream_pos, infer_decision_rounds
from train.history_round_summary import decode_round_states

if TYPE_CHECKING:
    from train.history_model import HistoryActor


def decode_decision_states(
    actor: HistoryActor,
    query: Tensor,
    encoded: Tensor | None,
    inputs: DecisionInputs,
    collect: list | None = None,
) -> Tensor:
    """Decode ``[n, width]`` base states through ``actor.private_decoder``."""
    if actor.round_summarizer is not None:
        return decode_round_states(actor, query, encoded, inputs, collect)
    if encoded is None and inputs.match_groups is not None:
        s = inputs.streams
        parts, rows = [], []
        for group in inputs.match_groups:
            n = group.tokens
            group_streams = StreamBatch(
                s.tokens[group.matches, :n],
                s.rounds[group.matches, :n],
                s.phases[group.matches, :n],
                s.lengths[group.matches].clamp(max=n),
                pos_seat=(s.pos_seat[group.matches, : n + 1] if s.pos_seat is not None else None),
                pos_round=(s.pos_round[group.matches, : n + 1] if s.pos_round is not None else None),
            )
            encoded_g = actor.encode_batch(group_streams)
            if collect is not None:
                collect.append((encoded_g, group))
            pos_seat_g, pos_round_g = extract_stream_pos(
                group_streams, encoded_g.shape[1], actor.config.max_rounds, encoded_g.device
            )
            round_g = infer_decision_rounds(
                None if inputs.round_index is None else inputs.round_index[group.rows],
                pos_round_g,
                group.local_match,
                inputs.prefix[group.rows],
            )
            parts.append(
                actor.private_decoder(
                    query[group.rows],
                    actor.attention_norm,
                    encoded_g,
                    pos_seat_g,
                    pos_round_g,
                    group.local_match,
                    inputs.prefix[group.rows],
                    inputs.seat[group.rows],
                    round_g,
                    batched_match_attention=actor.batched_match_attention,
                    rank=group.match_rank,
                    slots=group.match_slots,
                )
            )
            rows.append(group.rows)
        if not rows:
            return torch.zeros_like(query)
        return torch.zeros_like(query).index_copy(0, torch.cat(rows), torch.cat(parts))
    if encoded is None:
        encoded = actor.encode_batch(inputs.streams)
    if collect is not None:
        collect.append((encoded, None))
    pos_seat, pos_round = extract_stream_pos(
        inputs.streams, encoded.shape[1], actor.config.max_rounds, encoded.device
    )
    round_idx = infer_decision_rounds(inputs.round_index, pos_round, inputs.match_index, inputs.prefix)
    return actor.private_decoder(
        query,
        actor.attention_norm,
        encoded,
        pos_seat,
        pos_round,
        inputs.match_index,
        inputs.prefix,
        inputs.seat,
        round_idx,
        one_decision_per_stream=inputs.one_decision_per_stream,
        batched_private_attention=actor.batched_private_attention,
        wide_private_projection=actor.wide_private_projection,
        batched_match_attention=actor.batched_match_attention,
        rank=inputs.match_rank,
        slots=inputs.match_slots,
        cached_kv=inputs.streams.decoder_kv,
    )


def attend_encoded(
    actor: HistoryActor,
    query: Tensor,
    encoded: Tensor,
    match_index: Tensor,
    prefix: Tensor,
    one_decision_per_stream: bool,
    rank: Tensor | None = None,
    slots: int = 0,
) -> Tensor:
    """Each decision's attention over its encoded stream, positions ``<= prefix``."""
    keys, values = actor.project_keys_values(encoded)
    positions = torch.arange(encoded.shape[1], device=encoded.device)
    if actor.batched_private_attention and one_decision_per_stream and len(query) > 1:
        allowed = positions[None] <= prefix[:, None]
        return actor._attend_independent(query, keys, values, allowed)
    if actor.batched_match_attention and not one_decision_per_stream and len(query) > 1:
        return actor._attend_by_match(query, keys, values, match_index, prefix, rank, slots)
    attended = torch.empty_like(query)
    for b in range(encoded.shape[0]):
        if one_decision_per_stream:
            # The collector already knows this layout on the host.
            # Keep the same per-match attention shapes, avoiding a
            # device nonzero (and its CUDA synchronization) per row.
            rows = slice(b, b + 1)
        else:
            rows = (match_index == b).nonzero(as_tuple=True)[0]
            if not len(rows):
                continue
        allowed = positions[None] <= prefix[rows][:, None]
        attended[rows] = actor._attend(query[rows], keys[b : b + 1], values[b : b + 1], allowed)
    return attended


def attend_length_groups(
    actor: HistoryActor, query: Tensor, inputs: DecisionInputs, collect: list | None = None
) -> Tensor:
    """``attend_encoded`` per length group: each group's streams are encoded
    only as far as its decisions read (causal, so every visible position is
    exactly what the full-length encode gives) and padded only to the
    group's own longest. Same function; FP32 reduction order may differ."""
    s = inputs.streams
    parts, rows = [], []
    for group in inputs.match_groups:
        n = group.tokens
        encoded = actor.encode_stream(
            s.tokens[group.matches, :n],
            s.rounds[group.matches, :n],
            s.phases[group.matches, :n],
            s.lengths[group.matches].clamp(max=n),
        )
        if collect is not None:
            collect.append((encoded, group))
        parts.append(
            attend_encoded(
                actor,
                query[group.rows],
                encoded,
                group.local_match,
                inputs.prefix[group.rows],
                False,
                group.match_rank,
                group.match_slots,
            )
        )
        rows.append(group.rows)
    return torch.zeros_like(query).index_copy(0, torch.cat(rows), torch.cat(parts))
