"""Shared architecture constraints for new runs and stored policies."""
from __future__ import annotations

from typing import Any

AUX_HEADS = ("next", "belief", "outcome", "lead", "rank_count", "can_beat", "branch")
PRIVATE_OBS_MODES = ("full", "card_counter", "card_counter_tribute")
RESPONSE_MODES = ("none", "auxiliary")


def parse_aux_heads(spec: str) -> tuple[str, ...]:
    """``"next,belief"`` -> ``("next", "belief")`` in canonical order; "" -> ()."""
    names = [part.strip() for part in str(spec).split(",") if part.strip()]
    unknown = set(names) - set(AUX_HEADS)
    if unknown:
        raise ValueError(f"unknown auxiliary heads {sorted(unknown)}; choose from {AUX_HEADS}")
    return tuple(name for name in AUX_HEADS if name in names)


def canonical_aux_heads(spec: str) -> str:
    return ",".join(parse_aux_heads(spec))


def check_architecture(c: Any) -> None:
    """Architecture rules shared by ``HistoryPPOConfig`` (checked when a run is
    configured, without torch) and ``HistoryPolicyConfig`` (checked whenever a
    model is built or loaded). ``c`` has the fields of both."""
    if c.response_mode not in RESPONSE_MODES:
        raise ValueError("response_mode must be none or auxiliary")
    if c.private_decoder_layers < 0:
        raise ValueError("private_decoder_layers must not be negative")
    if c.private_query_slots < 1:
        raise ValueError("private_query_slots must be positive")
    if c.private_obs_mode not in PRIVATE_OBS_MODES:
        raise ValueError(f"private_obs_mode must be one of {PRIVATE_OBS_MODES}")
    if c.private_query_slots > 1 and c.private_decoder_layers < 1:
        raise ValueError("private_query_slots > 1 requires private_decoder_layers >= 1")
    if c.candidate_router_rounds < 0:
        raise ValueError("candidate_router_rounds must not be negative")
    if min(c.candidate_router_width, c.candidate_router_heads, c.candidate_router_slots) < 1:
        raise ValueError("candidate_router_width, candidate_router_heads and "
                         "candidate_router_slots must be positive")
    if c.candidate_router_width % c.candidate_router_heads:
        raise ValueError("candidate_router_width must be divisible by candidate_router_heads")
    if c.candidate_router_rounds > 0 and c.candidate_context:
        raise ValueError("candidate_router replaces candidate_context; disable candidate_context")
    if c.round_summary_tokens < 0 or c.round_summary_tokens % 4:
        raise ValueError("round_summary_tokens must be 0 (off) or a positive multiple of 4")
    if c.round_summary_tokens > 0:
        if c.private_decoder_layers < 1:
            raise ValueError("round_summary_tokens > 0 requires private_decoder_layers >= 1")
        if c.round_summary_layers < 1:
            raise ValueError("round_summary_layers must be positive")
    if c.private_rank_layers < 0:
        raise ValueError("private_rank_layers must not be negative")
    if c.private_rank_layers > 0:
        if c.private_hidden < 1:
            raise ValueError("private_rank_layers > 0 requires private_hidden > 0")
        if c.private_rank_width < 1 or c.private_rank_heads < 1:
            raise ValueError("private_rank_width and private_rank_heads must be positive")
        if c.private_rank_width % c.private_rank_heads:
            raise ValueError("private_rank_width must be divisible by private_rank_heads")
    if c.candidate_rank_readout and (c.private_rank_layers < 1 or c.candidate_router_rounds < 1):
        raise ValueError("candidate_rank_readout requires private_rank_layers > 0 and "
                         "candidate_router_rounds > 0")
    if c.grid_layers < 0 or c.grid_width < 1:
        raise ValueError("grid_layers must be nonnegative and grid_width positive")
    if c.grid_layers:
        if not (c.candidate_rank_readout and c.round_summary_tokens and c.candidate_afterstate
                and c.candidate_router_rounds == 4 and c.candidate_router_slots == 8):
            raise ValueError("grid_layers requires candidate_rank_readout, round summaries, "
                             "candidate_afterstate and four router rounds with eight slots")
        reviews = c.grid_reviews.split(",") if c.grid_reviews else []
        if not set(reviews) <= {"1", "2", "3"} or len(set(reviews)) != len(reviews):
            raise ValueError("grid_reviews must list unique rounds from 1,2,3 or be empty")
    if c.critic_teaching and (not c.grid_layers or not c.critic_rank_layers or c.vrpo):
        raise ValueError("critic_teaching requires a grid and structured value critic without VRPO")
    if c.critic_rank_layers < 0:
        raise ValueError("critic_rank_layers must not be negative")
    if c.critic_rank_layers > 0:
        if c.critic_rank_width < 1 or c.critic_rank_heads < 1:
            raise ValueError("critic_rank_width and critic_rank_heads must be positive")
        if c.critic_rank_width % c.critic_rank_heads:
            raise ValueError("critic_rank_width must be divisible by critic_rank_heads")
    if c.q_cv and (not c.critic_rank_layers or c.vrpo):
        raise ValueError("q_cv requires a structured value critic without VRPO")
    if c.vrpo and c.vrpo_q_width < 1:
        raise ValueError("vrpo_q_width must be positive")
