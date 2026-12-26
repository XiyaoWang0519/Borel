"""Full legal-candidate scoring, with separate router and fusion implementations.

These functions only use layers registered on the actor. Optional heads read
the features selected by the learner and never feed their predictions back
into the policy logits.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_candidates import candidate_context
from train.history_grid import GridContext
from train.history_rank_encoder import candidate_rank_addon

if TYPE_CHECKING:
    from train.history_model import HistoryActor


class Predictions(NamedTuple):
    """Optional training outputs. An ordinary policy call allocates none."""

    response: bool
    response_rows: Tensor | None
    lead_rows: Tensor | None
    lead_out: list | None
    beat_select: Callable[[Tensor], Tensor] | None
    beat_out: list | None
    value_rows: Tensor | None
    value_out: list | None

    def selected(self, actor: HistoryActor, logits: Tensor, gather: Callable[[Tensor], Tensor]) -> None:
        """Read the requested beat and branch rows after scoring every move."""
        if self.beat_select is not None:
            picked = self.beat_select(logits)
            self.beat_out.append((picked, actor.can_beat_head(gather(picked))))
        if self.value_rows is not None:
            self.value_out.append(actor.branch_head(gather(self.value_rows)).squeeze(-1))


def router_core(actor: HistoryActor, state: Tensor, cand: Tensor, offsets: Tensor,
                rows: Tensor, obs: Tensor | None, rank_tokens: Tensor | GridContext | None,
                need_features: bool) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Complete action tower and router. Sparse auxiliary labels stay with the caller."""
    if actor.factor_scorer_input:
        raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
    cand = cand.float()
    actions = actor.action_tower(actor.candidate_features(cand, rows, obs))
    slots = None
    exchange = None
    if actor.grid is not None:
        if not isinstance(rank_tokens, GridContext):
            raise ValueError("belief grid requires the matching GridContext")
        context = rank_tokens
        slots = context.slots
        rank_tokens = actor.grid.rank_tokens(slots)

        def exchange(index: int, board: Tensor) -> Tensor:
            nonlocal slots
            board, slots = actor.grid.exchange(index, board, slots, context)
            return board

    addon = (
        candidate_rank_addon(
            actor.cand_rank_proj(rank_tokens), rows, cand, actor.cand_rank_norm, actor.cand_rank_gate
        )
        if actor.config.candidate_rank_readout
        else None
    )
    result = actor.candidate_router(
        state,
        actions,
        rows,
        return_features=need_features,
        offsets=offsets,
        use_triton=actor.candidate_router_triton,
        cand_addon=addon,
        exchange=exchange,
    )
    logits, x_out = result if need_features else (result, None)
    return logits, x_out, slots


def router_outputs(
    actor: HistoryActor,
    state: Tensor,
    cand: Tensor,
    offsets: Tensor,
    rows: Tensor,
    obs: Tensor | None,
    rank_tokens: Tensor | GridContext | None,
    teaching_out: list | None,
    heads: Predictions | None,
) -> tuple[Tensor, Tensor | None]:
    """Route all candidates through the board, exchanging private grid slots when present."""
    logits, x_out, slots = actor.router_core(state, cand, offsets, rows, obs, rank_tokens,
                                              heads is not None)
    if teaching_out is not None:
        teaching_out.append(actor.teaching_head(slots))
    response = None
    if heads is not None:
        if heads.lead_rows is not None:
            heads.lead_out.append(actor.lead_head(x_out[heads.lead_rows]))
        heads.selected(actor, logits, x_out.__getitem__)
        if heads.response:
            response = actor.response_head(
                x_out if heads.response_rows is None else x_out[heads.response_rows]
            )
    return logits, response


def fusion_outputs(
    actor: HistoryActor,
    state: Tensor,
    cand: Tensor,
    rows: Tensor,
    obs: Tensor | None,
    heads: Predictions | None,
) -> tuple[Tensor, Tensor | None]:
    """Score the concatenated features or factor their first linear projection."""
    actions = actor.action_tower(actor.candidate_features(cand, rows, obs))
    context = candidate_context(actions, rows, len(state)) if actor.config.candidate_context else None

    def assemble_fused(indices: Tensor | None = None) -> Tensor:
        if indices is None:
            if context is not None:
                return torch.cat((state[rows], actions, context[rows]), dim=-1)
            return torch.cat((state[rows], actions), dim=-1)
        sel_rows = rows[indices]
        if context is not None:
            return torch.cat((state[sel_rows], actions[indices], context[sel_rows]), dim=-1)
        return torch.cat((state[sel_rows], actions[indices]), dim=-1)

    response = None
    if actor.factor_scorer_input:
        # Project the shared per-decision columns once; [candidates,
        # fused_width] is never built. Heads that read a few candidates
        # (lead, chosen-only response) get just those rows.
        state_width = actor.config.state_width
        action_width = actor.config.action_width

        def factored_stack(stack: nn.Sequential) -> Tensor:
            """``stack(fused)`` over every candidate, its first Linear split
            into the per-decision and per-candidate columns of ``fused``."""
            first = stack[0]
            per_decision = F.linear(state, first.weight[:, :state_width], first.bias)
            if context is not None:
                per_decision = per_decision + F.linear(
                    context, first.weight[:, state_width + action_width :]
                )
            hidden = per_decision[rows] + F.linear(
                actions, first.weight[:, state_width : state_width + action_width]
            )
            for layer in stack[1:]:
                hidden = layer(hidden)
            return hidden

        if heads is not None:
            chosen_fused = None
            if heads.lead_rows is not None:
                chosen_fused = assemble_fused(heads.lead_rows)
                heads.lead_out.append(actor.lead_head(chosen_fused))
            if heads.response:
                if heads.response_rows is None:
                    response = actor.response_head[1](factored_stack(actor.response_head[0]))
                elif heads.response_rows is heads.lead_rows and chosen_fused is not None:
                    response = actor.response_head(chosen_fused)
                else:
                    response = actor.response_head(assemble_fused(heads.response_rows))
        logits = actor.fusion[1](factored_stack(actor.fusion[0])).squeeze(-1)
        if heads is not None:
            heads.selected(actor, logits, assemble_fused)
    else:
        fused = assemble_fused()
        if heads is not None:
            if heads.lead_rows is not None:
                heads.lead_out.append(actor.lead_head(fused[heads.lead_rows]))
            if heads.response:
                response = actor.response_head(
                    fused if heads.response_rows is None else fused[heads.response_rows]
                )
        logits = actor.fusion(fused).squeeze(-1)
        if heads is not None:
            heads.selected(actor, logits, fused.__getitem__)
    return logits, response
