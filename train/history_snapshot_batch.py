"""Opt-in merged actor forward for the frozen snapshot seats of one vector step.

``HistoryCollector(batch_snapshot_policies=True)`` evaluates the decision rows
of every non-learner identity of a vector step in ONE batched actor call
instead of one call per identity. All resident snapshots are copies of the
learner architecture, so their decision-head weights (everything after the
public stream encoder) are stacked per identity into ``SnapshotHeads`` slots
so projections can run together across slots:

* Row-side layers (private MLP, seat embedding, query, output projection,
  feed-forward, layer norms) and candidate-side layers (action tower, fusion
  head) use a slot-padded layout ``[slots, rows or candidates, features]``
  with ``baddbmm`` against the stacked weights. Padded positions are zero
  inputs whose outputs are never read back. Candidate router actors keep the
  row-side layout and use bounded-padding buckets for candidate projections.
  Report and feedback attention run on real candidates across all identities.
* Attention reads each row's own public memory (the identity's
  ``cache.encode`` output, copied into one zero-padded ``[streams, T, width]``
  tensor). Key/value projections are folded into the query and the output:
  ``softmax(q . (W_k e + b_k)) = softmax((W_k^T q) . e)`` because
  ``q . b_k`` is constant over positions, and
  ``sum_t a_t (W_v e_t + b_v) = W_v (sum_t a_t e_t) + b_v`` because the
  weights sum to one. The same function as the per-identity path in FP32,
  with a different floating-point reduction order; it never materializes the
  ``[streams, T, 2 * width]`` key/value projection.

Acceptance tier 2 (same distribution, float-order noise). By default only
frozen snapshots are merged. With joint_learner, a separate slot holds the
current learner, refreshed after each weight update. Only learner rows enter
training. The public KV cache stays per identity.

Random stream: the per-identity path drew one ``torch.rand([n_g, K_g])`` per
identity, in identity order, after the learner. The merged sampler draws the
same shapes, in the same order, from the same generator into consecutive
slices of one buffer (``uniform_`` per identity: the operation ``torch.rand``
itself performs), so the generator consumption and every uniform are
unchanged; only the table they are added to carries float-order noise.
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from train.common import precision
from train.history_activation import activate
from train.history_candidate_router import report_attention as report_attention
from train.history_candidate_router import require_router_triton
from train.history_candidates import afterstate_features, candidate_context
from train.history_attention import private_sdpa
from train.history_decoder import (
    MAX_SUMMARY_ROUND,
    REL_SEAT_BUCKETS,
    _bias_indices,
    _compute_rel_buckets,
    _gather_attn_bias,
    infer_decision_rounds,
    mask_public_obs,
)
from train.history_grid import BeliefGrid, GridContext, _history_attend, attend
from train.common.segments import segment_log_softmax
from train.history_model import _gumbel_argmax
from train.history_rank_encoder import extract_cand_rank_weights, rank_field_stacked
from train.history_round_summary import summarize_stacked
from train.history_transfers import upload_arrays

# Keep the original import paths for the collector, caches and graph helpers.
from train.history_snapshot_layout import (
    LAYOUT_FIELDS as LAYOUT_FIELDS,
    MergedLayout,
    _pad,
    _resolve_stream_pad,
    _slot_layout,
    decoder_extra_arrays as decoder_extra_arrays,
    merged_layout as merged_layout,
)
from train.history_snapshot_router import (
    _CandBucket as _CandBucket,
    _merged_candidate_router,
    _plan_candidate_buckets as _plan_candidate_buckets,
)
from train.history_snapshot_weights import (
    RESERVED_SLOTS as RESERVED_SLOTS,
    SHRINK_SLACK as SHRINK_SLACK,
    SLOT_STEP as SLOT_STEP,
    SUMMARIZER_PREFIX,
    SnapshotHeads,
    _Slot as _Slot,
    _encoder_values as _encoder_values,
    _grid_modules as _grid_modules,
    _head_values as _head_values,
    _mlp_linears as _mlp_linears,
    _private_parameters as _private_parameters,
    _router_values as _router_values,
    _scorer_norms as _scorer_norms,
    _validate_decoder as _validate_decoder,
    _validate_grid as _validate_grid,
    _validate_rank_frontend as _validate_rank_frontend,
    encoder_parameters as encoder_parameters,
    head_parameters as head_parameters,
    head_signature as head_signature,
    step_buckets,
    validate_actor as validate_actor,
    validate_encoder as validate_encoder,
)


def _linear(x: Tensor, heads: SnapshotHeads, name: str, slots: int) -> Tensor:
    tensors = heads.by_span[slots]
    return precision.baddbmm(tensors[f"{name}_b"], x, tensors[f"{name}_w"])


def _norm(x: Tensor, heads: SnapshotHeads, name: str, slots: int, eps: float) -> Tensor:
    tensors = heads.by_span[slots]
    normalized = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return torch.addcmul(tensors[f"{name}_b"], normalized, tensors[f"{name}_w"])


def merged_summarize(heads: SnapshotHeads, slots: Sequence[int], memory: Tensor,
                     lengths: Tensor, pos_seat: Tensor, round_ids: Tensor, *,
                     check_pages: bool = False) -> Tensor:
    """Round summaries of finished rounds of several identities in one batched call.

    Entry ``i`` (encoded by the identity in slot ``slots[i]``) is ``memory[i]``
    ``[T + 1, width]`` with ``lengths[i]`` events, ``pos_seat[i]`` and 0-based round
    ``round_ids[i]``; returns ``[entries, K, width]``. The same function as that identity's
    ``RoundSummarizer`` (``summarize_stacked``), padded to ``[S, M]`` entries per slot.
    """
    cfg = heads.config
    if not heads.encoder or cfg.round_summary_tokens <= 0:
        raise ValueError("merged summaries need stacked round-summarizer weights")
    index_host, S, M = _slot_layout(slots)
    device = memory.device
    result = None
    if heads.summary_graph_enabled and not check_pages:
        from train.history_summary_graph import replay_summaries
        result = replay_summaries(heads, index_host, S, M, memory, lengths, pos_seat, round_ids)
        shape = (S, M, memory.shape[1])
        if result is not None and heads.summary_graph.checked.get(shape):
            return result
    if check_pages:
        # This first-use control must run at its real, unpadded event length.
        index, = upload_arrays((index_host,), device, pinned=True)
    else:
        index = torch.as_tensor(index_host, device=device)
    pad = lambda x: _pad(x, index, S * M).view(S, M, *x.shape[1:])
    values = {name[len(SUMMARIZER_PREFIX):]: tensor
              for name, tensor in heads.by_span[S].items() if name.startswith(SUMMARIZER_PREFIX)}
    out = summarize_stacked(values, pad(memory), pad(lengths), pad(pos_seat.long()),
                            pad(round_ids), heads=cfg.heads, tokens=cfg.round_summary_tokens,
                            layers=cfg.round_summary_layers, slope=cfg.negative_slope)
    eager = out.reshape(S * M, *out.shape[2:])[index]
    if result is not None:
        # BLAS can select different FP32 reductions by shape. Return the
        # original result on this first encounter and all mismatched shapes.
        equal = torch.equal(eager.view(torch.int32), result.view(torch.int32))
        heads.summary_graph.checked[shape] = equal
        heads.summary_graph_checks += 1
        heads.summary_graph_rejected += int(not equal)
    return eager


def _merged_decode_states(
    heads: SnapshotHeads,
    layout: MergedLayout,
    fields: dict[str, Tensor],
    memory: Tensor | None,
    query: Tensor,
    pos_seat: Tensor | None,
    pos_round: Tensor | None,
    group_slots: Sequence[int] | None,
    compact_kv: bool,
    decoder_kv=None,
) -> Tensor:
    """Stacked ``PrivateCrossDecoder`` forward across all active slots -> ``[S, M, width]``.

    ``decoder_kv`` (optional; ``history_paged_cache.PagedDecoderKV``) supplies each
    layer's cached ``(k, v)``, ``[streams, T, heads, depth]``, projected when the
    positions were encoded, instead of projecting every position of ``memory``
    again on every call. Same function; FP32 reduction-order noise only.
    """
    tensors, cfg = heads.by_span[layout.slots], heads.config
    S, M = layout.slots, layout.rows_per_slot
    width, heads_n = cfg.width, cfg.heads
    depth = width // heads_n
    rows = len(layout.rows)
    seq_len = memory.shape[1] if memory is not None else decoder_kv.size
    device = query.device

    if pos_seat is None:
        ps_all = torch.zeros((layout.streams, seq_len), device=device, dtype=torch.long)
    else:
        ps_all = pos_seat.to(device=device, dtype=torch.long)
        if ps_all.shape[1] > seq_len:
            ps_all = ps_all[:, :seq_len]
        elif ps_all.shape[1] < seq_len:
            ps_all = F.pad(ps_all, (0, seq_len - ps_all.shape[1]), value=0)
    if pos_round is None:
        pr_all = torch.zeros((layout.streams, seq_len), device=device, dtype=torch.long)
    else:
        pr_all = pos_round.to(device=device, dtype=torch.long)
        if pr_all.shape[1] > seq_len:
            pr_all = pr_all[:, :seq_len]
        elif pr_all.shape[1] < seq_len:
            pr_all = F.pad(pr_all, (0, seq_len - pr_all.shape[1]), value=0)

    if layout.identity_streams:
        own_ps, own_pr = ps_all, pr_all
        stream_idx = torch.arange(rows, device=device, dtype=torch.long)
    else:
        stream_idx = fields["stream"]
        own_ps = ps_all[stream_idx]
        own_pr = pr_all[stream_idx]

    summary = cfg.round_summary_tokens > 0
    if summary:
        # Compact contexts: summaries of finished rounds, then the current round's events.
        if "eff_prefix" not in fields or fields.get("round_index") is None:
            raise ValueError("round-summary snapshot inference needs round_index and eff_prefix")
        prefix = fields["eff_prefix"]
        raw_round = fields["round_index"].to(device=device, dtype=torch.long)
        bucket_round = raw_round.clamp(0, MAX_SUMMARY_ROUND)
    else:
        prefix = fields["prefix"]
        raw_round = infer_decision_rounds(fields.get("round_index"), pr_all, stream_idx, prefix)
        raw_round = raw_round.to(device=device, dtype=torch.long)
        bucket_round = None
    my_round = raw_round.clamp(0, cfg.max_rounds - 1)
    if bucket_round is None:
        bucket_round = my_round
    row_pad = fields["row_pad"]
    q_round_rows = tensors["d_qround"][row_pad // M, my_round]
    q_round_emb = _pad(q_round_rows, row_pad, S * M).view(S, M, width)

    base = _norm(query + tensors["d_rb"], heads, "n1", S, heads.eps) + q_round_emb
    k_slots = cfg.private_query_slots
    if k_slots == 1:
        z0 = base[:, :, None, :]
    else:
        z0 = base[:, :, None, :] + tensors["d_slots"].unsqueeze(1)
    z = z0.reshape(S, M * k_slots, width)

    allowed, seat_b, round_b, step_b = _compute_rel_buckets(
        own_ps,
        own_pr,
        prefix[:, None],
        fields["seat"][:, None],
        bucket_round[:, None],
        cfg.max_rounds,
        summary,
    )
    allowed_q = allowed[:, None, :].expand(rows, k_slots, seq_len)
    seat_q = seat_b[:, None, :].expand(rows, k_slots, seq_len)
    round_q = round_b[:, None, :].expand(rows, k_slots, seq_len)
    step_q = step_b[:, None, :].expand(rows, k_slots, seq_len)
    indices = _bias_indices(allowed_q, seat_q, round_q, step_q, heads_n)
    has_any = allowed_q.any(dim=-1, keepdim=True).unsqueeze(1)

    if decoder_kv is not None:
        if (len(decoder_kv) != cfg.private_decoder_layers
                or (decoder_kv.streams, decoder_kv.size) != (layout.streams, seq_len)):
            raise ValueError("cached decoder K/V does not match the merged layout")
        compact = False
    else:
        stream_pad, ms = _resolve_stream_pad(layout, group_slots, fields, device)
        # Amortize per-stream weight copies over longer prefixes.
        compact = compact_kv and seq_len >= 64 and layout.streams < S * ms
        if compact:
            stream_slots = stream_pad // ms
        else:
            mem_pad = _pad(memory, stream_pad, S * ms).view(S, ms * seq_len, width)
    max_rounds_p1 = cfg.max_rounds + 1

    for idx in range(cfg.private_decoder_layers):
        if decoder_kv is not None:
            k_streams, v_streams = decoder_kv[idx]
        elif compact:
            kv = precision.baddbmm(tensors[f"d{idx}_kv_b"][stream_slots], memory,
                               tensors[f"d{idx}_kv_w"][stream_slots])
            k_raw, v_raw = kv.view(layout.streams, seq_len, 2, heads_n, depth).unbind(2)
            k_streams = torch.addcmul(tensors[f"d{idx}_kn_b"][stream_slots, None],
                                      F.layer_norm(k_raw, (depth,), eps=heads.eps),
                                      tensors[f"d{idx}_kn_w"][stream_slots, None])
            v_streams = v_raw
        else:
            kv = _linear(mem_pad, heads, f"d{idx}_kv", S)
            k_raw, v_raw = kv.chunk(2, dim=-1)
            k_normed = _norm(k_raw.reshape(S, ms * seq_len * heads_n, depth), heads,
                             f"d{idx}_kn", S, heads.eps)
            k_streams = k_normed.view(S * ms, seq_len, heads_n, depth)[stream_pad]
            v_streams = v_raw.view(S * ms, seq_len, heads_n, depth)[stream_pad]
        k_own = (k_streams if layout.identity_streams else k_streams[stream_idx]).transpose(1, 2)
        v_own = (v_streams if layout.identity_streams else v_streams[stream_idx]).transpose(1, 2)

        q_in = _norm(z, heads, f"d{idx}_qln", S, heads.eps)
        q_proj = _linear(q_in, heads, f"d{idx}_q", S)
        q_normed = _norm(q_proj.reshape(S, M * k_slots * heads_n, depth), heads,
                         f"d{idx}_qn", S, heads.eps)
        q_r = (q_normed.view(S * M, k_slots, heads_n, depth)[row_pad].transpose(1, 2))
        rs = (_linear(q_in, heads, f"d{idx}_rs", S)
              .view(S * M, k_slots, heads_n, REL_SEAT_BUCKETS)[row_pad].permute(0, 2, 1, 3))
        rr = (_linear(q_in, heads, f"d{idx}_rr", S)
              .view(S * M, k_slots, heads_n, max_rounds_p1)[row_pad].permute(0, 2, 1, 3))
        rt = (_linear(q_in, heads, f"d{idx}_rt", S)
              .view(S * M, k_slots, heads_n, step_buckets(cfg))[row_pad].permute(0, 2, 1, 3))

        attn_bias = _gather_attn_bias(rs, rr, rt, indices)
        mask = torch.where(has_any, attn_bias, 0.0)
        if q_r.dtype != mask.dtype:
            mask = mask.to(q_r.dtype)
        out = private_sdpa(q_r, k_own, v_own, attn_mask=mask)
        out = out * has_any.to(out.dtype)
        out_rows = out.transpose(1, 2).reshape(rows, k_slots, width)
        attended = _pad(out_rows, row_pad, S * M).view(S, M * k_slots, width)

        z = z + _linear(attended, heads, f"d{idx}_o", S)
        ffn_in = _norm(z, heads, f"d{idx}_fln", S, heads.eps)
        ffn_hidden = activate(_linear(ffn_in, heads, f"d{idx}_f0", S), cfg.negative_slope)
        z = z + _linear(ffn_hidden, heads, f"d{idx}_f1", S)

    if k_slots == 1:
        return z.view(S, M, width)
    delta = (z.view(S, M, k_slots, width) - z0).reshape(S, M, k_slots * width)
    return base + _linear(delta, heads, "d_sproj", S)


def _merged_rank_addon(heads: SnapshotHeads, layout: MergedLayout, fields: dict[str, Tensor],
                       rank_tokens: Tensor, cand: Tensor) -> Tensor:
    """``HistoryActor``'s candidate rank readout over stacked weights, ``[sum_k, router]``.

    ``rank_tokens [S, M, 15, width]`` are the padded decisions' rank tokens; each
    real candidate reads its own decision's (``row_pad[cand_row]``). The pass mask
    follows the LayerNorm, as in ``train.history_rank_encoder.candidate_rank_addon``.
    ``cand`` is the shared FP32 candidate tensor."""
    tensors = heads.by_span[layout.slots]
    S, M = layout.slots, layout.rows_per_slot
    row_pad, cand_row = fields["row_pad"], fields["cand_row"]
    projected = precision.baddbmm(tensors["rr.proj_b"], rank_tokens.reshape(S, -1, rank_tokens.shape[-1]),
                              tensors["rr.proj_w"])
    projected = projected.view(S * M, rank_tokens.shape[2], -1)
    top_idx, w, has_cards = extract_cand_rank_weights(cand)
    cand_pad_row = row_pad[cand_row]
    context = (projected[cand_pad_row[:, None], top_idx] * w[..., None]).sum(dim=1)
    cand_slots = cand_pad_row // M
    normed = (F.layer_norm(context, (context.shape[-1],), eps=heads.eps)
              * tensors["rr.norm_w"][cand_slots] + tensors["rr.norm_b"][cand_slots])
    return tensors["rr.gate"][cand_slots] * normed * has_cards


def _merged_grid_kv(heads, layout, fields, memory, group_slots, grouped):
    """Project each public stream once, independent of how many decisions read it."""
    tensors = heads.by_span[layout.slots]
    w, b = tensors["bg.history_kv_w"], tensors["bg.history_kv_b"]
    if grouped:
        from train.history_grouped_router import _Projection

        project = _Projection(group_slots, layout.group_streams, memory.device, 32,
                              repeat=memory.shape[1])
        packed = project(memory, w.transpose(1, 2), b[:, 0])
    else:
        pad, width = _resolve_stream_pad(layout, group_slots, fields, memory.device)
        seq_len = memory.shape[1]
        padded = _pad(memory, pad, layout.slots * width).view(layout.slots, width * seq_len, -1)
        packed = precision.baddbmm(b, padded, w).view(layout.slots * width, seq_len, -1)[pad]
    return packed.chunk(2, -1)


def _merged_grid_init(cfg, layout, fields, state, ranks, grid_kv, positions, linear, norm,
                      *, use_triton=False):
    """BeliefGrid on real decisions with interchangeable slot projection backends."""
    d = cfg.grid_width
    keys, values = grid_kv
    match = fields["stream"]
    prefix, seat = fields["eff_prefix"], fields["seat"]
    order = (torch.arange(len(state), device=state.device) if layout.identity_streams
             else match.argsort(stable=True))
    offsets = (torch.arange(len(keys) + 1, device=state.device) if layout.identity_streams
               else torch.searchsorted(match[order], torch.arange(len(keys) + 1, device=match.device)))
    queries = linear(state, "bg.readers").unflatten(-1, (8, d))
    readers = queries + _history_attend(queries, keys, values, positions, match, prefix, seat,
                                       offsets, order, use_triton=use_triton,
                                       identity_match=layout.identity_streams)
    cells = linear(ranks, "bg.rank")[:, None] + readers[:, :4, None]
    cells = cells + readers[:, 4:].mean(1)[:, None, None]

    def axis_mix(x, name):
        qkv = linear(norm(x, name + "_ln"), name + "_qkv").unflatten(-1, (3, d))
        return x + linear(attend(*qkv.unbind(-2)), name + "_out")

    for i in range(cfg.grid_layers):
        name = f"bg.l{i}"
        cells = axis_mix(cells, name + "_row").transpose(1, 2)
        cells = axis_mix(cells, name + "_col")
        hidden = linear(norm(cells, name + "_ff_ln"), name + "_ff0")
        cells = (cells + linear(F.gelu(hidden), name + "_ff1")).transpose(1, 2)
    slots = norm(torch.cat((cells.flatten(1, 2), readers), dim=1), "bg.norm")
    cells = BeliefGrid.cells(slots)
    players = slots[:, 60:64] + cells.mean(2)
    summary = torch.cat((players, slots[:, 64:]), dim=1).flatten(1)
    ranks = linear(cells.transpose(1, 2).flatten(2), "bg.to_rank")
    context = GridContext(slots, keys, values, positions, match, prefix, seat, offsets, order,
                          identity_match=layout.identity_streams)
    return state + linear(summary, "bg.to_state"), ranks, context


def _merged_grid_exchange(cfg, context, gate, linear, norm, *, use_triton=False,
                          four_warps=False, shared=False):
    slots = context.slots
    reviews = {int(r) for r in cfg.grid_reviews.split(",") if r}

    def exchange(index, board):
        nonlocal slots
        if index in reviews:
            name = f"bg.rev{index}"
            query = linear(norm(board, name + "_ln"), name + "_q")
            review = _history_attend(
                query, context.keys, context.values, context.positions, context.match,
                context.prefix, context.seat, context.ctx_offsets, context.ctx_dec_idx,
                review=True, use_triton=use_triton, identity_match=context.identity_match,
                four_warps=four_warps, shared=shared)
            board = board + linear(review.flatten(2), "bg.rev_out")
        if index:
            keys, values = linear(norm(board, "bg.write_ln"), "bg.write_kv").chunk(2, -1)
            slots = slots + gate * attend(slots, keys, values)
        query = linear(norm(board, "bg.read_ln"), "bg.read_q")
        return board + linear(attend(query, slots, slots), "bg.read_out")

    return exchange


@torch.no_grad()
def merged_log_probs(
    heads: SnapshotHeads,
    layout: MergedLayout,
    fields: dict[str, Tensor],
    memory: Tensor | None,
    *,
    pos_seat: Tensor | None = None,
    pos_round: Tensor | None = None,
    group_slots: Sequence[int] | None = None,
    compact_kv: bool = False,
    factor_scorer_input: bool = False,
    candidate_router_triton: bool = False,
    grid_review_four_warps: bool = False,
    grid_review_shared: bool = False,
    tiled_feedback: bool = False,
    split_report: bool = False,
    grouped_router: bool = False,
    grouped_graph: bool = False,
    short_graph: bool = False,
    fused_readout: bool = False,
    fused_residual: bool = False,
    live_norm: bool = False,
    grouped_tiles: bool = False,
    rank_graph: bool = False,
    return_logits: bool = False,
    logits_only: bool = False,
    decoder_kv=None,
    grid_kv: tuple[Tensor, Tensor] | None = None,
    load_public: Callable[[], tuple] | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Log-probability of every snapshot candidate, ``[sum_k]``, in merged order.

    ``logits_only`` skips normalization so a joint caller can normalize only learner rows.
    With ``return_logits`` the result is ``(log_probs, logits)``: the greedy
    choice reads the unnormalized scores, as ``HistoryActor.act`` does.

    ``memory`` is ``[layout.streams, T, width]``: each identity's encoded
    public streams (as ``cache.encode`` or ``encode_batch`` return them),
    zero beyond each stream's length. ``decoder_kv`` optionally supplies the
    private decoder's cached per-layer key/value projections of that memory
    (``rollout_snapshot_decoder_kv_cache``; see ``_merged_decode_states``).
    ``grid_kv`` supplies the grid's cached history projections, each
    ``[streams, T, grid_width]``. Memory can be omitted when every consumer
    of it has cached projections. A deferred public encoder takes no arguments.
    It prepares the exact same projections once, after this decision's rank
    work has been submitted on the calling stream.
    """
    tensors, cfg = heads.by_span[layout.slots], heads.config
    if decoder_kv is not None and not cfg.private_decoder_layers:
        raise ValueError("cached decoder K/V needs a private decoder")
    if load_public is not None:
        if (not (rank_graph and grouped_router and cfg.grid_layers and cfg.private_decoder_layers)
                or torch.is_grad_enabled()
                or any(x is not None for x in (memory, pos_seat, pos_round, decoder_kv, grid_kv))):
            raise ValueError("load_public needs grouped rank inference and exclusive ownership of public inputs")
    elif memory is None and (decoder_kv is None or (cfg.grid_layers and grid_kv is None)):
        raise ValueError("memory is needed unless all history projections are cached")
    if cfg.candidate_router_rounds > 0 and factor_scorer_input:
        raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
    S, M, Cm = layout.slots, layout.rows_per_slot, layout.cands_per_slot
    width, heads_n = cfg.width, cfg.heads
    depth = width // heads_n
    rows = len(layout.rows)
    obs_in = mask_public_obs(fields["obs"], cfg.private_obs_mode)
    slope = cfg.negative_slope
    rank_tokens = None
    rank_groups = None
    if grouped_tiles and not grouped_router:
        raise ValueError("grouped_tiles needs FP32 grouped inference")
    if heads.router_columns and not grouped_router:
        raise ValueError("router_columns needs FP32 grouped inference")
    if rank_graph and not (grouped_router and cfg.private_rank_layers):
        raise ValueError("rank_graph needs grouped rank inference")
    if short_graph and not grouped_graph:
        raise ValueError("short_graph needs grouped_graph")
    if live_norm and not grouped_graph:
        raise ValueError("live_norm needs grouped_graph")
    if fused_residual and not (grouped_graph and cfg.candidate_router_width == 384
                               and cfg.candidate_router_rounds == 4):
        raise ValueError("fused_residual needs the grouped graph with four 384-wide rounds")
    if fused_readout and not (grouped_graph and cfg.candidate_rank_readout
                              and cfg.candidate_router_width == 384):
        raise ValueError("fused_readout needs the grouped 384-wide rank readout graph")
    if grouped_graph and not (grouped_router and cfg.grid_layers and cfg.private_decoder_layers):
        raise ValueError("grouped_graph needs grouped grid inference and a private decoder")
    if tiled_feedback and not grouped_router:
        raise ValueError("tiled_feedback needs grouped_router for merged inference")
    if split_report and not grouped_router:
        raise ValueError("split_report needs grouped_router for merged inference")
    if heads.shared_router is not None and not grouped_router:
        raise ValueError("shared matrices require grouped_router")
    if grouped_router:
        if group_slots is None or not candidate_router_triton or not cfg.candidate_router_rounds:
            raise ValueError("grouped_router requires group slots and Triton attention")
        require_router_triton(obs_in.device, tensors["seat"].dtype, cfg.candidate_router_slots,
                              cfg.candidate_router_width // cfg.candidate_router_heads)
        if (torch.backends.cuda.matmul.allow_tf32
                and torch.cuda.get_device_capability(obs_in.device)[0] < 8):
            raise RuntimeError("TF32 grouped projections require NVIDIA Ampere or newer")
        # Narrow rank projections pay off only with many padded rows. Decide
        # from the current slot layout, independently of GPU model or age.
        if cfg.private_rank_layers and rows and S * M >= 6 * rows:
            rank_groups = fields["row_pad"] // M, group_slots, layout.group_rows
    if cfg.private_rank_layers > 0:
        pad = fields["row_pad"]
        compact = None
        if rank_graph:
            from train.history_rank_graph import replay_ranks
            compact = replay_ranks(heads, layout, group_slots, obs_in, pad, bool(rank_groups))
        if compact is not None:
            private, rank_tokens = compact
        else:
            private, rank_tokens = rank_field_stacked(
                tensors, obs_in if rank_groups else _pad(obs_in, pad, S * M), S, M,
                layers=cfg.private_rank_layers, heads=cfg.private_rank_heads, slope=slope,
                eps=heads.eps, groups=rank_groups)
        if rank_groups or compact is not None:
            private = _pad(private[:, 0], pad, S * M).view(S, M, -1)
            rank_tokens = _pad(rank_tokens[:, 0], pad, S * M).view(S, M, *rank_tokens.shape[2:])
    else:
        private = _pad(obs_in, fields["row_pad"], S * M).view(S, M, -1)
        for index in range(cfg.private_layers if cfg.private_hidden else 2):
            private = activate(_linear(private, heads, f"p{index}", S), slope)
    if load_public is not None:
        memory, pos_seat, pos_round, decoder_kv, grid_kv = load_public()
        if decoder_kv is None or grid_kv is None or pos_seat is None or pos_round is None:
            raise ValueError("load_public must return seat, round, decoder and grid inputs")
    state = None
    if grouped_router and heads.decoder_graph_enabled:
        from train.history_decoder_graph import replay_decoder
        state = replay_decoder(heads, layout, group_slots, fields, private, pos_seat, pos_round,
                               decoder_kv)
    if state is None:
        query = _linear(private, heads, "pq", S) if cfg.private_hidden else private
        query = query + tensors["seat"].reshape(S * 4, width)[fields["seat_pad"]].view(S, M, width)
    if state is None and cfg.private_decoder_layers > 0:
        base_state = _merged_decode_states(
            heads, layout, fields, memory, query, pos_seat, pos_round, group_slots, compact_kv,
            decoder_kv=decoder_kv,
        )
        hidden = _linear(activate(_linear(base_state, heads, "f0", S), slope), heads, "f1", S)
        state = _norm(base_state + hidden, heads, "n2", S, heads.eps)
        if cfg.private_hidden:
            combined = _norm(torch.cat((private, state), dim=-1), heads, "tn", S, heads.eps)
            hidden = activate(_linear(combined, heads, "t0", S), slope)
            state = _norm(private + _linear(hidden, heads, "t1", S), heads, "sn", S, heads.eps)
    elif state is None:
        q = _linear(query, heads, "q", S).view(S, M, heads_n, depth).transpose(1, 2)
        # Keys folded into the query: [S, heads, M, width], then one row per decision.
        folded = torch.matmul(q, tensors["k_w"]) * depth ** -0.5
        folded = folded.transpose(1, 2).reshape(S * M, heads_n, width)[fields["row_pad"]]
        own = memory if layout.identity_streams else memory[fields["stream"]]
        scores = torch.bmm(folded, own.transpose(1, 2))                  # [rows, heads, T]
        allowed = torch.arange(own.shape[1], device=own.device)[None] <= fields["prefix"][:, None]
        scores = scores.masked_fill(~allowed[:, None], float("-inf"))
        context = torch.bmm(torch.softmax(scores, dim=-1), own)           # [rows, heads, width]
        context = _pad(context, fields["row_pad"], S * M).view(S, M, heads_n, width).transpose(1, 2)
        attended = torch.matmul(context, tensors["v_w"])               # [S, heads, M, depth]
        attended = attended.transpose(1, 2).reshape(S, M, width) + tensors["v_b"]
        attended = _linear(attended, heads, "o", S)
        state = _norm(query + attended, heads, "n1", S, heads.eps)
        hidden = _linear(activate(_linear(state, heads, "f0", S), slope), heads, "f1", S)
        state = _norm(state + hidden, heads, "n2", S, heads.eps)
    def candidate_inputs():
        cand_float = fields["cand"].float()
        if not cfg.candidate_afterstate:
            return cand_float, cand_float
        actions = afterstate_features(fields["obs"], cand_float, fields["cand_row"],
                                      include_action=True)
        return cand_float, actions
    if cfg.candidate_router_rounds > 0:
        prepare_grid = exchange = None
        if cfg.grid_layers:
            if grid_kv is None:
                grid_kv = _merged_grid_kv(heads, layout, fields, memory, group_slots, grouped_router)
            seq_len = memory.shape[1] if memory is not None else decoder_kv.size
            if (pos_seat is None or pos_seat.shape != (layout.streams, seq_len)
                    or any(k.shape != (layout.streams, seq_len, cfg.grid_width) for k in grid_kv)):
                raise ValueError("belief grid K/V and seat positions must match the merged layout")
            pad = fields["row_pad"]
            grid_ranks = rank_tokens.flatten(0, 1).index_select(0, pad)
            if grouped_graph and not precision.current().fp8_ffn:
                from train.history_grouped_graph import replay_grouped
                logits = replay_grouped(heads, layout, group_slots, fields, state, grid_ranks,
                                        grid_kv, pos_seat, grid_review_four_warps, tiled_feedback,
                                        grouped_tiles, grid_review_shared, short_graph, fused_readout,
                                        fused_residual=fused_residual, live_norm=live_norm,
                                        split_report=split_report)
                if logits is not None:
                    if logits_only:
                        return logits
                    log_probs = segment_log_softmax(logits, fields["cand_row"], rows)
                    return (log_probs, logits) if return_logits else log_probs
            gate = tensors["bg.write_gate"][pad // M, None]
            positions = pos_seat
            triton_grid = False
            if grouped_router:
                from train.history_grid_kernel import MAX_DEPTH

                triton_grid = cfg.grid_width <= MAX_DEPTH
                if triton_grid:
                    positions = positions.to(dtype=torch.int32)

            def prepare_grid(real_state, linear, norm):
                real_state, ranks, context = _merged_grid_init(
                    cfg, layout, fields, real_state, grid_ranks, grid_kv, positions, linear, norm,
                    use_triton=triton_grid)
                grid_exchange = _merged_grid_exchange(
                    cfg, context, gate, linear, norm, use_triton=triton_grid,
                    four_warps=grid_review_four_warps, shared=grid_review_shared)
                return real_state, ranks, grid_exchange

            if not grouped_router:
                def padded_op(x, name, op):
                    padded = _pad(x, pad, S * M).reshape(S, -1, x.shape[-1])
                    y = op(padded, name)
                    return y.reshape(S * M, *x.shape[1:-1], y.shape[-1]).index_select(0, pad)

                real_state, ranks, exchange = prepare_grid(
                    state.flatten(0, 1).index_select(0, pad),
                    lambda x, name: padded_op(x, name, lambda y, key: _linear(y, heads, key, S)),
                    lambda x, name: padded_op(x, name, lambda y, key: _norm(y, heads, key, S, heads.eps)),
                )
                state = _pad(real_state, pad, S * M).view(S, M, -1)
                rank_tokens = _pad(ranks, pad, S * M).view(S, M, *ranks.shape[1:])
        cand_float, actions = candidate_inputs()
        addon = (_merged_rank_addon(heads, layout, fields, rank_tokens, cand_float)
                 if cfg.candidate_rank_readout and not (cfg.grid_layers and grouped_router) else None)
        if grouped_router:
            from train.history_grouped_router import grouped_logits
            logits = grouped_logits(tensors, cfg, heads.eps, layout, group_slots, fields,
                                    state, actions, addon, prepare_grid=prepare_grid,
                                    tiled_feedback=tiled_feedback, grouped_tiles=grouped_tiles,
                                    shared_router=heads.shared_router, split_report=split_report)
        else:
            logits = _merged_candidate_router(
                heads, layout, fields, state, actions, group_slots,
                use_triton=candidate_router_triton, cand_addon=addon, exchange=exchange,
            )
        if logits_only:
            return logits
        log_probs = segment_log_softmax(logits, fields["cand_row"], rows)
        return (log_probs, logits) if return_logits else log_probs
    # Legacy fusion scorer: [S, Cm, features].
    cand_float, actions = candidate_inputs()
    actions = _pad(actions, fields["cand_pad"], S * Cm).view(S, Cm, -1)
    actions = activate(_linear(actions, heads, "a0", S), slope)
    actions = activate(_linear(actions, heads, "a1", S), slope)
    state_width = cfg.state_width
    action_width = cfg.action_width
    if factor_scorer_input:
        u0_w = tensors["u0_w"]
        dec_h = precision.baddbmm(tensors["u0_b"], state, u0_w[:, :state_width])
        if cfg.candidate_context:
            # Per decision, over its own candidates only (padding is never read).
            flat = actions.reshape(S * Cm, -1)[fields["cand_pad"]]
            ctx_rows = candidate_context(flat, fields["cand_row"], rows)
            ctx_dec = _pad(ctx_rows, fields["row_pad"], S * M).view(S, M, action_width)
            dec_h = dec_h + torch.bmm(ctx_dec, u0_w[:, state_width + action_width:])
        dec_h_cand = dec_h.reshape(S * M, cfg.fusion_width)[fields["cand_state_pad"]].view(
            S, Cm, cfg.fusion_width
        )
        fused = dec_h_cand + torch.bmm(actions, u0_w[:, state_width:state_width + action_width])
        if cfg.hidden_norm:
            fused = _norm(fused, heads, "un0", S, heads.eps)
        fused = activate(fused, slope)
        fused = _linear(fused, heads, "u1", S)
        if cfg.hidden_norm:
            fused = _norm(fused, heads, "un1", S, heads.eps)
        fused = activate(fused, slope)
    else:
        states = state.reshape(S * M, state_width)[fields["cand_state_pad"]].view(S, Cm, state_width)
        if cfg.candidate_context:
            # Per decision, over its own candidates only (padding is never read).
            flat = actions.reshape(S * Cm, -1)[fields["cand_pad"]]
            context = candidate_context(flat, fields["cand_row"], rows)[fields["cand_row"]]
            context = _pad(context, fields["cand_pad"], S * Cm).view(S, Cm, -1)
            fused = torch.cat((states, actions, context), dim=-1)
        else:
            fused = torch.cat((states, actions), dim=-1)
        for index in range(2):
            fused = _linear(fused, heads, f"u{index}", S)
            if cfg.hidden_norm:
                fused = _norm(fused, heads, f"un{index}", S, heads.eps)
            fused = activate(fused, slope)
    logits = _linear(fused, heads, "u2", S).reshape(S * Cm)[fields["cand_pad"]]
    if logits_only:
        return logits
    log_probs = segment_log_softmax(logits, fields["cand_row"], rows)
    return (log_probs, logits) if return_logits else log_probs


@torch.no_grad()
def merged_sample(log_probs: Tensor, layout: MergedLayout, fields: dict[str, Tensor],
                  generator: torch.Generator | None) -> tuple[Tensor, Tensor]:
    """``HistoryActor.act`` for the merged rows: one Gumbel-max draw per row.

    The uniforms are drawn per identity, in identity order, with exactly the
    per-identity table shapes ``[n_g, K_g]``, into slices of one buffer; the
    generator therefore advances exactly as the per-identity calls did.
    """
    rows, K = len(layout.rows), layout.table_width
    table = torch.full((rows * K,), float("-inf"), device=log_probs.device,
                       dtype=log_probs.dtype)
    table = table.index_put_((fields["cand_table"],), log_probs).view(rows, K)
    uniform = torch.empty(layout.draws[-1][1], device=log_probs.device, dtype=log_probs.dtype)
    for begin, end in layout.draws:
        uniform[begin:end].uniform_(generator=generator)
    # Row r's cell c reads its identity's [n_g, K_g] draw at (r, min(c, K_g - 1));
    # cells past K_g hold -inf log-probabilities and can never be chosen.
    columns = torch.arange(K, device=log_probs.device)[None]
    index = fields["uniform_base"][:, None] + torch.minimum(columns, fields["uniform_last"][:, None])
    uniform = uniform[index].clamp_min(1e-12)
    choice = (table + -(-uniform.log()).log()).argmax(1)
    return choice, table.gather(1, choice[:, None])[:, 0]


@torch.no_grad()
def merged_greedy(log_probs: Tensor, scores: Tensor, layout: MergedLayout,
                  fields: dict[str, Tensor], *, learner_width: int = 0,
                  generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    """``HistoryActor.act(greedy=True)`` for the merged rows: each row's
    highest-scored candidate and its log-probability. When learner_width
    is positive, sample the first group in its original, unpadded shape.

    ``scores`` is what the argmax reads, ``[sum_k]`` in merged order. Pass the
    logits for wide-trunk actors, as ``act`` does: the scores of a barely
    trained snapshot can differ by less than one ULP of the normalized values,
    and ties there would all resolve to the first candidate.
    """
    rows, K = len(layout.rows), layout.table_width
    cells = fields["cand_table"]
    ranked = torch.full((rows * K,), float("-inf"), device=scores.device, dtype=scores.dtype)
    choice = ranked.index_put_((cells,), scores).view(rows, K).argmax(1)
    table = torch.full((rows * K,), float("-inf"), device=log_probs.device,
                       dtype=log_probs.dtype)
    table = table.index_put_((cells,), log_probs).view(rows, K)
    if learner_width:
        _, n = layout.group_rows[0]
        choice[:n] = _gumbel_argmax(table[:n, :learner_width], generator)
    return choice, table.gather(1, choice[:, None])[:, 0]
