"""Opt-in merged actor forward for the frozen snapshot seats of one vector step.

``HistoryCollector(batch_snapshot_policies=True)`` evaluates the decision rows
of every non-learner identity of a vector step in ONE batched actor call
instead of one call per identity. All resident snapshots are copies of the
learner architecture, so their decision-head weights (everything after the
public stream encoder) are stacked per identity into ``SnapshotHeads`` slots
and every layer runs as one batched matrix multiply over the slots:

* Row-side layers (private MLP, seat embedding, query, output projection,
  feed-forward, layer norms) and candidate-side layers (action tower, fusion
  head) use a slot-padded layout ``[slots, rows or candidates, features]``
  with ``baddbmm`` against the stacked weights. Padded positions are zero
  inputs whose outputs are never read back. Candidate router actors keep the
  row-side layout but run the action tower and router on real candidates only,
  one identity at a time.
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

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Sequence
import weakref

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.history_decoder import (
    MAX_SUMMARY_ROUND,
    PrivateCrossDecoder,
    PrivateDecoderLayer,
    REL_SEAT_BUCKETS,
    REL_STEP_BUCKETS,
    _compute_rel_buckets,
    _bias_indices,
    _gather_attn_bias,
    infer_decision_rounds,
    mask_public_obs,
)
from train.history_activation import activate, module_slope
from train.history_candidates import afterstate_features, candidate_context
from train.history_candidate_router import (
    feedback_attention,
    report_attention,
    require_router_triton,
    router_parameter_dict,
    router_parameters,
    run_candidate_board_router_params,
    validate_router,
)
from train.history_transfers import feature_rows, upload_arrays
from train.history_grid import AxisMix, BeliefGrid, GridContext, GridLayer, _history_attend, attend
from train.history_model import HistoryActor, _gumbel_argmax, segment_log_softmax
from train.history_rank_encoder import (extract_cand_rank_weights, rank_encoder_values,
                                        rank_field_stacked, validate_rank_encoder)
from train.history_round_summary import summarize_stacked

# Stacked round-summarizer weights are stored under this prefix (``encoder=True``).
SUMMARIZER_PREFIX = "rs_"

# Per-slot tensor names and the order of the uploaded layout fields.
LAYOUT_FIELDS = ("obs", "seat", "prefix", "cand", "row_pad", "seat_pad", "stream",
                 "cand_pad", "cand_state_pad", "cand_row", "cand_table", "uniform_base",
                 "uniform_last")


def _mlp_linears(module: nn.Module, layers: int, slope: float,
                 norm: bool = False) -> tuple[nn.Linear, ...]:
    """The Linear layers of ``train.model.mlp`` (Linear, [LayerNorm,] activation), checked.
    Every activation must apply ``slope`` (0 is ReLU), the one the merged head uses."""
    children = list(module.children()) if isinstance(module, nn.Sequential) else []
    step = 3 if norm else 2
    if (len(children) != step * layers
            or not all(isinstance(c, nn.Linear) for c in children[0::step])
            or (norm and not all(type(c) is nn.LayerNorm for c in children[1::step]))
            or not all(module_slope(c) == slope for c in children[step - 1::step])):
        raise ValueError("merged snapshot inference requires the standard history actor head")
    return tuple(children[0::step])


def _scorer_norms(actor: HistoryActor) -> tuple[nn.LayerNorm, ...]:
    """The scorer's hidden LayerNorms (``hidden_norm``), empty without them."""
    return tuple(actor.fusion[0].children())[1::3] if actor.config.hidden_norm else ()


def _private_parameters(actor: HistoryActor) -> tuple[Tensor, ...]:
    """The private frontend's parameters: the MLP, or the rank field encoder and
    the candidate rank readout."""
    if actor.config.private_rank_layers == 0:
        return tuple(actor.private.parameters())
    params = tuple(actor.rank_encoder.parameters())
    if actor.config.candidate_rank_readout:
        params += (actor.cand_rank_proj.weight, actor.cand_rank_proj.bias,
                   actor.cand_rank_norm.weight, actor.cand_rank_norm.bias, actor.cand_rank_gate)
    return params


def head_parameters(actor: HistoryActor) -> tuple[Tensor, ...]:
    """Every parameter (and mask buffer) the merged head reads, from live registries."""
    cfg = actor.config
    private_params = _private_parameters(actor)
    a0, a1 = actor.action_tower[0], actor.action_tower[2]
    if cfg.candidate_router_rounds > 0:
        scorer_params = router_parameters(actor.candidate_router)
    else:
        u0, u1 = tuple(actor.fusion[0].children())[0::3 if cfg.hidden_norm else 2]
        u2 = actor.fusion[1]
        scorer_norms = tuple(p for n in _scorer_norms(actor) for p in (n.weight, n.bias))
        scorer_params = (u0.weight, u0.bias, u1.weight, u1.bias, u2.weight, u2.bias, *scorer_norms)
    if cfg.grid_layers:
        scorer_params += tuple(actor.grid.parameters())
    f0, f1 = actor.feed_forward[0], actor.feed_forward[2]
    if cfg.private_decoder_layers == 0 and cfg.private_obs_mode == "full":
        return (*private_params, actor.seat.weight,
                actor.q_proj.weight, actor.q_proj.bias, actor.kv_proj.weight, actor.kv_proj.bias,
                actor.out_proj.weight, actor.out_proj.bias,
                actor.attention_norm.weight, actor.attention_norm.bias,
                f0.weight, f0.bias, f1.weight, f1.bias,
                actor.output_norm.weight, actor.output_norm.bias,
                a0.weight, a0.bias, a1.weight, a1.bias,
                *scorer_params)
    params: list[Tensor] = [*private_params, actor.seat.weight]
    if cfg.private_hidden:
        for module in (actor.query_proj, actor.trunk_norm, actor.trunk, actor.state_norm):
            params.extend(module.parameters())
    if cfg.private_decoder_layers > 0:
        dec = actor.private_decoder
        params.extend((dec.reader_bias, dec.query_round.weight))
        if dec.query_slots > 1:
            params.extend((dec.slot_embeddings, dec.slot_proj.weight, dec.slot_proj.bias))
        for layer in dec.layers:
            params.extend((
                layer.q_ln.weight, layer.q_ln.bias,
                layer.q_proj.weight, layer.q_proj.bias,
                layer.kv_proj.weight, layer.kv_proj.bias,
                layer.q_norm.weight, layer.q_norm.bias,
                layer.k_norm.weight, layer.k_norm.bias,
                layer.rel_seat_proj.weight, layer.rel_seat_proj.bias,
                layer.rel_round_proj.weight, layer.rel_round_proj.bias,
                layer.rel_step_proj.weight, layer.rel_step_proj.bias,
                layer.out_proj.weight, layer.out_proj.bias,
                layer.ffn_ln.weight, layer.ffn_ln.bias,
                layer.ffn[0].weight, layer.ffn[0].bias,
                layer.ffn[2].weight, layer.ffn[2].bias,
            ))
    else:
        params.extend((
            actor.q_proj.weight, actor.q_proj.bias,
            actor.kv_proj.weight, actor.kv_proj.bias,
            actor.out_proj.weight, actor.out_proj.bias,
        ))
    params.extend((
        actor.attention_norm.weight, actor.attention_norm.bias,
        f0.weight, f0.bias, f1.weight, f1.bias,
        actor.output_norm.weight, actor.output_norm.bias,
        a0.weight, a0.bias, a1.weight, a1.bias,
        *scorer_params,
    ))
    return tuple(params)


def head_signature(actor: HistoryActor) -> tuple:
    """The public KV cache's invalidation signal (parameter identity and version),
    restricted to the head, plus the storage address so a rebound ``.data`` is
    also caught. Any change rewrites the identity's slot before it is read."""
    return tuple((id(t), t._version, t.data_ptr(), t.dtype, t.device)
                 for t in head_parameters(actor))


def step_buckets(config) -> int:
    """Relative step buckets of the private decoder: one more for round-summary actors."""
    return REL_STEP_BUCKETS + int(config.round_summary_tokens > 0)


def _validate_decoder(actor: HistoryActor, eps: float) -> None:
    config = actor.config
    dec = actor.private_decoder
    if not isinstance(dec, PrivateCrossDecoder):
        raise ValueError("merged snapshot inference requires PrivateCrossDecoder")
    if (dec.width != config.width or dec.heads != config.heads
            or len(dec.layers) != config.private_decoder_layers
            or dec.max_rounds != config.max_rounds
            or dec.query_slots != config.private_query_slots):
        raise ValueError("private_decoder dimensions do not match actor.config")
    if (not isinstance(dec.query_round, nn.Embedding)
            or dec.query_round.num_embeddings != config.max_rounds
            or dec.query_round.embedding_dim != config.width):
        raise ValueError("merged snapshot inference requires standard query_round embedding")
    if config.private_query_slots > 1:
        if (dec.slot_embeddings is None
                or dec.slot_embeddings.shape != (config.private_query_slots, config.width)
                or not isinstance(dec.slot_proj, nn.Linear)
                or dec.slot_proj.bias is None
                or dec.slot_proj.in_features != config.private_query_slots * config.width
                or dec.slot_proj.out_features != config.width):
            raise ValueError("merged snapshot inference requires standard multi-slot projections")
    depth = config.width // config.heads
    for layer in dec.layers:
        if not isinstance(layer, PrivateDecoderLayer):
            raise ValueError("merged snapshot inference requires PrivateDecoderLayer")
        for norm_layer, shape in (
            (layer.q_ln, (config.width,)),
            (layer.ffn_ln, (config.width,)),
            (layer.q_norm, (depth,)),
            (layer.k_norm, (depth,)),
        ):
            if (not isinstance(norm_layer, nn.LayerNorm)
                    or not norm_layer.elementwise_affine
                    or norm_layer.bias is None
                    or norm_layer.normalized_shape != shape
                    or norm_layer.eps != eps):
                raise ValueError("merged snapshot inference requires matching affine decoder norms")
        for lin in (layer.q_proj, layer.kv_proj, layer.rel_seat_proj, layer.rel_round_proj,
                    layer.rel_step_proj, layer.out_proj):
            if not isinstance(lin, nn.Linear) or lin.bias is None:
                raise ValueError("merged snapshot inference requires biased decoder linears")
        if (layer.step_buckets != step_buckets(config)
                or layer.rel_step_proj.out_features != config.heads * layer.step_buckets):
            raise ValueError("decoder step buckets do not match actor.config")
        ffn_children = list(layer.ffn.children()) if isinstance(layer.ffn, nn.Sequential) else []
        if (len(ffn_children) != 3 or not isinstance(ffn_children[0], nn.Linear)
                or ffn_children[0].bias is None
                or module_slope(ffn_children[1]) != actor.config.negative_slope
                or layer.negative_slope != actor.config.negative_slope
                or not isinstance(ffn_children[2], nn.Linear) or ffn_children[2].bias is None):
            raise ValueError("merged snapshot inference requires the standard decoder FFN")


def _validate_rank_frontend(actor: HistoryActor) -> None:
    config = actor.config
    eps = actor.attention_norm.eps
    validate_rank_encoder(actor.rank_encoder, state_width=config.state_width,
                          width=config.private_rank_width, layers=config.private_rank_layers,
                          heads=config.private_rank_heads, negative_slope=config.negative_slope,
                          eps=eps)
    if config.candidate_rank_readout:
        width, router = config.private_rank_width, config.candidate_router_width
        proj, norm, gate = actor.cand_rank_proj, actor.cand_rank_norm, actor.cand_rank_gate
        if (type(proj) is not nn.Linear or proj.bias is None
                or (proj.in_features, proj.out_features) != (width, router)
                or type(norm) is not nn.LayerNorm or not norm.elementwise_affine
                or norm.bias is None or norm.normalized_shape != (router,) or norm.eps != eps
                or not isinstance(gate, nn.Parameter) or gate.shape != (router,)):
            raise ValueError("merged snapshot inference requires the standard candidate rank "
                             "readout")


def _grid_modules(grid: BeliefGrid, cfg):
    d, b, r = cfg.grid_width, cfg.candidate_router_width, cfg.private_rank_width
    yield "readers", grid.readers, (cfg.state_width, 8 * d)
    yield "history_kv", grid.history_kv, (cfg.width, 2 * d)
    yield "rank", grid.rank, (r, d)
    for i, layer in enumerate(grid.layers):
        if (type(layer) is not GridLayer or type(layer.ff) is not nn.Sequential
                or len(layer.ff) != 4 or type(layer.ff[2]) is not nn.GELU
                or layer.ff[2].approximate != "none"):
            raise ValueError("merged belief grid requires the standard grid layers")
        for axis, mix in (("row", layer.row), ("col", layer.column)):
            if type(mix) is not AxisMix or type(mix.qkv) is not nn.Sequential or len(mix.qkv) != 2:
                raise ValueError("merged belief grid requires the standard axis mix")
            yield f"l{i}_{axis}_ln", mix.qkv[0], (d,)
            yield f"l{i}_{axis}_qkv", mix.qkv[1], (d, 3 * d)
            yield f"l{i}_{axis}_out", mix.out, (d, d)
        yield f"l{i}_ff_ln", layer.ff[0], (d,)
        yield f"l{i}_ff0", layer.ff[1], (d, 2 * d)
        yield f"l{i}_ff1", layer.ff[3], (2 * d, d)
    yield "norm", grid.norm, (d,)
    yield "to_state", grid.to_state, (8 * d, cfg.state_width)
    yield "to_rank", grid.to_rank, (4 * d, r)
    for i in sorted(grid.review_rounds):
        query = grid.review_query[str(i)]
        if type(query) is not nn.Sequential or len(query) != 2:
            raise ValueError("merged belief grid requires the standard review query")
        yield f"rev{i}_ln", query[0], (b,)
        yield f"rev{i}_q", query[1], (b, d)
    if grid.review_rounds:
        yield "rev_out", grid.review_out, (4 * d, b)
    for name, query, other in (("read", grid.read_query, (b, d)),
                               ("write", grid.write_kv, (b, 2 * d))):
        if type(query) is not nn.Sequential or len(query) != 2:
            raise ValueError("merged belief grid requires the standard exchange projections")
        yield name + "_ln", query[0], (b,)
        yield name + ("_q" if name == "read" else "_kv"), query[1], other
    yield "read_out", grid.read_out, (d, b)


def _validate_grid(actor: HistoryActor, eps: float) -> None:
    cfg, grid = actor.config, actor.grid
    reviews = frozenset(int(r) for r in cfg.grid_reviews.split(",") if r)
    if (type(grid) is not BeliefGrid or type(grid.layers) is not nn.Sequential
            or len(grid.layers) != cfg.grid_layers or grid.review_rounds != reviews
            or type(grid.review_query) is not nn.ModuleDict
            or set(grid.review_query) != {str(r) for r in reviews}
            or (not reviews and grid.review_out is not None)
            or not isinstance(grid.write_gate, nn.Parameter)
            or grid.write_gate.shape != (cfg.grid_width,)):
        raise ValueError("merged belief grid does not match actor.config")
    for name, module, dims in _grid_modules(grid, cfg):
        if len(dims) == 1:
            valid = (type(module) is nn.LayerNorm and module.eps == eps
                     and module.normalized_shape == dims and module.elementwise_affine
                     and module.weight is not None and module.weight.shape == dims
                     and module.bias is not None and module.bias.shape == dims)
        else:
            valid = (type(module) is nn.Linear and (module.in_features, module.out_features) == dims
                     and module.weight.shape == dims[::-1] and module.bias is not None
                     and module.bias.shape == dims[1:])
        if not valid:
            raise ValueError(f"merged belief grid has an invalid {name} projection")


def validate_actor(actor: HistoryActor) -> None:
    """Refuse configurations the merged head does not implement exactly."""
    config = actor.config
    slope = config.negative_slope
    if config.private_rank_layers == 0:
        _mlp_linears(actor.private, config.private_layers if config.private_hidden else 2, slope)
    else:
        _validate_rank_frontend(actor)
    _mlp_linears(actor.action_tower, 2, slope)
    if config.candidate_router_rounds > 0:
        validate_router(
            actor.candidate_router, state_width=config.state_width,
            action_width=config.action_width, width=config.candidate_router_width,
            heads=config.candidate_router_heads, slots=config.candidate_router_slots,
            rounds=config.candidate_router_rounds,
            negative_slope=slope, eps=actor.attention_norm.eps,
        )
        scorer_norms = ()
    else:
        _mlp_linears(actor.fusion[0], 2, slope, config.hidden_norm)
        scorer_norms = _scorer_norms(actor)
    feed = list(actor.feed_forward.children())
    if (len(feed) != 3 or not isinstance(feed[0], nn.Linear) or module_slope(feed[1]) != slope
            or not isinstance(feed[2], nn.Linear)
            or (config.candidate_router_rounds == 0 and not isinstance(actor.fusion[1], nn.Linear))):
        raise ValueError("merged snapshot inference requires the standard history actor head")
    norms = [(actor.attention_norm, config.width), (actor.output_norm, config.width),
             *((n, config.fusion_width) for n in scorer_norms)]
    if any(n.eps != actor.attention_norm.eps for n in scorer_norms):
        raise ValueError("stacked snapshot weights need one layer norm epsilon")
    if config.private_hidden:
        width, state_width = config.width, config.state_width
        trunk = list(actor.trunk.children())
        if len(trunk) != 3 or module_slope(trunk[1]) != slope or any(
            not isinstance(layer, nn.Linear) or layer.bias is None
            or (layer.in_features, layer.out_features) != dims
            for layer, dims in ((actor.query_proj, (state_width, width)),
                                (trunk[0], (state_width + width, config.trunk_hidden)),
                                (trunk[2], (config.trunk_hidden, state_width)))
        ):
            raise ValueError("merged snapshot inference requires the standard decision trunk")
        norms.extend(((actor.trunk_norm, state_width + width), (actor.state_norm, state_width)))
        if any(n.eps != actor.attention_norm.eps for n, _ in norms):
            raise ValueError("stacked snapshot weights need one layer norm epsilon")
    if any(not isinstance(n, nn.LayerNorm) or not n.elementwise_affine or n.bias is None
           or n.normalized_shape != (width,) for n, width in norms):
        raise ValueError("merged snapshot inference requires affine layer norms of the configured widths")
    if config.private_decoder_layers > 0:
        _validate_decoder(actor, actor.attention_norm.eps)
    if config.grid_layers:
        _validate_grid(actor, actor.attention_norm.eps)
    if any(t.dtype != torch.float32 for t in head_parameters(actor)):
        raise ValueError("merged snapshot inference is FP32 only")
    for module in actor.modules():
        if module._forward_hooks or module._forward_pre_hooks:
            raise ValueError("merged snapshot inference bypasses module calls; "
                             "actors with forward hooks are refused")


def _router_values(actor: HistoryActor) -> dict[str, Tensor]:
    """Pack exactly the projection layout used in the ordinary merged router."""
    router = router_parameter_dict(actor.candidate_router)
    for t in range(actor.config.candidate_router_rounds):
        for target, parts in (("kv_proj_x", ("k_proj_x", "v_proj_x")),
                              ("qkv_proj_sa", ("q_proj_sa", "k_proj_sa", "v_proj_sa")),
                              ("kv_proj_b", ("k_proj_b", "v_proj_b"))):
            for field in ("weight", "bias"):
                router[f"rounds.{t}.{target}.{field}"] = torch.cat(
                    [router.pop(f"rounds.{t}.{name}.{field}") for name in parts])
    return {f"cr.{name}": param for name, param in router.items()}


def _head_values(actor: HistoryActor) -> dict[str, Tensor]:
    """One identity's head in the stacked layout: Linear weights as [in, out],
    biases as [1, out], key/value weights split per head (or decoder layers)."""
    cfg = actor.config
    width, heads = cfg.width, cfg.heads
    depth = width // heads
    slope = cfg.negative_slope
    private = (_mlp_linears(actor.private, cfg.private_layers if cfg.private_hidden else 2, slope)
               if cfg.private_rank_layers == 0 else ())
    a0, a1 = _mlp_linears(actor.action_tower, 2, slope)
    f0, f1 = actor.feed_forward[0], actor.feed_forward[2]
    linear = lambda layer, name: {f"{name}_w": layer.weight.t(), f"{name}_b": layer.bias[None]}
    norm = lambda layer, name: {f"{name}_w": layer.weight[None], f"{name}_b": layer.bias[None]}
    values: dict[str, Tensor] = {
        "seat": actor.seat.weight,
        "n1_w": actor.attention_norm.weight[None], "n1_b": actor.attention_norm.bias[None],
        **linear(f0, "f0"), **linear(f1, "f1"),
        "n2_w": actor.output_norm.weight[None], "n2_b": actor.output_norm.bias[None],
        **linear(a0, "a0"), **linear(a1, "a1"),
    }
    if cfg.candidate_router_rounds > 0:
        # Stack once per snapshot in the same fused projection layout as the
        # live router. Only the transient cache changes, never the state dict.
        values.update(_router_values(actor))
    else:
        u0, u1 = _mlp_linears(actor.fusion[0], 2, slope, cfg.hidden_norm)
        u2 = actor.fusion[1]
        values.update({**linear(u0, "u0"), **linear(u1, "u1"), **linear(u2, "u2")})
        for index, layer in enumerate(_scorer_norms(actor)):
            values.update(norm(layer, f"un{index}"))
    for index, layer in enumerate(private):
        values.update(linear(layer, f"p{index}"))
    if cfg.private_rank_layers > 0:
        values.update(rank_encoder_values(actor.rank_encoder))
        if cfg.candidate_rank_readout:
            values.update({"rr.proj_w": actor.cand_rank_proj.weight.t(),
                           "rr.proj_b": actor.cand_rank_proj.bias[None],
                           "rr.norm_w": actor.cand_rank_norm.weight,
                           "rr.norm_b": actor.cand_rank_norm.bias,
                           "rr.gate": actor.cand_rank_gate})
    if cfg.grid_layers:
        for name, module, dims in _grid_modules(actor.grid, cfg):
            values.update((norm if len(dims) == 1 else linear)(module, "bg." + name))
        values["bg.write_gate"] = actor.grid.write_gate
    if cfg.private_hidden:
        values.update({
            **linear(actor.query_proj, "pq"),
            **norm(actor.trunk_norm, "tn"),
            **linear(actor.trunk[0], "t0"), **linear(actor.trunk[2], "t1"),
            **norm(actor.state_norm, "sn"),
        })
    if cfg.private_decoder_layers > 0:
        dec = actor.private_decoder
        values["d_rb"] = dec.reader_bias[None]
        values["d_qround"] = dec.query_round.weight
        if dec.query_slots > 1:
            values["d_slots"] = dec.slot_embeddings
            values.update(linear(dec.slot_proj, "d_sproj"))
        for idx, layer in enumerate(dec.layers):
            values.update({
                **norm(layer.q_ln, f"d{idx}_qln"),
                **linear(layer.q_proj, f"d{idx}_q"),
                **linear(layer.kv_proj, f"d{idx}_kv"),
                **norm(layer.q_norm, f"d{idx}_qn"),
                **norm(layer.k_norm, f"d{idx}_kn"),
                **linear(layer.rel_seat_proj, f"d{idx}_rs"),
                **linear(layer.rel_round_proj, f"d{idx}_rr"),
                **linear(layer.rel_step_proj, f"d{idx}_rt"),
                **linear(layer.out_proj, f"d{idx}_o"),
                **norm(layer.ffn_ln, f"d{idx}_fln"),
                **linear(layer.ffn[0], f"d{idx}_f0"),
                **linear(layer.ffn[2], f"d{idx}_f1"),
            })
    else:
        kv_w, kv_b = actor.kv_proj.weight, actor.kv_proj.bias
        values.update({
            **linear(actor.q_proj, "q"),
            # query-side key weights: (W_k^T q) per head, [heads, depth, width]
            "k_w": kv_w[:width].reshape(heads, depth, width),
            # value weights applied after attention, [heads, width, depth]
            "v_w": kv_w[width:].reshape(heads, depth, width).transpose(1, 2),
            "v_b": kv_b[width:][None],
            **linear(actor.out_proj, "o"),
        })
    return values


def encoder_parameters(actor: HistoryActor) -> tuple[Tensor, ...]:
    """Every parameter of the public stream encoder, from the live registries."""
    result = [actor.public.weight, actor.public.bias, actor.round_embedding.weight,
              actor.phase_embedding.weight, actor.bos, actor.stream_norm.weight,
              actor.stream_norm.bias]
    for layer in actor.stream.layers:
        attention = layer.self_attn
        result += [layer.norm1.weight, layer.norm1.bias, attention.in_proj_weight,
                   attention.in_proj_bias, attention.out_proj.weight, attention.out_proj.bias,
                   layer.norm2.weight, layer.norm2.bias, layer.linear1.weight, layer.linear1.bias,
                   layer.linear2.weight, layer.linear2.bias]
    if actor.round_summarizer is not None:
        # Round summaries are produced by the encoder side of the actor.
        result += list(actor.round_summarizer.parameter_tensors())
    return tuple(result)


def validate_encoder(actor: HistoryActor) -> None:
    """Refuse encoders the merged snapshot encode does not implement exactly."""
    from train.history_attention import validate
    validate(actor.stream)
    width = actor.config.width
    norms = [actor.stream_norm] + [n for layer in actor.stream.layers
                                   for n in (layer.norm1, layer.norm2)]
    summarizer = actor.round_summarizer
    if summarizer is not None and (
            summarizer.tokens != actor.config.round_summary_tokens
            or len(summarizer.layers) != actor.config.round_summary_layers
            or summarizer.negative_slope != actor.config.negative_slope):
        raise ValueError("round summarizer does not match actor.config")
    if (actor.stream.norm is not None
            or any(module_slope(layer.activation) != actor.config.negative_slope
                   for layer in actor.stream.layers)
            or any(not n.elementwise_affine or n.bias is None or n.normalized_shape != (width,)
                   or n.eps != actor.stream_norm.eps for n in norms)
            or any(t.dtype != torch.float32 for t in encoder_parameters(actor))):
        raise ValueError("merged snapshot encoding requires the standard FP32 history encoder")


def _encoder_values(actor: HistoryActor) -> dict[str, Tensor]:
    """One identity's stream encoder in the stacked layout (see ``_head_values``)."""
    linear = lambda layer, name: {f"{name}_w": layer.weight.t(), f"{name}_b": layer.bias[None]}
    norm = lambda layer, name: {f"{name}_w": layer.weight[None], f"{name}_b": layer.bias[None]}
    values = {**linear(actor.public, "e_pub"), "e_round": actor.round_embedding.weight,
              "e_phase": actor.phase_embedding.weight, "e_bos": actor.bos.reshape(-1),
              **norm(actor.stream_norm, "e_out")}
    for index, layer in enumerate(actor.stream.layers):
        attention = layer.self_attn
        values.update({**norm(layer.norm1, f"e{index}_n1"),
                       f"e{index}_in_w": attention.in_proj_weight.t(),
                       f"e{index}_in_b": attention.in_proj_bias[None],
                       **linear(attention.out_proj, f"e{index}_o"),
                       **norm(layer.norm2, f"e{index}_n2"),
                       **linear(layer.linear1, f"e{index}_l1"),
                       **linear(layer.linear2, f"e{index}_l2")})
    if actor.round_summarizer is not None:
        values.update({f"{SUMMARIZER_PREFIX}{name}": value
                       for name, value in actor.round_summarizer.values().items()})
    return values


# Stacked slot capacity grows in steps of SLOT_STEP slots (24 identities: 24 slots,
# 33: 36), not by doubling, and gives back a tail of SHRINK_SLACK or more unused slots.
SLOT_STEP = 4
SHRINK_SLACK = 8
# Opt-in storage for the usual ramp in the number of live versions after
# a resume. This is neither an identity limit nor the number of active rows.
RESERVED_SLOTS = 24


@dataclass
class _Slot:
    index: int
    actor: weakref.ref
    signature: tuple


class SnapshotHeads:
    """Stacked decision-head weights of the frozen snapshot identities.

    One slot per identity. ``slot(identity, actor)`` returns the identity's slot
    after checking that the slot was written from this very actor object
    (weak reference) with the same head parameter signature; otherwise it
    (re)writes the slot first, so a stale stacked copy is never read.
    ``retain`` frees the slots of identities no longer assigned to any match,
    driven by the collector's cache-pruning signal. Only the head is stacked
    unless ``encoder`` is set, which also stacks the public stream encoder for
    ``train.history_paged_cache.merged_encode``; the extra memory is
    ``bytes``. Collector-owned: never actor or checkpoint state. With ``device``
    the stacked copy lives there whatever device the source actors are on (the
    trainer keeps fully merged snapshots on the CPU). Capacity grows in steps of
    ``SLOT_STEP`` slots, one tensor at a time.

    Inside ``frozen_interval`` (the collector's frozen-weight collection) a slot
    checked once is trusted for the rest of the interval, and every slot used in
    it is checked again when it ends, as the public caches' ``frozen_weights``
    does: walking every head parameter at every vector step cost more host time
    than the rest of the step's input planning.
    """

    def __init__(self, capacity: int = 4, *, encoder: bool = False, append_graph: bool = False,
                 decoder_graph: bool = False, router_columns: bool = False,
                 summary_graph: bool = False, summary_pages: bool = False, shared_router=None,
                 reserve_slots: bool = False,
                 device: str | torch.device | None = None) -> None:
        if capacity < 1:
            raise ValueError("slot capacity must be positive")
        self.reserved = RESERVED_SLOTS if reserve_slots else 0
        self.capacity = max(capacity, self.reserved)
        self.encoder = encoder
        self.router_columns = router_columns
        self.shared_router = shared_router
        # Where the stacked copy lives. ``None``: the first written actor's device.
        # An explicit device lets the source actors stay elsewhere (CPU-resident
        # population snapshots): a slot write copies their values over.
        self.device = torch.device(device) if device is not None else None
        self.tensors: dict[str, Tensor] | None = None
        self.by_span: dict[int, dict[str, Tensor]] = {}
        # Bound to the backing weight storage. In-place writes are visible on replay.
        self.router_graph = None
        self.graph_attempts = self.graph_replays = self.graph_captures = 0
        self.short_graph_replays = self.short_graph_captures = 0
        self.readout_checks = self.readout_rejected = self.readout_replays = 0
        self.rank_graphs = {}
        self.rank_graph_attempts = self.rank_graph_replays = self.rank_graph_captures = 0
        self.decoder_graph_enabled = decoder_graph
        self.summary_graph_enabled = summary_graph
        self.summary_pages_enabled = summary_pages
        self.summary_page_graphs = {}
        self.summary_page_attempts = self.summary_page_checks = self.summary_page_rejected = 0
        self.summary_page_writes = self.summary_page_captures = 0
        self.summary_graph = None
        self.summary_graph_attempts = self.summary_graph_replays = self.summary_graph_captures = 0
        self.summary_graph_checks = self.summary_graph_rejected = 0
        self.decoder_graph = None
        self.decoder_graph_attempts = self.decoder_graph_replays = self.decoder_graph_captures = 0
        self.append_graph_enabled = append_graph
        self.append_graph = None
        self.append_graph_attempts = self.append_graph_replays = self.append_graph_captures = 0
        self.eps: float | None = None
        self.config = None
        self.slots: dict[int, _Slot] = {}
        self.writes = 0
        # identity -> actor verified in the current frozen interval (None: no interval)
        self._interval: dict[int, weakref.ref] | None = None

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.tensors or {}).values())

    def _drop_graphs(self) -> None:
        """Captured kernels hold addresses in the current stacked tables."""
        self.router_graph = self.append_graph = None
        self.summary_graph = None
        self.summary_page_graphs.clear()
        self.decoder_graph = None
        self.rank_graphs.clear()

    def _invalidate(self) -> None:
        """Drop the whole stacked copy after a failed resize, shrink or slot write.

        An allocation or copy that raises partway (for example out of memory)
        would otherwise leave ``tensors`` half resized or a slot half written
        while ``slots`` still names live identities. Every identity is then
        rewritten from its source actor on its next ``slot`` call."""
        self._drop_graphs()
        self.by_span.clear()
        self.tensors = None
        self.slots.clear()
        self.capacity = max(SLOT_STEP, self.reserved)
        self.config = None
        self.eps = None

    def _index_spans(self, capacity: int) -> None:
        # Layouts use the first S slots, including any gaps. Reuse views while
        # the backing storage lives; in-place slot rewrites are visible in every span.
        self.by_span = {s: {name: tensor[:s] for name, tensor in self.tensors.items()}
                        for s in range(1, capacity)}
        self.by_span[capacity] = self.tensors

    def _allocate(self, values: dict[str, Tensor], capacity: int) -> None:
        """(Re)size every stacked tensor to ``capacity`` slots, keeping the
        existing slots. One tensor at a time: the old copy of a tensor is
        dropped as soon as the new one holds its slots, so a resize never keeps
        two full stacked copies alive at once. A failure invalidates the cache."""
        device = self.device if self.device is not None else next(iter(values.values())).device
        self._drop_graphs()
        self.by_span.clear()  # release views before resizing one tensor at a time
        old = self.tensors if self.tensors is not None else {}
        self.tensors = {}
        try:
            for name, value in values.items():
                # The grouped projection kernel reads W[k, n] through explicit
                # strides. Keep its [slot, output, input] interface and pack
                # common router matrices just once per slot write.
                if (self.router_columns and name.startswith("cr.") and name.endswith(".weight")
                        and value.shape in ((384, 384), (768, 384), (1536, 384), (384, 1536))):
                    n, k = value.shape
                    tensor = torch.zeros((capacity, k, n), dtype=value.dtype, device=device).transpose(1, 2)
                else:
                    tensor = torch.zeros((capacity, *value.shape), dtype=value.dtype, device=device)
                previous = old.pop(name, None)
                if previous is not None:
                    kept = min(len(previous), capacity)
                    tensor[:kept].copy_(previous[:kept])
                    del previous
                self.tensors[name] = tensor
            self._index_spans(capacity)
        except BaseException:
            old.clear()
            self._invalidate()
            raise
        old.clear()
        self.capacity = capacity
        self.device = device

    @staticmethod
    def _rounded(slots: int) -> int:
        """Capacity for ``slots`` slots: the next multiple of ``SLOT_STEP``."""
        return max(SLOT_STEP, -(-slots // SLOT_STEP) * SLOT_STEP)

    def _free_index(self) -> int:
        used = {slot.index for slot in self.slots.values()}
        return next(i for i in range(len(used) + 1) if i not in used)

    def _signature(self, actor: HistoryActor) -> tuple:
        signature = head_signature(actor)
        if self.encoder:
            signature += tuple((id(t), t._version, t.data_ptr(), t.dtype, t.device)
                               for t in encoder_parameters(actor))
        return signature

    @contextmanager
    def frozen_interval(self):
        """Trust each slot after its first check until the interval ends; then
        check every slot used in it again. A change raises (the caller discards
        that rollout) and drops the stale slot, so the next call rewrites it."""
        if self._interval is not None:
            raise RuntimeError("nested frozen snapshot-head intervals are unsupported")
        self._interval = {}
        failed = False
        try:
            yield self
        except BaseException:
            failed = True
            raise
        finally:
            used, self._interval = self._interval, None
            changed = []
            for identity, ref in used.items():
                record, actor = self.slots.get(identity), ref()
                if (record is not None and actor is not None and record.actor() is actor
                        and record.signature != self._signature(actor)):
                    del self.slots[identity]
                    changed.append(identity)
            if changed and not failed:
                raise RuntimeError(f"snapshot weights changed during frozen collection: "
                                   f"identities {changed}")

    def _values(self, actor: HistoryActor) -> dict[str, Tensor]:
        values = _head_values(actor)
        if self.encoder:
            values.update(_encoder_values(actor))
        if self.decoder_graph_enabled:
            from train.history_decoder_graph import pack_queries
            pack_queries(values, actor.config.private_decoder_layers)
        return values

    @torch.no_grad()
    def slot(self, identity: int, actor: HistoryActor) -> int:
        record = self.slots.get(int(identity))
        if self._interval is not None:
            verified = self._interval.get(int(identity))
            if (verified is not None and verified() is actor and record is not None
                    and record.actor() is actor):
                return record.index
        signature = self._signature(actor)
        if record is not None and record.actor() is actor and record.signature == signature:
            if self._interval is not None:
                self._interval[int(identity)] = weakref.ref(actor)
            return record.index
        validate_actor(actor)
        eps = actor.attention_norm.eps
        if self.encoder:
            validate_encoder(actor)
            if actor.stream_norm.eps != eps:
                raise ValueError("stacked snapshot weights need one layer norm epsilon")
        if self.config is not None and (actor.config != self.config or eps != self.eps
                                        or actor.output_norm.eps != eps):
            raise ValueError("stacked snapshot heads require one architecture")
        source = values = self._values(actor)
        if self.shared_router is not None:
            table = self.shared_router.table
            if not table or not table.keys() <= values.keys():
                raise RuntimeError("missing shared projection table")
            values = {name: value for name, value in source.items() if name not in table}
        index = record.index if record is not None else self._free_index()
        if self.tensors is None:
            self._allocate(values, max(self.capacity, self._rounded(index + 1)))
        elif index >= self.capacity:
            self._allocate(values, self._rounded(index + 1))
        if self.tensors.keys() != values.keys():
            raise ValueError("stacked snapshot heads require one architecture")
        for name, value in values.items():
            target = self.tensors[name]
            if target.shape[1:] != value.shape or target.dtype != value.dtype:
                raise ValueError("stacked snapshot heads require one architecture and dtype")
        # Drop the identity's record before overwriting: a copy that fails partway
        # leaves no record that still trusts the half-written slot (and the whole
        # stacked copy is invalidated, so no other slot is read from it either).
        self.slots.pop(int(identity), None)
        try:
            if self.shared_router is not None:
                self.shared_router.bind(index, identity, actor, source)
            for name, value in values.items():
                self.tensors[name][index].copy_(value)
        except BaseException:
            self._invalidate()
            raise
        self.config, self.eps = actor.config, eps
        self.slots[int(identity)] = _Slot(index, weakref.ref(actor), signature)
        self.writes += 1
        if self._interval is not None:
            self._interval[int(identity)] = weakref.ref(actor)
        return index

    @torch.no_grad()
    def stale(self, identity: int, actor: HistoryActor) -> list[str]:
        """Names of the identity's stacked tensors that differ from ``actor`` now.

        Compares contents, not signatures: an in-place update need not advance
        ``Tensor._version`` (fused Adam), so a matching signature does not
        prove that a trained actor's slot is current. Costs one pass over the
        weights; meant for the rare slot that is trusted instead of rewritten.
        """
        record = self.slots.get(int(identity))
        if record is None or self.tensors is None:
            return []
        values = self._values(actor)
        differs = []
        for name, value in values.items():
            if self.shared_router is not None and name in self.shared_router.table:
                physical = self.shared_router.index[record.index]
                stored = self.shared_router.table[name][physical]
            else:
                stored = self.tensors[name][record.index]
            # Exact match, with NaN equal to NaN: diverged weights are not stale ones.
            differs.append(~torch.isclose(stored, value.to(stored.device), rtol=0.0, atol=0.0,
                                          equal_nan=True).all())
        flags = torch.stack(differs).tolist() if differs else []
        return [name for name, changed in zip(values, flags) if changed]

    def retain(self, identities) -> None:
        keep = {int(i) for i in identities}
        for identity in [i for i in self.slots if i not in keep]:
            del self.slots[identity]
        if self.tensors is None:
            return
        # Give back a long unused tail. Slots keep their indices (only slots past
        # the highest live one are cut), and the SHRINK_SLACK hysteresis against
        # SLOT_STEP growth keeps the capacity from flipping on every step.
        live = max((r.index for r in self.slots.values()), default=-1) + 1
        need = self._rounded(max(live, self.reserved))
        if self.capacity - need >= SHRINK_SLACK:
            self._drop_graphs()
            self.by_span.clear()
            try:
                for name in list(self.tensors):
                    self.tensors[name] = self.tensors[name][:need].clone()
                self._index_spans(need)
            except BaseException:
                self._invalidate()
                raise
            self.capacity = need

    def metrics(self) -> dict:
        values = dict(bytes=self.bytes, capacity=self.capacity if self.tensors is not None else 0,
                      slots=len(self.slots), writes=self.writes)
        if self.shared_router is not None:
            shared = self.shared_router
            values.update(shared_matrix_capacity=shared.capacity,
                          shared_matrix_bytes=shared.flat.numel() * shared.flat.element_size(),
                          shared_matrix_writes=shared.writes, shared_matrix_allocations=shared.allocations)
            if shared.trim_growth:
                values["shared_matrix_growth_trims"] = shared.growth_trims
            if shared.share_learner:
                values["shared_matrix_learner_checks"] = shared.learner_checks
            if shared.head_weights:
                values["shared_matrix_head_bytes"] = sum(
                    t.numel() * t.element_size() for k, t in shared.table.items() if not k.startswith("cr."))
        if self.graph_attempts:
            values.update(graph_attempts=self.graph_attempts, graph_replays=self.graph_replays,
                          graph_captures=self.graph_captures)
        if self.short_graph_replays:
            values.update(short_graph_replays=self.short_graph_replays,
                          short_graph_captures=self.short_graph_captures)
        if self.readout_checks:
            values.update(readout_checks=self.readout_checks, readout_rejected=self.readout_rejected,
                          readout_replays=self.readout_replays)
        if self.rank_graph_attempts:
            values.update(rank_graph_attempts=self.rank_graph_attempts,
                          rank_graph_replays=self.rank_graph_replays,
                          rank_graph_captures=self.rank_graph_captures)
        if self.decoder_graph_attempts:
            values.update(decoder_graph_attempts=self.decoder_graph_attempts,
                          decoder_graph_replays=self.decoder_graph_replays,
                          decoder_graph_captures=self.decoder_graph_captures)
        if self.append_graph_attempts:
            values.update(append_graph_attempts=self.append_graph_attempts,
                          append_graph_replays=self.append_graph_replays,
                          append_graph_captures=self.append_graph_captures)
        if self.summary_graph_attempts:
            values.update(summary_graph_attempts=self.summary_graph_attempts,
                          summary_graph_replays=self.summary_graph_replays,
                          summary_graph_captures=self.summary_graph_captures,
                          summary_graph_checks=self.summary_graph_checks,
                          summary_graph_rejected=self.summary_graph_rejected)
        if self.summary_page_attempts:
            values.update(summary_page_attempts=self.summary_page_attempts,
                          summary_page_checks=self.summary_page_checks,
                          summary_page_rejected=self.summary_page_rejected,
                          summary_page_writes=self.summary_page_writes,
                          summary_page_captures=self.summary_page_captures)
        return values


@dataclass
class MergedLayout:
    """Host-side layout of one merged snapshot call (collector order)."""
    rows: np.ndarray            # batch rows of the merged call, identity order
    group_rows: list[tuple[int, int]]      # [begin, end) of each identity's rows
    group_streams: list[tuple[int, int]]   # [begin, end) of each identity's streams
    arrays: tuple[np.ndarray, ...]         # LAYOUT_FIELDS, uploaded with the step
    draws: list[tuple[int, int]]           # uniform buffer slice of each identity
    slots: int                  # S: highest used slot + 1
    rows_per_slot: int          # M
    cands_per_slot: int         # Cm
    table_width: int            # Kmax
    length: int                 # T: longest public prefix + BOS
    streams: int
    identity_streams: bool      # every row reads its own stream, in row order
    group_cands: list[tuple[int, int]]     # [begin, end) of each identity's real candidates


def merged_layout(groups, slots: list[int], prefix: np.ndarray, obs: np.ndarray,
                  seat: np.ndarray, cand: np.ndarray, offsets: np.ndarray,
                  counts: np.ndarray, env_id: np.ndarray, match_id: np.ndarray,
                  *, padded_candidates: bool = True,
                  context_prefix: np.ndarray | None = None,
                  ) -> MergedLayout:
    """Index arrays placing every snapshot group's rows and candidates into the
    slot-padded layout. ``groups`` are the collector's per-identity groups in
    identity order and ``slots`` their ``SnapshotHeads`` slots.
    ``padded_candidates=False`` omits the legacy ``[S, Cm]`` candidate scatter
    arrays used only by the padded legacy fusion scorer. ``context_prefix``
    (round-summary actors, one entry per step row): the positions each decision
    reads of its compact context; the memory length follows it instead of the
    streams' public prefixes."""
    rows = np.concatenate([g.rows for g in groups])
    n = len(rows)
    row_counts = counts[rows]
    S = max(slots) + 1
    row_numbers = np.arange(n, dtype=np.int64)
    seat_rows = seat[rows]
    cand_row = np.repeat(row_numbers, row_counts)
    candidate_numbers = np.arange(len(cand_row), dtype=np.int64)
    if len(groups) == 1:
        # A single identity needs no group expansion or cumulative boundaries.
        # This is common while the population is first filling.
        slot = slots[0]
        M, Cm = n, len(cand_row)
        K = max(int(groups[0].max_candidates), 1)
        row_pad = slot * M + row_numbers
        seat_pad = np.zeros(S * M, np.int64)
        seat_pad[row_pad] = slot * 4 + seat_rows
        uniform_base = row_numbers * K
        uniform_width = np.full(n, K, np.int64)
        cand_pad = slot * Cm + candidate_numbers if padded_candidates else np.empty(0, np.int64)
        group_rows = [(0, n)]
        group_cands = [(0, len(cand_row))]
        draws = [(0, n * K)]
    else:
        sizes = np.asarray([len(g.rows) for g in groups], np.int64)
        widths = np.asarray([max(int(g.max_candidates), 1) for g in groups], np.int64)
        slot_ids = np.asarray(slots, np.int64)
        row_ends = np.cumsum(sizes)
        row_starts = row_ends - sizes
        M = int(sizes.max())
        group_cands_arr = np.add.reduceat(row_counts, row_starts)
        Cm = int(group_cands_arr.max())
        K = int(widths.max())
        # Build the row/candidate scatter indices once across all identities.
        # The old per-identity repeat/arange calls cost more than this arithmetic
        # when many frozen policies contribute only a few rows each.
        row_local = row_numbers - np.repeat(row_starts, sizes)
        row_pad = np.repeat(slot_ids * M, sizes) + row_local
        seat_pad = np.zeros(S * M, np.int64)
        seat_pad[row_pad] = np.repeat(slot_ids * 4, sizes) + seat_rows
        draws_per_group = sizes * widths
        draw_ends = np.cumsum(draws_per_group)
        draw_starts = draw_ends - draws_per_group
        uniform_width = np.repeat(widths, sizes)
        uniform_base = np.repeat(draw_starts, sizes) + uniform_width * row_local
        cand_starts = np.cumsum(group_cands_arr) - group_cands_arr
        cand_pad = (candidate_numbers + np.repeat(slot_ids * Cm - cand_starts, group_cands_arr)
                    if padded_candidates else np.empty(0, np.int64))
        group_cands = list(zip(cand_starts.tolist(), (cand_starts + group_cands_arr).tolist()))
        group_rows = list(zip(row_starts.tolist(), row_ends.tolist()))
        draws = list(zip(draw_starts.tolist(), draw_ends.tolist()))
    if padded_candidates:
        cand_state_pad = np.zeros(S * Cm, np.int64)
        cand_state_pad[cand_pad] = row_pad[cand_row]
    else:
        cand_state_pad = np.empty(0, np.int64)
    group_streams = []
    stream = np.empty(n, np.int64)
    stream_base = 0
    for group, (begin, end) in zip(groups, group_rows):
        size = len(group.rows)
        if group.one_decision_per_stream:
            # Collector keys preserve first-row order, so unique keys already
            # have exactly this stream index; avoid rebuilding their lookup.
            stream[begin:end] = np.arange(stream_base, stream_base + size, dtype=np.int64)
        else:
            keys = zip(env_id[group.rows].tolist(), match_id[group.rows].tolist())
            local = {key: i for i, key in enumerate(group.keys)}
            stream[begin:end] = stream_base + np.fromiter(
                (local[k] for k in keys), dtype=np.int64, count=size)
        group_streams.append((stream_base, stream_base + len(group.keys)))
        stream_base += len(group.keys)
    local_cand = candidate_numbers - (np.cumsum(row_counts) - row_counts)[cand_row]
    src = offsets[rows][cand_row] + local_cand
    if context_prefix is not None:
        length = int(np.max(context_prefix[rows])) + 1
    else:
        length = max(int(p) for g in groups for p in (s.prefix for s in g.streams)) + 1
    arrays = (feature_rows(obs, rows), seat_rows, prefix[rows],
              feature_rows(cand, src),
              row_pad, seat_pad, stream, cand_pad, cand_state_pad, cand_row,
              cand_row * K + local_cand, uniform_base, uniform_width - 1)
    return MergedLayout(rows, group_rows, group_streams, arrays, draws, S, M, Cm, K, length,
                        stream_base, bool(np.array_equal(stream, row_numbers)), group_cands)


def _linear(x: Tensor, heads: SnapshotHeads, name: str, slots: int) -> Tensor:
    tensors = heads.by_span[slots]
    key = f"{name}_w"
    shared = heads.shared_router
    w = (shared.dense_weight(key, slots) if shared is not None and key in shared.table
         else tensors[key])
    return torch.baddbmm(tensors[f"{name}_b"], x, w)


def _norm(x: Tensor, heads: SnapshotHeads, name: str, slots: int, eps: float) -> Tensor:
    tensors = heads.by_span[slots]
    normalized = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return torch.addcmul(tensors[f"{name}_b"], normalized, tensors[f"{name}_w"])


def _pad(values: Tensor, index: Tensor, size: int) -> Tensor:
    out = values.new_zeros((size, *values.shape[1:]))
    return out.index_copy_(0, index, values)


def _slot_layout(slots: Sequence[int]) -> tuple[np.ndarray, int, int]:
    """Row ``i`` of slot ``s`` sits at ``s * M + rank``: ``(padded index, S, M)``."""
    seen: dict[int, int] = {}
    rank = np.empty(len(slots), np.int64)
    for i, slot in enumerate(slots):
        rank[i] = seen.get(int(slot), 0)
        seen[int(slot)] = int(rank[i]) + 1
    M = max(seen.values())
    S = max(int(s) for s in slots) + 1
    return np.asarray(slots, np.int64) * M + rank, S, M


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


def decoder_extra_arrays(
    layout: MergedLayout,
    slots: Sequence[int],
    round_index: np.ndarray,
    effective: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Build ``(round_rows, stream_pad)`` host arrays for merged decoder inference;
    with ``effective`` (round-summary actors: the context positions every step row
    reads) also ``eff_rows``, last."""
    round_rows = np.ascontiguousarray(round_index[layout.rows], dtype=np.int64)
    stream_slot = np.empty(layout.streams, dtype=np.int64)
    local_idx = np.empty(layout.streams, dtype=np.int64)
    seen: dict[int, int] = {}
    for (first, last), slot in zip(layout.group_streams, slots):
        s = int(slot)
        count = last - first
        start = seen.get(s, 0)
        stream_slot[first:last] = s
        local_idx[first:last] = np.arange(start, start + count, dtype=np.int64)
        seen[s] = start + count
    ms = max(seen.values(), default=1)
    stream_pad = np.ascontiguousarray(stream_slot * ms + local_idx, dtype=np.int64)
    if effective is not None:
        return round_rows, stream_pad, np.ascontiguousarray(effective[layout.rows], dtype=np.int64)
    return round_rows, stream_pad


def _resolve_stream_pad(
    layout: MergedLayout,
    group_slots: Sequence[int] | None,
    fields: dict[str, Tensor],
    device: torch.device,
) -> tuple[Tensor, int]:
    """Return ``(stream_pad, max_streams_per_slot)`` on ``device`` without host syncs when ``group_slots`` is given."""
    slots_seq = group_slots
    if slots_seq is None:
        m = layout.rows_per_slot
        slots_seq = [int((fields["row_pad"][begin] // m).item()) for begin, _ in layout.group_rows]
    seen: dict[int, int] = {}
    if "stream_pad" in fields:
        for (first, last), slot in zip(layout.group_streams, slots_seq):
            s = int(slot)
            seen[s] = seen.get(s, 0) + (last - first)
        return fields["stream_pad"].to(device=device, dtype=torch.long), max(seen.values(), default=1)
    stream_slot = np.empty(layout.streams, dtype=np.int64)
    local_idx = np.empty(layout.streams, dtype=np.int64)
    for (first, last), slot in zip(layout.group_streams, slots_seq):
        s = int(slot)
        count = last - first
        start = seen.get(s, 0)
        stream_slot[first:last] = s
        local_idx[first:last] = np.arange(start, start + count, dtype=np.int64)
        seen[s] = start + count
    ms = max(seen.values(), default=1)
    stream_pad = torch.as_tensor(stream_slot * ms + local_idx, device=device, dtype=torch.long)
    return stream_pad, ms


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
            kv = torch.baddbmm(tensors[f"d{idx}_kv_b"][stream_slots], memory,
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
        out = F.scaled_dot_product_attention(q_r, k_own, v_own, attn_mask=mask, dropout_p=0.0)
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


@dataclass(frozen=True)
class _CandBucket:
    """One candidate-linear execution bucket over non-empty snapshot identities."""
    slots: tuple[int, ...]
    width: int
    slices: tuple[tuple[int, int], ...]
    slot_tensor: Tensor | None = None
    src: Tensor | None = None
    dst: Tensor | None = None

    @property
    def single(self) -> bool:
        return len(self.slots) == 1

    @property
    def padded_rows(self) -> int:
        return len(self.slots) * self.width


def _plan_candidate_buckets(slots_seq: Sequence[int],
                            group_cands: Sequence[tuple[int, int]],
                            device: torch.device,
                            launch_penalty: int = 64) -> list[_CandBucket]:
    """Partition active identities into length-sorted candidate buckets.

    Uses exact 1D dynamic programming over the active identities (typically <= 20)
    to minimize ``sum(B_k * max_k + launch_penalty)``: balanced identities collapse
    into one ``baddbmm``, while long-tail outliers isolate into their own single-
    identity buckets with zero padding.
    """
    items = [(int(slot), begin, end, end - begin)
             for slot, (begin, end) in zip(slots_seq, group_cands) if end > begin]
    if not items:
        return []
    ordered = sorted(items, key=lambda it: it[3])
    k = len(ordered)
    dp = [0] + [1 << 60] * k
    prev = [0] * (k + 1)
    for end_i in range(1, k + 1):
        max_c = ordered[end_i - 1][3]
        for start_i in range(end_i):
            cost = dp[start_i] + (end_i - start_i) * max_c + launch_penalty
            if cost < dp[end_i]:
                dp[end_i] = cost
                prev[end_i] = start_i
    ranges: list[tuple[int, int]] = []
    cur = k
    while cur > 0:
        ranges.append((prev[cur], cur))
        cur = prev[cur]
    ranges.reverse()

    buckets: list[_CandBucket] = []
    for a, b in ranges:
        part = ordered[a:b]
        slot_tuple = tuple(it[0] for it in part)
        slice_tuple = tuple((it[1], it[2]) for it in part)
        width = part[-1][3]
        if len(part) == 1:
            buckets.append(_CandBucket(slot_tuple, width, slice_tuple))
        else:
            src_np = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in slice_tuple])
            dst_np = np.concatenate([np.arange(idx * width, idx * width + (hi - lo), dtype=np.int64)
                                     for idx, (lo, hi) in enumerate(slice_tuple)])
            indices = upload_arrays((np.asarray(slot_tuple, np.int64), src_np, dst_np), device)
            buckets.append(_CandBucket(slot_tuple, width, slice_tuple, *indices))
    return buckets


def _merged_candidate_router(
    heads: SnapshotHeads,
    layout: MergedLayout,
    fields: dict[str, Tensor],
    state: Tensor,
    actions: Tensor,
    group_slots: Sequence[int] | None,
    *,
    use_triton: bool = False,
    cand_addon: Tensor | None = None,
    exchange=None,
) -> Tensor:
    """Batched unpadded snapshot router forward over stacked ``SnapshotHeads`` weights.

    Board-side layers run once over ``[S, M * slots, D]``; candidate LayerNorms and
    gates run once over all real candidates; report and feedback cross-attention run
    once across all identities with zero candidate padding; candidate linear layers
    use bounded-padding length buckets (1–3 ``baddbmm`` calls instead of one Python
    loop per identity).
    """
    tensors, cfg = heads.by_span[layout.slots], heads.config
    S, M = layout.slots, layout.rows_per_slot
    rows = len(layout.rows)
    total_cands = actions.shape[0]
    if total_cands == 0 or rows == 0:
        return state.new_empty(0)
    D = cfg.candidate_router_width
    H = cfg.candidate_router_heads
    B_slots = cfg.candidate_router_slots
    R = cfg.candidate_router_rounds
    d = D // H
    scale = d ** -0.5
    slope = cfg.negative_slope
    eps = heads.eps
    if use_triton:
        require_router_triton(state.device, state.dtype, B_slots, d)

    row_pad = fields["row_pad"]
    cand_row = fields["cand_row"]
    row_slots = row_pad // M
    cand_slots = row_slots[cand_row]
    slots_seq = (group_slots if group_slots is not None else
                 [int((row_pad[begin] // M).item()) for begin, _ in layout.group_rows])
    buckets = _plan_candidate_buckets(slots_seq, layout.group_cands, actions.device)
    if not buckets:
        return state.new_empty(0)
    # Candidates are in row order. Avoid a CUDA sync for bincount's output size.
    cand_offsets = (torch.searchsorted(cand_row, torch.arange(rows + 1, device=cand_row.device))
                    if use_triton else None)

    def board_linear(x_b: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"].transpose(-2, -1)
        b = tensors[f"cr.{name}.bias"].unsqueeze(1)
        return torch.baddbmm(b, x_b, w)

    def board_norm(x_b: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"]
        b = tensors[f"cr.{name}.bias"]
        dim = w.shape[-1]
        shape = (S, *([1] * (x_b.ndim - 2)), dim)
        return torch.addcmul(b.view(shape), F.layer_norm(x_b, (dim,), eps=eps), w.view(shape))

    def cand_norm(x_c: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"].index_select(0, cand_slots)
        b = tensors[f"cr.{name}.bias"].index_select(0, cand_slots)
        dim = w.shape[-1]
        if x_c.ndim == 3:
            w = w[:, None, :]
            b = b[:, None, :]
        return torch.addcmul(b, F.layer_norm(x_c, (dim,), eps=eps), w)

    def cand_linear(x_c: Tensor, name: str) -> Tensor:
        w_all = tensors[f"cr.{name}.weight"]
        b_all = tensors[f"cr.{name}.bias"]
        out_dim = b_all.shape[-1]
        if len(buckets) == 1 and buckets[0].single:
            slot = buckets[0].slots[0]
            lo, hi = buckets[0].slices[0]
            return torch.addmm(b_all[slot], x_c[lo:hi], w_all[slot].t())
        out = x_c.new_empty((total_cands, out_dim))
        in_dim = x_c.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                out[lo:hi] = torch.addmm(b_all[slot], x_c[lo:hi], w_all[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = x_c.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, x_c.index_select(0, bk.src))
                y = torch.baddbmm(b_all[bk.slot_tensor, None, :], buf.view(B, bk.width, in_dim),
                                  w_all[bk.slot_tensor].transpose(-2, -1))
                out.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))
        return out

    def cand_mlp2(x_c: Tensor, first: str, second: str) -> Tensor:
        w0_all, b0_all = tensors[f"cr.{first}.weight"], tensors[f"cr.{first}.bias"]
        w1_all, b1_all = tensors[f"cr.{second}.weight"], tensors[f"cr.{second}.bias"]
        out_dim = b1_all.shape[-1]
        if len(buckets) == 1 and buckets[0].single:
            slot = buckets[0].slots[0]
            lo, hi = buckets[0].slices[0]
            h = activate(torch.addmm(b0_all[slot], x_c[lo:hi], w0_all[slot].t()), slope)
            return torch.addmm(b1_all[slot], h, w1_all[slot].t())
        out = x_c.new_empty((total_cands, out_dim))
        in_dim = x_c.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                h = activate(torch.addmm(b0_all[slot], x_c[lo:hi], w0_all[slot].t()), slope)
                out[lo:hi] = torch.addmm(b1_all[slot], h, w1_all[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = x_c.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, x_c.index_select(0, bk.src))
                h = activate(torch.baddbmm(b0_all[bk.slot_tensor, None, :],
                                           buf.view(B, bk.width, in_dim),
                                           w0_all[bk.slot_tensor].transpose(-2, -1)), slope)
                y = torch.baddbmm(b1_all[bk.slot_tensor, None, :], h,
                                  w1_all[bk.slot_tensor].transpose(-2, -1))
                out.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))
        return out

    # Prelude: action_tower (a0 -> a1) + cand_in_proj in one bucket pass, plus board_in_proj.
    a0_w, a0_b = tensors["a0_w"], tensors["a0_b"]
    a1_w, a1_b = tensors["a1_w"], tensors["a1_b"]
    ci_w, ci_b = tensors["cr.cand_in_proj.weight"], tensors["cr.cand_in_proj.bias"]
    if len(buckets) == 1 and buckets[0].single:
        slot = buckets[0].slots[0]
        lo, hi = buckets[0].slices[0]
        h = activate(torch.addmm(a0_b[slot, 0], actions[lo:hi], a0_w[slot]), slope)
        h = activate(torch.addmm(a1_b[slot, 0], h, a1_w[slot]), slope)
        cand_proj = torch.addmm(ci_b[slot], h, ci_w[slot].t())
    else:
        cand_proj = actions.new_empty((total_cands, D))
        in_dim = actions.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                h = activate(torch.addmm(a0_b[slot, 0], actions[lo:hi], a0_w[slot]), slope)
                h = activate(torch.addmm(a1_b[slot, 0], h, a1_w[slot]), slope)
                cand_proj[lo:hi] = torch.addmm(ci_b[slot], h, ci_w[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = actions.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, actions.index_select(0, bk.src))
                h = activate(torch.baddbmm(a0_b[bk.slot_tensor], buf.view(B, bk.width, in_dim),
                                           a0_w[bk.slot_tensor]), slope)
                h = activate(torch.baddbmm(a1_b[bk.slot_tensor], h, a1_w[bk.slot_tensor]), slope)
                y = torch.baddbmm(ci_b[bk.slot_tensor, None, :], h,
                                  ci_w[bk.slot_tensor].transpose(-2, -1))
                cand_proj.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))

    board_0 = board_linear(state, "board_in_proj").view(S, M * B_slots, D)
    state_cand = board_linear(state, "state_to_cand").reshape(S * M, D)[row_pad][cand_row]
    cand_0 = cand_proj + state_cand
    if cand_addon is not None:
        cand_0 = cand_0 + cand_addon
    b, x = board_0, cand_0

    for t in range(R):
        rp = f"rounds.{t}."
        if exchange is not None:
            board_rows = b.view(S * M, B_slots, D).index_select(0, row_pad)
            b = _pad(exchange(t, board_rows), row_pad, S * M).view(S, M * B_slots, D)
        b_in, x_in = b, x

        # Step 1: candidates report to the 8 board slots (one unpadded call across all identities).
        b1 = board_norm(b_in, rp + "ln_b1")
        q_b_pad = board_norm(board_linear(b1, rp + "q_proj_b").view(S, M * B_slots * H, d),
                             rp + "q_norm_b")
        q_b = q_b_pad.view(S * M, B_slots, H, d)[row_pad]
        x1 = cand_norm(x_in, rp + "ln_x1")
        k_raw, v_raw = cand_linear(x1, rp + "kv_proj_x").chunk(2, -1)
        k_x = cand_norm(k_raw.view(total_cands, H, d), rp + "k_norm_x")
        v_x = v_raw.view(total_cands, H, d)
        agg_b_rows = report_attention(
            q_b, k_x, v_x, cand_row, rows, offsets=cand_offsets, use_triton=use_triton,
        ).reshape(rows, B_slots * D)
        agg_b = _pad(agg_b_rows, row_pad, S * M).view(S, M * B_slots, D)
        b_mid = b_in + board_linear(agg_b, rp + "out_proj_b")

        # Board self-attention and FFN (batched across all slots).
        bsa = board_norm(b_mid, rp + "ln_b_sa")
        q_sa, k_sa, v_sa = board_linear(bsa, rp + "qkv_proj_sa").view(
            S, M, B_slots, 3, H, d).unbind(3)
        q_sa = board_norm(q_sa, rp + "q_norm_sa").transpose(2, 3)
        k_sa = board_norm(k_sa, rp + "k_norm_sa").transpose(2, 3)
        v_sa = v_sa.transpose(2, 3)
        sa_scores = torch.matmul(q_sa.float(), k_sa.float().transpose(-2, -1)) * scale
        sa_attn = F.softmax(sa_scores, dim=-1)
        sa_out = torch.matmul(sa_attn, v_sa.float()).transpose(2, 3).reshape(
            S, M * B_slots, D).to(v_sa.dtype)
        b_mid = b_mid + board_linear(sa_out, rp + "out_proj_sa")
        b_h = activate(board_linear(board_norm(b_mid, rp + "ln_b2"), rp + "board_ffn.0"), slope)
        b_new = b_mid + board_linear(b_h, rp + "board_ffn.2")
        b_next = b + tensors["cr.g_b"].select(1, t).view(S, 1, D) * (b_new - b_in)

        # Step 2: board feedback to candidates (one unpadded call across all identities).
        x2 = cand_norm(x_in, rp + "ln_x2")
        q_x = cand_norm(cand_linear(x2, rp + "q_proj_x").view(total_cands, H, d), rp + "q_norm_x")
        b3 = board_norm(b_next, rp + "ln_b3")
        k_b_pad, v_b_pad = board_linear(b3, rp + "kv_proj_b").view(
            S, M * B_slots, 2, H, d).unbind(2)
        k_b = board_norm(k_b_pad, rp + "k_norm_b").view(S * M, B_slots, H, d)[row_pad]
        v_b = v_b_pad.view(S * M, B_slots, H, d)[row_pad]
        agg_x = feedback_attention(
            q_x, k_b, v_b, cand_row, offsets=cand_offsets, use_triton=use_triton,
        ).reshape(total_cands, D)
        x_mid = x_in + cand_linear(agg_x, rp + "out_proj_x")
        x3 = cand_norm(x_mid, rp + "ln_x3")
        x_new = x_mid + cand_mlp2(x3, rp + "cand_ffn.0", rp + "cand_ffn.2")
        x_next = x + tensors["cr.g_x"][cand_slots, t] * (x_new - x_in)
        b, x = b_next, x_next

    x_out = cand_norm(x, "coda_norm")
    return cand_mlp2(x_out, "score_head.0", "score_head.2").squeeze(-1)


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
    projected = torch.baddbmm(tensors["rr.proj_b"], rank_tokens.reshape(S, -1, rank_tokens.shape[-1]),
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
        packed = torch.baddbmm(b, padded, w).view(layout.slots * width, seq_len, -1)[pad]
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
    decoder_kv=None,
    grid_kv: tuple[Tensor, Tensor] | None = None,
    load_public: Callable[[], tuple] | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Log-probability of every snapshot candidate, ``[sum_k]``, in merged order.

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
    if grouped_tiles and (not grouped_router or torch.backends.cuda.matmul.allow_tf32):
        raise ValueError("grouped_tiles needs IEEE FP32 grouped inference")
    if heads.router_columns and (not grouped_router or torch.backends.cuda.matmul.allow_tf32):
        raise ValueError("router_columns needs IEEE FP32 grouped inference")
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
                eps=heads.eps, groups=rank_groups, shared_router=heads.shared_router)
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
        extra = afterstate_features(fields["obs"], cand_float, fields["cand_row"])
        return cand_float, torch.cat((cand_float, extra), dim=-1)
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
            if grouped_graph:
                from train.history_grouped_graph import replay_grouped
                logits = replay_grouped(heads, layout, group_slots, fields, state, grid_ranks,
                                        grid_kv, pos_seat, grid_review_four_warps, tiled_feedback,
                                        grouped_tiles, grid_review_shared, short_graph, fused_readout,
                                        fused_residual=fused_residual, live_norm=live_norm,
                                        split_report=split_report)
                if logits is not None:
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
        dec_h = torch.baddbmm(tensors["u0_b"], state, u0_w[:, :state_width])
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
