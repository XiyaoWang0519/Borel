"""Validate actor modules and maintain their stacked snapshot weight slots."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import weakref

import torch
from torch import Tensor, nn

from train.history_activation import module_slope
from train.history_candidate_router import router_parameter_dict, router_parameters, validate_router
from train.history_decoder import PrivateCrossDecoder, PrivateDecoderLayer, REL_STEP_BUCKETS
from train.history_graph_pool import GraphPool
from train.history_grid import AxisMix, BeliefGrid, GridLayer
from train.history_model import HistoryActor, require_history_actor
from train.history_rank_encoder import rank_encoder_values, validate_rank_encoder

# Stacked round-summarizer weights are stored under this prefix (``encoder=True``).
SUMMARIZER_PREFIX = "rs_"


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
    require_history_actor(actor)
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


def _linear_values(layer: nn.Linear, name: str) -> dict[str, Tensor]:
    return {f"{name}_w": layer.weight.t(), f"{name}_b": layer.bias[None]}


def _norm_values(layer: nn.LayerNorm, name: str) -> dict[str, Tensor]:
    return {f"{name}_w": layer.weight[None], f"{name}_b": layer.bias[None]}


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
    values: dict[str, Tensor] = {
        "seat": actor.seat.weight,
        **_norm_values(actor.attention_norm, "n1"),
        **_linear_values(f0, "f0"), **_linear_values(f1, "f1"),
        **_norm_values(actor.output_norm, "n2"),
        **_linear_values(a0, "a0"), **_linear_values(a1, "a1"),
    }
    if cfg.candidate_router_rounds > 0:
        # Stack once per snapshot in the same fused projection layout as the
        # live router. Only the transient cache changes, never the state dict.
        values.update(_router_values(actor))
    else:
        u0, u1 = _mlp_linears(actor.fusion[0], 2, slope, cfg.hidden_norm)
        u2 = actor.fusion[1]
        values.update({**_linear_values(u0, "u0"), **_linear_values(u1, "u1"),
                       **_linear_values(u2, "u2")})
        for index, layer in enumerate(_scorer_norms(actor)):
            values.update(_norm_values(layer, f"un{index}"))
    for index, layer in enumerate(private):
        values.update(_linear_values(layer, f"p{index}"))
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
            values.update((_norm_values if len(dims) == 1 else _linear_values)(module, "bg." + name))
        values["bg.write_gate"] = actor.grid.write_gate
    if cfg.private_hidden:
        values.update({
            **_linear_values(actor.query_proj, "pq"),
            **_norm_values(actor.trunk_norm, "tn"),
            **_linear_values(actor.trunk[0], "t0"), **_linear_values(actor.trunk[2], "t1"),
            **_norm_values(actor.state_norm, "sn"),
        })
    if cfg.private_decoder_layers > 0:
        dec = actor.private_decoder
        values["d_rb"] = dec.reader_bias[None]
        values["d_qround"] = dec.query_round.weight
        if dec.query_slots > 1:
            values["d_slots"] = dec.slot_embeddings
            values.update(_linear_values(dec.slot_proj, "d_sproj"))
        for idx, layer in enumerate(dec.layers):
            values.update({
                **_norm_values(layer.q_ln, f"d{idx}_qln"),
                **_linear_values(layer.q_proj, f"d{idx}_q"),
                **_linear_values(layer.kv_proj, f"d{idx}_kv"),
                **_norm_values(layer.q_norm, f"d{idx}_qn"),
                **_norm_values(layer.k_norm, f"d{idx}_kn"),
                **_linear_values(layer.rel_seat_proj, f"d{idx}_rs"),
                **_linear_values(layer.rel_round_proj, f"d{idx}_rr"),
                **_linear_values(layer.rel_step_proj, f"d{idx}_rt"),
                **_linear_values(layer.out_proj, f"d{idx}_o"),
                **_norm_values(layer.ffn_ln, f"d{idx}_fln"),
                **_linear_values(layer.ffn[0], f"d{idx}_f0"),
                **_linear_values(layer.ffn[2], f"d{idx}_f1"),
            })
    else:
        kv_w, kv_b = actor.kv_proj.weight, actor.kv_proj.bias
        values.update({
            **_linear_values(actor.q_proj, "q"),
            # query-side key weights: (W_k^T q) per head, [heads, depth, width]
            "k_w": kv_w[:width].reshape(heads, depth, width),
            # value weights applied after attention, [heads, width, depth]
            "v_w": kv_w[width:].reshape(heads, depth, width).transpose(1, 2),
            "v_b": kv_b[width:][None],
            **_linear_values(actor.out_proj, "o"),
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
    require_history_actor(actor)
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
    values = {**_linear_values(actor.public, "e_pub"), "e_round": actor.round_embedding.weight,
              "e_phase": actor.phase_embedding.weight, "e_bos": actor.bos.reshape(-1),
              **_norm_values(actor.stream_norm, "e_out")}
    for index, layer in enumerate(actor.stream.layers):
        attention = layer.self_attn
        values.update({**_norm_values(layer.norm1, f"e{index}_n1"),
                       f"e{index}_in_w": attention.in_proj_weight.t(),
                       f"e{index}_in_b": attention.in_proj_bias[None],
                       **_linear_values(attention.out_proj, f"e{index}_o"),
                       **_norm_values(layer.norm2, f"e{index}_n2"),
                       **_linear_values(layer.linear1, f"e{index}_l1"),
                       **_linear_values(layer.linear2, f"e{index}_l2")})
    if actor.round_summarizer is not None:
        values.update({f"{SUMMARIZER_PREFIX}{name}": value
                       for name, value in actor.round_summarizer.values().items()})
    return values


def _stack_values(actor: HistoryActor, *, encoder: bool, decoder_graph: bool) -> dict[str, Tensor]:
    values = _head_values(actor)
    if encoder:
        values.update(_encoder_values(actor))
    if decoder_graph:
        from train.history_decoder_graph import pack_queries
        pack_queries(values, actor.config.private_decoder_layers)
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
                 reserve_slots: bool = False, graph_pool: GraphPool | None = None,
                 device: str | torch.device | None = None) -> None:
        if capacity < 1:
            raise ValueError("slot capacity must be positive")
        self.reserved = RESERVED_SLOTS if reserve_slots else 0
        self.capacity = max(capacity, self.reserved)
        self.encoder = encoder
        self.router_columns = router_columns
        self.shared_router = shared_router
        self.shared_stack = shared_router if shared_router is not None and shared_router.full else None
        if self.shared_stack and (not encoder or decoder_graph != shared_router.decoder_graph):
            raise ValueError("incompatible shared snapshot layout")
        # Where the stacked copy lives. ``None``: the first written actor's device.
        # An explicit device lets the source actors stay elsewhere (CPU-resident
        # population snapshots): a slot write copies their values over.
        self.device = torch.device(device) if device is not None else None
        self.tensors: dict[str, Tensor] | None = None
        self.by_span: dict[int, dict[str, Tensor]] = {}
        # Bound to the backing weight storage. In-place writes are visible on replay.
        self.graph_pool = graph_pool or GraphPool()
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
        if self.shared_stack:
            return 0  # reported once under shared_matrix_bytes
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
        require_history_actor(actor)
        if self.shared_stack:
            from train.history_shared_router import _signature
            return _signature(actor, True)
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
        return _stack_values(actor, encoder=self.encoder, decoder_graph=self.decoder_graph_enabled)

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
        if self.shared_stack:
            shared = self.shared_stack
            index = shared._slot(identity, actor)
            if self.tensors is None:
                self.tensors = shared.table
                self.capacity = shared.capacity
                self.device = shared.flat.device
                self._index_spans(self.capacity)
            self.config, self.eps = actor.config, eps
            self.slots[int(identity)] = _Slot(index, weakref.ref(actor), signature)
            if self._interval is not None:
                self._interval[int(identity)] = weakref.ref(actor)
            return index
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
            if self.shared_router is not None and not self.shared_stack and name in self.shared_router.table:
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
        if self.tensors is None or self.shared_stack:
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
            for phase, seconds in shared.prepare_seconds.items():
                values[f"shared_{phase}_seconds"] = seconds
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
