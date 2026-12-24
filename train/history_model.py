"""History Transformer player for self-play RL (DESIGN.md v0.6, sections 7.2, 7.3, 8.4).

This module is the contract that the sequence trainer (T2) and the
history-aware evaluators (T3) build on. It contains

* ``PublicStream``: the raw public event store of one match. One token per
  play, pass, engine-resolved pass and public exchange, in order, tagged with
  the round index and phase. Nothing private and nothing engine-private
  enters it: no hidden hands, no candidate lists, no tribute flags and no
  ``forced`` bit (that flag says the seat had no legal reply, which an
  opponent cannot know; publicly identical voluntary and forced passes get
  identical tokens).
* ``HistoryActor``: a causal Transformer over the public stream plus a
  private query for the acting seat. ``encode_stream`` takes public tokens
  only, so private information cannot enter a shared encoding by
  construction. The head scores every concrete candidate of the full
  canonical set; there is no top-k, reference policy or pruning anywhere.
* ``HistoryCritic``: a separate, randomly initialised value network over the
  privileged training state (observation plus hidden-hand counts). It shares
  no parameters with the actor.
* Checkpoint helpers that mark the lineage as ``stage = "history_ppo"`` with
  a random start and no teacher, and refuse to load anything else.

Public event storage lives in ``train.public_history``. The shared inputs,
critic, and checkpoint architecture are also re-exported for compatibility.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.ckpt import load_checkpoint, save_checkpoint, validate_checkpoint_payload
from train.common.critic import HistoryCritic
from train.common.inputs import (DecisionInputs, MatchGroup, PLAY_PHASE, StreamBatch,
                                 length_groups, sinusoidal)  # noqa: F401 - compatibility exports
from train.common.segments import segment_log_softmax
from train.public_history import TOKEN_DIM, TOKEN_SCHEMA_VERSION, PublicStream, public_token  # noqa: F401 - compatibility export
from train.model import mlp, select_actions
from train.history_activation import activation_module
from train.history_candidates import afterstate_features, candidate_context
from train.history_candidate_router import CandidateBoardRouter
from train.history_grid import BeliefGrid, GridContext, TeachingHead
from train.history_response import LEAD_CLASSES, RESPONSE_CLASSES
from train.history_aux import (CAN_BEAT_LOGITS, HIDDEN_SEATS, NEXT_LOGITS, NUM_CARDS,
                               RANK_COUNT_LOGITS)
from train.history_attention import private_sdpa
from train.history_decoder import (PrivateCrossDecoder, extract_stream_pos,
                                   infer_decision_rounds, mask_public_obs)
from train.history_policy_config import (HIDDEN_DIM, RETIRED_POLICY_KEYS, HistoryPolicyConfig,
                                         config_record)  # noqa: F401 - compatibility exports
from train.history_round_summary import RoundSummarizer, decode_round_states
from train.history_rank_encoder import RankFieldPrivateEncoder, candidate_rank_addon

STAGE = "history_ppo"


# ---- actor --------------------------------------------------------------------

class HistoryActor(nn.Module):
    """Causal public-stream encoder, private query, full-candidate head.

    Information boundary by construction: ``encode_stream`` has no private
    argument, and ``decision_states`` only reads the encoded stream. The
    actor never sees other seats' hands, legal lists or the forced flag.
    """

    def __init__(self, config: HistoryPolicyConfig = HistoryPolicyConfig()) -> None:
        super().__init__()
        self.config = config
        # Runtime backend only: checkpoint weights/architecture stay identical.
        self.causal_sdpa = False
        # Opt-in until the host-equivalence checks also pass on the target GPU.
        # Keep each projection's original row shape when batching attention.
        self.batched_private_attention = False
        # Opt-in with batched attention: one q/out projection over all rows.
        # Same FP32 math; only the GEMM reduction order may differ (not bitwise).
        self.wide_private_projection = False
        # Opt-in: several decisions per match (the learner's minibatches) in
        # one padded attention call instead of a per-match loop with a device
        # nonzero each. Same FP32 math; reduction order may differ (not bitwise).
        self.batched_match_attention = False
        # Opt-in: split the candidate scorer's first Linear(fused_width, fusion_width)
        # into per-decision (state, optional context) and per-candidate (action)
        # projections; likewise the response head when it reads every candidate.
        # Same weights and FP32 math; summation order may differ.
        self.factor_scorer_input = False
        self._candidate_router_triton = False
        width = config.width
        state_width = config.state_width
        fused_width = config.fused_width
        scorer_width = config.scorer_feature_width
        self.public = nn.Linear(TOKEN_DIM, width)
        self.round_embedding = nn.Embedding(config.max_rounds, width)
        self.phase_embedding = nn.Embedding(4, width)
        self.bos = nn.Parameter(torch.zeros(1, 1, width))
        slope = config.negative_slope
        # A module instance only for slope > 0, so slope 0 keeps PyTorch's default F.relu.
        layer = nn.TransformerEncoderLayer(width, config.heads, width * 4, dropout=0.0,
                                           batch_first=True, norm_first=True,
                                           **({"activation": activation_module(slope)}
                                              if slope else {}))
        self.stream = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.stream_norm = nn.LayerNorm(width)
        # The rank field frontend (built below, from its own seed) replaces this MLP.
        self.private = (mlp(config.obs_dim, state_width,
                            config.private_layers if config.private_hidden else 2, slope)
                        if config.private_rank_layers == 0 else None)
        if config.private_hidden:
            self.query_proj = nn.Linear(state_width, width)
            self.trunk_norm = nn.LayerNorm(state_width + width)
            self.trunk = nn.Sequential(nn.Linear(state_width + width, config.trunk_hidden),
                                       activation_module(slope),
                                       nn.Linear(config.trunk_hidden, state_width))
            self.state_norm = nn.LayerNorm(state_width)
            nn.init.zeros_(self.trunk[-1].weight)
            nn.init.zeros_(self.trunk[-1].bias)
        self.seat = nn.Embedding(4, width)
        if config.private_decoder_layers == 0:
            self.q_proj = nn.Linear(width, width)
            self.kv_proj = nn.Linear(width, 2 * width)
            self.out_proj = nn.Linear(width, width)
        else:
            self.q_proj = self.kv_proj = self.out_proj = None
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, width * 4), activation_module(slope),
                                          nn.Linear(width * 4, width))
        self.output_norm = nn.LayerNorm(width)
        self.action_tower = mlp(config.action_inputs, config.action_width, 2, slope)
        if config.candidate_router_rounds == 0:
            self.fusion = nn.Sequential(mlp(fused_width, config.fusion_width, 2, slope,
                                            norm=config.hidden_norm),
                                        nn.Linear(config.fusion_width, 1))
            if config.private_hidden:
                with torch.no_grad():
                    self.fusion[-1].weight.mul_(0.01)
                    self.fusion[-1].bias.zero_()
            self.candidate_router = None
        else:
            self.fusion = None
            self.candidate_router = CandidateBoardRouter(
                state_width, config.action_width, width=config.candidate_router_width,
                heads=config.candidate_router_heads, slots=config.candidate_router_slots,
                rounds=config.candidate_router_rounds, negative_slope=slope)
        if config.response_mode != "none":
            # Preserve the base actor AND subsequent critic initialization. The
            # zero bridge is no longer read (the explicit response mode that fed
            # it was removed) but stays in every auxiliary state dict.
            with torch.random.fork_rng(devices=[]):
                self.response_head = nn.Sequential(
                    mlp(scorer_width, width, 2, slope),
                    nn.Linear(width, RESPONSE_CLASSES))
                self.response_bridge = nn.Linear(RESPONSE_CLASSES,
                                                 scorer_width, bias=False)
                nn.init.zeros_(self.response_bridge.weight)
        # Preserve the original head order and fork the RNG so the base actor
        # and critic are initialised exactly as without heads.
        heads = config.aux_head_names
        if heads:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x4175)
                if "next" in heads:
                    self.next_head = nn.Sequential(mlp(width, width, 1, slope), nn.Linear(width, NEXT_LOGITS))
                if "belief" in heads:
                    self.belief_head = nn.Sequential(mlp(state_width, width, 1, slope),
                                                     nn.Linear(width, NUM_CARDS * HIDDEN_SEATS))
                if "outcome" in heads:
                    self.outcome_head = nn.Sequential(mlp(state_width, width, 1, slope), nn.Linear(width, 1))
        if config.private_decoder_layers > 0:
            with torch.random.fork_rng(devices=[]):
                self.private_decoder = PrivateCrossDecoder(
                    width,
                    config.heads,
                    config.private_decoder_layers,
                    config.max_rounds,
                    config.private_query_slots,
                    negative_slope=slope,
                    summary_bucket=config.round_summary_tokens > 0,
                )
        else:
            self.private_decoder = None
        # The round summarizer uses its own seed to preserve the other draws.
        if config.round_summary_tokens > 0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x52534D59)
                self.round_summarizer = RoundSummarizer(
                    width, config.heads, config.round_summary_tokens, config.round_summary_layers,
                    config.max_rounds, negative_slope=slope)
        else:
            self.round_summarizer = None
        # The rank field frontend and candidate rank readout also use their own seed.
        self.rank_encoder = None
        self.cand_rank_proj = self.cand_rank_norm = self.cand_rank_gate = None
        if config.private_rank_layers > 0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x52414E4B)
                self.rank_encoder = RankFieldPrivateEncoder(
                    state_width, config.private_rank_width, config.private_rank_layers,
                    config.private_rank_heads, negative_slope=slope)
                if config.candidate_rank_readout:
                    router_width = config.candidate_router_width
                    self.cand_rank_proj = nn.Linear(config.private_rank_width, router_width)
                    self.cand_rank_norm = nn.LayerNorm(router_width)
                    self.cand_rank_gate = nn.Parameter(torch.full((router_width,), 0.1))
        if config.private_obs_mode != "full":
            self.register_buffer("obs_mask_prob", torch.tensor(1.0, dtype=torch.float32))
        else:
            self.obs_mask_prob = None
        # Keep the head order of existing checkpoints. For grid actors,
        # load_extended_optimizers remaps the parameters that follow these heads.
        if "lead" in heads:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x4C454144)
                self.lead_head = nn.Sequential(mlp(scorer_width, width, 2, slope),
                                               nn.Linear(width, LEAD_CLASSES))
        # Borel 2 heads follow the lead head in AUX_HEADS order, each from its own seed.
        if "rank_count" in heads:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x524B4354)
                self.rank_count_head = nn.Sequential(mlp(state_width, width, 1, slope),
                                                     nn.Linear(width, RANK_COUNT_LOGITS))
        if "can_beat" in heads:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x43424541)
                self.can_beat_head = nn.Sequential(mlp(scorer_width, width, 2, slope),
                                                   nn.Linear(width, CAN_BEAT_LOGITS))
        if "branch" in heads:
            # Candidate value for the branch targets (train/history_branch.py).
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x4252414E)
                self.branch_head = nn.Sequential(mlp(scorer_width, width, 2, slope),
                                                 nn.Linear(width, 1))

        self.grid = None
        if config.grid_layers:
            # Keep the same critic initialization for paired grid / no-grid runs.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x47524944)
                self.grid = BeliefGrid(config)
                if config.critic_teaching:
                    self.teaching_head = TeachingHead(config.grid_width, config.critic_rank_width)

    # -- auxiliary heads --------------------------------------------------------

    @property
    def aux_head_names(self) -> tuple[str, ...]:
        return self.config.aux_head_names

    def auxiliary_parameter_names(self) -> set[str]:
        """State-dict keys that belong to the auxiliary heads."""
        prefixes = tuple(f"{name}_head." for name in self.aux_head_names)
        if self.config.critic_teaching:
            prefixes += ("teaching_head.",)
        return {key for key in self.state_dict() if key.startswith(prefixes)} if prefixes else set()

    def next_logits(self, encoded: Tensor) -> Tensor:
        """``[B, S, NEXT_LOGITS]`` next-token logits for encoded positions ``[B, S, width]``."""
        return self.next_head(encoded)

    def belief_logits(self, state: Tensor) -> Tensor:
        """``[n, 54, 3]``: per card, the relative seat (+1, +2, +3) of each unseen copy."""
        return self.belief_head(state).view(len(state), NUM_CARDS, HIDDEN_SEATS)

    def outcome_value(self, state: Tensor) -> Tensor:
        """``[n]`` predicted round return of the acting team."""
        return self.outcome_head(state).squeeze(-1)

    def rank_count_logits(self, state: Tensor) -> Tensor:
        """``[n, RANK_COUNT_LOGITS]``: per hidden seat, the count of each rank
        (``train.history_aux.rank_count_loss`` lays them out)."""
        return self.rank_count_head(state)

    # -- public side ----------------------------------------------------------

    def encode_stream(self, tokens: Tensor, rounds: Tensor, phases: Tensor, lengths: Tensor
                      ) -> Tensor:
        """Causal encoding of padded public streams.

        Returns ``[B, T + 1, width]``: position 0 is BOS (an empty prefix),
        position ``s`` has seen exactly the first ``s`` tokens. Only public
        tokens enter here; there is deliberately no observation argument.
        """
        embedded = (self.public(tokens.float())
                    + self.round_embedding(rounds.clamp(0, self.config.max_rounds - 1))
                    + self.phase_embedding(phases.clamp(0, 3)))
        stream = torch.cat((self.bos.expand(len(tokens), -1, -1), embedded), dim=1)
        length = stream.shape[1]
        stream = stream + sinusoidal(length, self.config.width, stream.device, stream.dtype)
        if self.causal_sdpa:
            from train.history_attention import causal_encode
            return self.stream_norm(causal_encode(self.stream, stream))
        padding = torch.arange(length, device=stream.device)[None] > lengths[:, None]
        causal = torch.ones(length, length, device=stream.device, dtype=torch.bool).triu(1)
        return self.stream_norm(self.stream(stream, mask=causal, src_key_padding_mask=padding))

    def encode_batch(self, batch: StreamBatch) -> Tensor:
        return self.encode_stream(batch.tokens, batch.rounds, batch.phases, batch.lengths)

    # -- private side ---------------------------------------------------------

    def project_query(self, query: Tensor, project=None) -> Tensor:
        """Per-head attention queries ``[n, heads, depth]`` of private queries ``[n, w]``.
        ``project(layer, value)`` replaces the plain ``q_proj`` call."""
        heads = self.config.heads
        q = self.q_proj(query) if project is None else project(self.q_proj, query)
        return q.view(len(query), heads, self.config.width // heads)

    def project_keys_values(self, stream: Tensor) -> tuple[Tensor, Tensor]:
        """Keys and values ``[..., S, w]`` of encoded positions ``[..., S, w]``."""
        keys, values = self.kv_proj(stream).chunk(2, dim=-1)
        return keys, values

    def _attend(self, query: Tensor, keys: Tensor, values: Tensor, allowed: Tensor) -> Tensor:
        """query [n, w]; keys/values [1, S, w] shared or [n, S, w] per row; allowed [n, S]."""
        width, heads = self.config.width, self.config.heads
        depth = width // heads
        q = self.project_query(query)
        k = keys.view(keys.shape[0], keys.shape[1], heads, depth)
        v = values.view(values.shape[0], values.shape[1], heads, depth)
        if keys.shape[0] == 1:
            out = private_sdpa(
                q.transpose(0, 1)[None], k[0].transpose(0, 1)[None], v[0].transpose(0, 1)[None],
                attn_mask=allowed[None, None])[0].transpose(0, 1)
        else:
            out = private_sdpa(
                q[:, :, None], k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=allowed[:, None, None])[:, :, 0]
        return self.out_proj(out.reshape(-1, width))

    @staticmethod
    def _project_independent(layer: nn.Linear, value: Tensor) -> Tensor:
        """Batch independent one-row linear problems without widening GEMM M."""
        if value.device.type == "cuda":
            # CUDA baddbmm uses a different reduction from the original M=1
            # linear call, even with deterministic algorithms and TF32 off.
            # Keep those projections exact while batching the attention below.
            return torch.cat([layer(value[index:index + 1])
                              for index in range(len(value))])
        weights = layer.weight.t()[None].expand(len(value), -1, -1)
        return torch.baddbmm(layer.bias[None, None], value[:, None], weights)[:, 0]

    def _attend_independent(self, query: Tensor, keys: Tensor, values: Tensor,
                            allowed: Tensor) -> Tensor:
        """Batch one query per public stream, retaining per-row projections.

        Widening the linear layers' GEMM rows changes their floating-point
        reductions. CPU uses equivalent one-row batched matrix multiplies;
        CUDA retains the individual linear calls. Both batch the independent
        SDPA problems, with exact checks required on the target backend.
        ``wide_private_projection`` instead runs each projection as one linear
        call over all rows: O(1) launches, FP32 kept, reduction order may differ.
        """
        count = len(query)
        width, heads = self.config.width, self.config.heads
        depth = width // heads
        project = ((lambda layer, value: layer(value)) if self.wide_private_projection
                   else self._project_independent)
        q = self.project_query(query, project)[:, :, None]
        k = keys.view(count, keys.shape[1], heads, depth).transpose(1, 2)
        v = values.view(count, values.shape[1], heads, depth).transpose(1, 2)
        out = private_sdpa(q, k, v, attn_mask=allowed[:, None, None])
        out = out[:, :, 0].reshape(count, width)
        return project(self.out_proj, out)

    def _attend_by_match(self, query: Tensor, keys: Tensor, values: Tensor,
                         match_index: Tensor, prefix: Tensor,
                         rank: Tensor | None = None, slots: int = 0) -> Tensor:
        """All matches' decisions in one padded SDPA call, [n, w].

        Decisions are placed at (match, rank within match); padding slots see
        position 0 only, so no row is fully masked, and are never read back.
        ``rank``/``slots`` may come planned from the host (``training_batch``);
        otherwise they are derived here at the cost of one host synchronization.
        """
        count, matches = len(query), keys.shape[0]
        width, heads = self.config.width, self.config.heads
        depth = width // heads
        if rank is None:
            per_match = torch.bincount(match_index, minlength=matches)
            slots = int(per_match.max())        # the only host synchronization
            order = torch.argsort(match_index, stable=True)
            starts = torch.cumsum(per_match, 0) - per_match
            rank = torch.empty_like(match_index)
            rank[order] = torch.arange(count, device=query.device) - starts[match_index[order]]
        q = self.project_query(query)
        padded = q.new_zeros(matches, slots, heads, depth).index_put((match_index, rank), q)
        visible = prefix.new_zeros(matches, slots).index_put((match_index, rank), prefix)
        allowed = torch.arange(keys.shape[1], device=keys.device)[None, None] <= visible[..., None]
        k = keys.view(matches, keys.shape[1], heads, depth).transpose(1, 2)
        v = values.view(matches, values.shape[1], heads, depth).transpose(1, 2)
        out = private_sdpa(padded.transpose(1, 2), k, v, attn_mask=allowed[:, None])
        out = out.transpose(1, 2)[match_index, rank].reshape(count, width)
        return self.out_proj(out)

    @property
    def candidate_router_triton(self) -> bool:
        return self._candidate_router_triton

    @candidate_router_triton.setter
    def candidate_router_triton(self, enabled: bool) -> None:
        self._candidate_router_triton = enabled
        if self.grid is not None:
            from train.history_grid_kernel import MAX_DEPTH
            self.grid.use_triton = bool(enabled) and self.config.grid_width <= MAX_DEPTH

    def _encode_private(self, inputs: DecisionInputs, rank_out: list | None = None, *,
                        precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        mode = self.config.private_obs_mode
        if mode != "full" or self.rank_encoder is None:
            precomputed_rank_features = None
        obs = mask_public_obs(inputs.obs, mode) if precomputed_rank_features is None else inputs.obs
        if self.rank_encoder is not None:
            if inputs.learner_graphs is not None and precomputed_rank_features is None:
                private, rank_tokens = inputs.learner_graphs.rank(obs)
            else:
                private, rank_tokens = self.rank_encoder(obs, precomputed=precomputed_rank_features)
            if rank_out is not None:
                rank_out.append(rank_tokens)
            return private
        return self.private(obs)

    def rank_out(self) -> list | None:
        """A list for ``decision_states(rank_out=...)`` when the scorer needs the
        rank tokens (``candidate_rank_readout``), else None."""
        return [] if self.config.candidate_rank_readout else None

    @staticmethod
    def rank_tokens(rank_out: list | None) -> Tensor | GridContext | None:
        """The rank tokens a ``decision_states`` call appended, if any."""
        return rank_out[-1] if rank_out else None

    def _private_query(self, inputs: DecisionInputs, private: Tensor) -> Tensor:
        query = (self.query_proj(private) if self.config.private_hidden else private)
        return query + self.seat(inputs.seat)

    def private_query(self, inputs: DecisionInputs) -> Tensor:
        """Project the private observation and add the seat embedding, ``[n, width]``."""
        return self._private_query(inputs, self._encode_private(inputs))

    def fuse(self, query: Tensor, attended: Tensor) -> Tensor:
        """Decision state ``attention_norm(query + attended)`` of the single
        reader, then the shared feed-forward block."""
        state = self.attention_norm(query + attended)
        return self.output_norm(state + self.feed_forward(state))

    def _decode_decision_states(self, query: Tensor, encoded: Tensor | None,
                                inputs: DecisionInputs, collect: list | None = None) -> Tensor:
        """Decode ``[n, width]`` base states through ``self.private_decoder``."""
        if self.round_summarizer is not None:
            return decode_round_states(self, query, encoded, inputs, collect)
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
                    pos_seat=(s.pos_seat[group.matches, :n + 1]
                              if s.pos_seat is not None else None),
                    pos_round=(s.pos_round[group.matches, :n + 1]
                               if s.pos_round is not None else None),
                )
                encoded_g = self.encode_batch(group_streams)
                if collect is not None:
                    collect.append((encoded_g, group))
                pos_seat_g, pos_round_g = extract_stream_pos(
                    group_streams, encoded_g.shape[1], self.config.max_rounds, encoded_g.device
                )
                round_g = infer_decision_rounds(
                    None if inputs.round_index is None else inputs.round_index[group.rows],
                    pos_round_g,
                    group.local_match,
                    inputs.prefix[group.rows],
                )
                parts.append(self.private_decoder(
                    query[group.rows],
                    self.attention_norm,
                    encoded_g,
                    pos_seat_g,
                    pos_round_g,
                    group.local_match,
                    inputs.prefix[group.rows],
                    inputs.seat[group.rows],
                    round_g,
                    batched_match_attention=self.batched_match_attention,
                    rank=group.match_rank,
                    slots=group.match_slots,
                ))
                rows.append(group.rows)
            if not rows:
                return torch.zeros_like(query)
            return torch.zeros_like(query).index_copy(0, torch.cat(rows), torch.cat(parts))
        if encoded is None:
            encoded = self.encode_batch(inputs.streams)
        if collect is not None:
            collect.append((encoded, None))
        pos_seat, pos_round = extract_stream_pos(
            inputs.streams, encoded.shape[1], self.config.max_rounds, encoded.device
        )
        round_idx = infer_decision_rounds(
            inputs.round_index, pos_round, inputs.match_index, inputs.prefix
        )
        return self.private_decoder(
            query,
            self.attention_norm,
            encoded,
            pos_seat,
            pos_round,
            inputs.match_index,
            inputs.prefix,
            inputs.seat,
            round_idx,
            one_decision_per_stream=inputs.one_decision_per_stream,
            batched_private_attention=self.batched_private_attention,
            wide_private_projection=self.wide_private_projection,
            batched_match_attention=self.batched_match_attention,
            rank=inputs.match_rank,
            slots=inputs.match_slots,
            cached_kv=inputs.streams.decoder_kv,
        )

    def decision_states(self, encoded: Tensor | None, inputs: DecisionInputs,
                        collect: list | None = None, *, rank_out: list | None = None,
                        precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """One state per decision from its private query and visible prefix.

        ``encoded`` is ``encode_batch(inputs.streams)`` (or None: encoded
        here). A decision attends to positions ``<= prefix``.
        ``collect``, when a list, receives every encoded stream tensor this
        call produced as ``(encoded, group)`` (``group`` None for the whole
        batch) for the next-token head; the computation itself is unchanged.
        ``rank_out``, when a list, receives the 15 rank tokens or the private
        GridContext for this decision. Pass it through to candidate_logits via
        rank_tokens. It must never enter the shared public cache.
        """
        private = None
        if self.grid is not None and rank_out is None:
            rank_out = []
        if self.config.private_hidden:
            private = self._encode_private(inputs, rank_out,
                                           precomputed_rank_features=precomputed_rank_features)
            query = self._private_query(inputs, private)
        else:
            query = self.private_query(inputs)
        if self.private_decoder is not None:
            if self.grid is not None:
                memory = []
                base = decode_round_states(self, query, encoded, inputs, collect, grid_memory=memory)
            else:
                base = self._decode_decision_states(query, encoded, inputs, collect)
            readout = self.output_norm(base + self.feed_forward(base))
            if private is None:
                return readout
            combined = torch.cat((private, readout), dim=-1)
            state = self.state_norm(private + self.trunk(self.trunk_norm(combined)))
            if self.grid is not None:
                state, rank_out[-1] = self.grid(
                    state, rank_out[-1], *memory, cached_kv=inputs.streams.grid_kv,
                    identity_match=encoded is not None and inputs.one_decision_per_stream)
            return state
        if encoded is None and inputs.match_groups is not None:
            attended = self._attend_length_groups(query, inputs, collect)
        else:
            if encoded is None:
                encoded = self.encode_batch(inputs.streams)
            if collect is not None:
                collect.append((encoded, None))
            attended = self._attend_encoded(query, encoded, inputs.match_index, inputs.prefix,
                                            inputs.one_decision_per_stream,
                                            inputs.match_rank, inputs.match_slots)
        return self.fuse(query, attended)

    def _attend_encoded(self, query: Tensor, encoded: Tensor, match_index: Tensor,
                        prefix: Tensor, one_decision_per_stream: bool,
                        rank: Tensor | None = None, slots: int = 0) -> Tensor:
        """Each decision's attention over its encoded stream, positions ``<= prefix``."""
        keys, values = self.project_keys_values(encoded)
        positions = torch.arange(encoded.shape[1], device=encoded.device)
        if self.batched_private_attention and one_decision_per_stream and len(query) > 1:
            allowed = positions[None] <= prefix[:, None]
            return self._attend_independent(query, keys, values, allowed)
        if self.batched_match_attention and not one_decision_per_stream and len(query) > 1:
            return self._attend_by_match(query, keys, values, match_index, prefix, rank, slots)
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
            attended[rows] = self._attend(query[rows], keys[b:b + 1], values[b:b + 1], allowed)
        return attended

    def _attend_length_groups(self, query: Tensor, inputs: DecisionInputs,
                              collect: list | None = None) -> Tensor:
        """``_attend_encoded`` per length group: each group's streams are encoded
        only as far as its decisions read (causal, so every visible position is
        exactly what the full-length encode gives) and padded only to the
        group's own longest. Same function; FP32 reduction order may differ."""
        s = inputs.streams
        parts, rows = [], []
        for group in inputs.match_groups:
            n = group.tokens
            encoded = self.encode_stream(s.tokens[group.matches, :n], s.rounds[group.matches, :n],
                                         s.phases[group.matches, :n],
                                         s.lengths[group.matches].clamp(max=n))
            if collect is not None:
                collect.append((encoded, group))
            parts.append(self._attend_encoded(query[group.rows], encoded, group.local_match,
                                              inputs.prefix[group.rows], False,
                                              group.match_rank, group.match_slots))
            rows.append(group.rows)
        return torch.zeros_like(query).index_copy(0, torch.cat(rows), torch.cat(parts))

    def candidate_features(self, cand: Tensor, rows: Tensor, obs: Tensor | None) -> Tensor:
        """Action-tower input of every candidate: the candidate itself and, with
        ``candidate_afterstate``, the hand it leaves (needs the decisions' ``obs``)."""
        features = cand.float()
        if not self.config.candidate_afterstate:
            return features
        if obs is None:
            raise ValueError("candidate_afterstate scores a candidate with the hand it leaves: "
                             "pass the decisions' observations (obs=inputs.obs)")
        return torch.cat((features, afterstate_features(obs, features, rows)), dim=-1)

    def candidate_outputs(self, state: Tensor, cand: Tensor, offsets: Tensor,
                          *, predict: bool = False, rows: Tensor | None = None,
                          response_rows: Tensor | None = None, obs: Tensor | None = None,
                          lead_rows: Tensor | None = None, lead_out: list | None = None,
                          rank_tokens: Tensor | GridContext | None = None,
                          teaching_out: list | None = None,
                          beat_select: Callable[[Tensor], Tensor] | None = None,
                          beat_out: list | None = None,
                          value_rows: Tensor | None = None, value_out: list | None = None
                          ) -> tuple[Tensor, Tensor | None]:
        """Policy logits and optional response logits for every legal candidate.

        ``obs`` (one row per decision, aligned with ``state``) is required by an
        actor with ``candidate_afterstate`` and ignored otherwise.

        Prediction uses the observer state plus that candidate, without a
        future event or a target-seat label; the response head is supervised by
        actual public outcomes and never enters the policy logits.
        ``response_rows`` (auxiliary only) predicts just those candidates: the
        head is row-wise, so this is the same values as indexing afterwards.
        ``lead_rows`` with ``lead_out`` (an actor with the ``lead`` head) appends
        that head's logits for those candidates to ``lead_out``; the logits and
        the response output are the same with or without it.
        ``rank_tokens`` (``decision_states(rank_out=...)``, one row per decision) is
        required by an actor with ``candidate_rank_readout`` (fail closed) and
        ignored otherwise.
        ``beat_select`` with ``beat_out`` (an actor with the ``can_beat`` head):
        ``beat_select(logits)`` names candidates from the policy logits (detached
        by the caller's selection), and ``(indices, can_beat logits)`` is appended
        to ``beat_out``; the policy logits are the same with or without it.
        ``value_rows`` with ``value_out`` (an actor with the ``branch`` head)
        appends that head's value ``[len(value_rows)]`` of those candidates to
        ``value_out``; the policy logits are the same with or without it.
        """
        if teaching_out is not None and not self.config.critic_teaching:
            raise ValueError("teaching_out requires critic_teaching")
        if self.config.candidate_rank_readout and rank_tokens is None:
            raise ValueError("candidate_rank_readout requires rank_tokens")
        if rows is None:
            counts = offsets[1:] - offsets[:-1]
            rows = torch.repeat_interleave(torch.arange(len(state), device=state.device), counts,
                                           output_size=len(cand))
        mode = self.config.response_mode
        if response_rows is not None and mode != "auxiliary":
            raise ValueError("response_rows needs the auxiliary response mode")
        if lead_rows is not None and (lead_out is None or "lead" not in self.aux_head_names):
            raise ValueError("lead_rows needs the lead head and a lead_out list")
        if beat_select is not None and (beat_out is None or "can_beat" not in self.aux_head_names):
            raise ValueError("beat_select needs the can_beat head and a beat_out list")
        if value_rows is not None and (value_out is None or "branch" not in self.aux_head_names):
            raise ValueError("value_rows needs the branch head and a value_out list")
        if self.candidate_router is not None:
            if self.factor_scorer_input:
                raise ValueError("factor_scorer_input applies only to the legacy fusion scorer")
            cand = cand.float()
            actions = self.action_tower(self.candidate_features(cand, rows, obs))
            exchange = None
            if self.grid is not None:
                if not isinstance(rank_tokens, GridContext):
                    raise ValueError("belief grid requires the matching GridContext")
                context = rank_tokens
                slots = context.slots
                rank_tokens = self.grid.rank_tokens(slots)

                def exchange(index: int, board: Tensor) -> Tensor:
                    nonlocal slots
                    board, slots = self.grid.exchange(index, board, slots, context)
                    return board

            addon = (candidate_rank_addon(self.cand_rank_proj(rank_tokens), rows, cand,
                                          self.cand_rank_norm, self.cand_rank_gate)
                     if self.config.candidate_rank_readout else None)
            need_response = mode != "none" and predict
            need_features = (lead_rows is not None or need_response or beat_select is not None
                             or value_rows is not None)
            result = self.candidate_router(
                state, actions, rows, return_features=need_features,
                offsets=offsets, use_triton=self.candidate_router_triton,
                cand_addon=addon, exchange=exchange)
            logits, x_out = result if need_features else (result, None)
            if teaching_out is not None:
                teaching_out.append(self.teaching_head(slots))
            if lead_rows is not None:
                lead_out.append(self.lead_head(x_out[lead_rows]))
            if beat_select is not None:
                picked = beat_select(logits)
                beat_out.append((picked, self.can_beat_head(x_out[picked])))
            if value_rows is not None:
                value_out.append(self.branch_head(x_out[value_rows]).squeeze(-1))
            response = None
            if need_response:
                response = self.response_head(x_out if response_rows is None else x_out[response_rows])
            if mode == "auxiliary" and torch.is_grad_enabled():
                logits = logits + self.response_bridge(state.new_zeros(1, RESPONSE_CLASSES)).sum() * 0.0
            return logits, response
        actions = self.action_tower(self.candidate_features(cand, rows, obs))
        context = (candidate_context(actions, rows, len(state))
                   if self.config.candidate_context else None)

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
        need_response = mode != "none" and predict
        if self.factor_scorer_input:
            # Project the shared per-decision columns once; [candidates,
            # fused_width] is never built. Heads that read a few candidates
            # (lead, chosen-only response) get just those rows.
            state_width = self.config.state_width
            action_width = self.config.action_width

            def factored_stack(stack: nn.Sequential) -> Tensor:
                """``stack(fused)`` over every candidate, its first Linear split
                into the per-decision and per-candidate columns of ``fused``."""
                first = stack[0]
                per_decision = F.linear(state, first.weight[:, :state_width], first.bias)
                if context is not None:
                    per_decision = per_decision + F.linear(
                        context, first.weight[:, state_width + action_width:])
                hidden = per_decision[rows] + F.linear(
                    actions, first.weight[:, state_width:state_width + action_width])
                for layer in stack[1:]:
                    hidden = layer(hidden)
                return hidden

            chosen_fused = None
            if lead_rows is not None:
                chosen_fused = assemble_fused(lead_rows)
                lead_out.append(self.lead_head(chosen_fused))
            if need_response:
                if response_rows is None:
                    response = self.response_head[1](factored_stack(self.response_head[0]))
                elif response_rows is lead_rows and chosen_fused is not None:
                    response = self.response_head(chosen_fused)
                else:
                    response = self.response_head(assemble_fused(response_rows))
            logits = self.fusion[1](factored_stack(self.fusion[0])).squeeze(-1)
            if beat_select is not None:
                picked = beat_select(logits)
                beat_out.append((picked, self.can_beat_head(assemble_fused(picked))))
            if value_rows is not None:
                value_out.append(self.branch_head(assemble_fused(value_rows)).squeeze(-1))
        else:
            fused = assemble_fused()
            if lead_rows is not None:
                lead_out.append(self.lead_head(fused[lead_rows]))
            if need_response:
                response = self.response_head(
                    fused if response_rows is None else fused[response_rows]
                )
            logits = self.fusion(fused).squeeze(-1)
            if beat_select is not None:
                picked = beat_select(logits)
                beat_out.append((picked, self.can_beat_head(fused[picked])))
            if value_rows is not None:
                value_out.append(self.branch_head(fused[value_rows]).squeeze(-1))
        if mode == "auxiliary" and torch.is_grad_enabled():
            # Matched bridge shape/parameter count without response information:
            # keep response_bridge.weight's (zero) gradient without running a
            # full-candidate all-zero matmul.
            logits = logits + self.response_bridge(state.new_zeros(1, RESPONSE_CLASSES)).sum() * 0.0
        return logits, response

    def candidate_logits(self, state: Tensor, cand: Tensor, offsets: Tensor,
                         *, rows: Tensor | None = None, obs: Tensor | None = None,
                         rank_tokens: Tensor | GridContext | None = None) -> Tensor:
        """One logit per concrete candidate of the full canonical set, [sum_k]."""
        return self.candidate_outputs(state, cand, offsets, rows=rows, obs=obs,
                                      rank_tokens=rank_tokens)[0]

    def candidate_log_probs(self, inputs: DecisionInputs, encoded: Tensor | None = None, *,
                            precomputed_rank_features: tuple[Tensor, ...] | None = None
                            ) -> Tensor:
        """Log-probability of every candidate, ``[sum_k]``, softmax within each decision."""
        rank_out = self.rank_out()
        state = self.decision_states(encoded, inputs, rank_out=rank_out,
                                     precomputed_rank_features=precomputed_rank_features)
        rows = inputs.rows
        logits = self.candidate_logits(state, inputs.cand, inputs.offsets, rows=rows,
                                       obs=inputs.obs, rank_tokens=self.rank_tokens(rank_out))
        return segment_log_softmax(logits, rows, inputs.decisions)

    def forward(self, inputs: DecisionInputs) -> Tensor:
        return self.candidate_log_probs(inputs)

    @torch.no_grad()
    def act(self, inputs: DecisionInputs, generator: torch.Generator | None = None,
            greedy: bool = False, *, encoded: Tensor | None = None,
            max_candidates: int | None = None,
            inference_log_probs: Tensor | None = None,
            table_out: list | None = None) -> tuple[Tensor, Tensor]:
        """Sample (or take the argmax of) one candidate per decision.

        Returns ``(choice, log_prob)``: ``choice[i]`` is relative to the
        decision's own candidate range, so the engine choice index is exactly
        ``choice[i]``; ``log_prob[i]`` is the behaviour log-probability under
        this actor, which PPO stores. ``table_out`` (sampling only) receives the
        ``[n, width]`` log-probability table the draw used; nothing else changes.
        """
        if ((self.config.private_hidden or self.config.candidate_router_rounds > 0)
                and greedy and inference_log_probs is None):
            # The small initial scorer scale leaves distinct logits much closer
            # than one ULP of the normalized log probabilities. Preserve their
            # order for greedy evaluation and still return the selected logp.
            rows = inputs.rows
            rank_out = self.rank_out()
            state = self.decision_states(encoded, inputs, rank_out=rank_out)
            logits = self.candidate_logits(state, inputs.cand, inputs.offsets, rows=rows,
                                           obs=inputs.obs, rank_tokens=self.rank_tokens(rank_out))
            choice = select_actions(logits, inputs.offsets)
            log_probs = segment_log_softmax(logits, rows, inputs.decisions)
            return choice, log_probs[inputs.offsets[:-1] + choice]
        table = self._log_prob_table(inputs, encoded, max_candidates, inference_log_probs)
        if table_out is not None:
            table_out.append(table)
        choice = table.argmax(1) if greedy else _gumbel_argmax(table, generator)
        chosen = table.gather(1, choice[:, None])[:, 0]
        return choice, chosen

    def _log_prob_table(self, inputs: DecisionInputs, encoded: Tensor | None,
                        max_candidates: int | None,
                        inference_log_probs: Tensor | None = None) -> Tensor:
        """``[n, width]`` candidate log-probabilities, ``-inf`` past each count."""
        # A collector-owned inference cache may supply the same complete
        # candidate vector. Sampling and its generator order remain here.
        log_probs = (self.candidate_log_probs(inputs, encoded=encoded)
                     if inference_log_probs is None else inference_log_probs)
        if inference_log_probs is not None and (
                log_probs.shape != (len(inputs.cand),) or log_probs.device != inputs.obs.device
                or log_probs.dtype != torch.float32):
            raise ValueError("cached inference must supply FP32 log probabilities for every candidate")
        counts = inputs.counts
        offsets = inputs.offsets
        longest = max_candidates if max_candidates is not None else (int(counts.max()) if len(counts) else 0)
        table = torch.full((inputs.decisions, max(longest, 1)), float("-inf"),
                           device=log_probs.device, dtype=log_probs.dtype)
        rows = inputs.rows
        local = torch.arange(len(log_probs), device=log_probs.device) - offsets[:-1][rows]
        table[rows, local] = log_probs
        return table


def _gumbel_argmax(table: Tensor, generator: torch.Generator | None) -> Tensor:
    """One categorical draw per row of a log-probability table (one uniform per cell)."""
    uniform = torch.rand(table.shape, generator=generator, device=table.device,
                         dtype=table.dtype).clamp_min(1e-12)
    gumbel = -(-uniform.log()).log()
    return (table + gumbel).argmax(1)


# ---- checkpoints -------------------------------------------------------------

def require_history_actor(actor: HistoryActor) -> None:
    """Fail early when a different actor is passed directly, bypassing the stage loader."""
    if getattr(actor.config, "architecture", STAGE) != STAGE:
        raise ValueError("this path requires history_ppo; use the Borel 3 reference forward")


def fresh_player(config: HistoryPolicyConfig, seed: int) -> tuple[HistoryActor, HistoryCritic]:
    """Randomly initialised actor and critic; nothing is loaded from disk."""
    torch.manual_seed(seed)
    return HistoryActor(config), HistoryCritic(config)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def checkpoint_payload(actor: HistoryActor, critic: HistoryCritic, *, lineage: str, seed: int,
                       optimizer: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
                       progress: dict[str, Any] | None = None, rng: dict[str, Any] | None = None,
                       ) -> dict[str, Any]:
    """The on-disk record of a history player.

    ``stage`` marks the lineage, ``init``/``teacher`` record the training
    boundary of DESIGN 1.1, and ``token_schema`` pins what the actor reads.
    The remaining keys follow ``train.ckpt`` so one atomic writer serves both
    the old and the new players; old evaluators reject this stage explicitly.
    """
    if actor.config != critic.config:
        raise ValueError("actor and critic must share one architecture config")
    return {
        "stage": STAGE, "lineage": str(lineage), "init": "random", "teacher": None,
        "token_schema": TOKEN_SCHEMA_VERSION, "seed": int(seed),
        "model_config": config_record(actor.config), "model": actor.state_dict(),
        "critic": critic.state_dict(), "optimizer": optimizer or {},
        "config": dict(config or {}, stage=STAGE, init="random", teacher=None),
        "progress": dict(progress or {}), "rng": dict(rng or {}),
    }


def save_history_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    if payload.get("stage") != STAGE:
        raise ValueError("only history_ppo payloads are written by this helper")
    save_checkpoint(path, payload)


def load_history_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                            ) -> tuple[HistoryActor, HistoryCritic, dict[str, Any]]:
    """Load a history player. Anything else (old MLP stages, teachers) is refused.

    CPU first: the payload is read onto the CPU (memory-mapped when possible,
    ``train.ckpt.load_cpu``) and only the rebuilt actor and critic move to
    ``device``. The returned payload stays on the CPU, so a checkpoint's
    population snapshots and optimizer state never pass through the GPU here;
    callers move what they need (``optimizer.load_state_dict`` places moments on
    each parameter's device)."""
    return load_history_checkpoint_payload(load_checkpoint(path, "cpu"), device)


def load_history_checkpoint_payload(payload: dict[str, Any], device: str | torch.device = "cpu"
                                    ) -> tuple[HistoryActor, HistoryCritic, dict[str, Any]]:
    """Reconstruct the same actor and critic from a loaded checkpoint."""
    validate_checkpoint_payload(payload)
    actor = history_actor_from_payload(payload)
    critic = HistoryCritic(actor.config)
    critic.load_state_dict(payload["critic"])
    return actor.to(device), critic.to(device), payload


def history_actor_from_payload(payload: dict[str, Any]) -> HistoryActor:
    """Build the CPU actor shared by the training and inference file formats."""
    if payload.get("stage") != STAGE:
        raise ValueError(f"not a history_ppo checkpoint: stage={payload.get('stage')!r}")
    if payload.get("init") != "random" or payload.get("teacher") is not None:
        raise ValueError("history players must start randomly and have no teacher")
    if payload.get("token_schema") != TOKEN_SCHEMA_VERSION:
        raise ValueError("token schema mismatch")
    config = HistoryPolicyConfig.from_record(payload["model_config"])
    actor = HistoryActor(config)
    actor.load_state_dict(payload["model"])
    if actor.obs_mask_prob is not None and float(actor.obs_mask_prob) != 1.0:
        raise ValueError("checkpoint saved during the removed observation-mask warmup "
                         "(obs_mask_prob < 1); load it with an older source tree")
    return actor


def with_negative_slope(actor: HistoryActor, critic: HistoryCritic, negative_slope: float
                        ) -> tuple[HistoryActor, HistoryCritic]:
    """The same weights with every hidden unit at ``negative_slope``.

    The slope adds no parameter, so both state dicts load unchanged; only the
    function differs (``train.history_activation``). Used when a run resumes
    with a different slope than it was saved with."""
    config = replace(actor.config, negative_slope=negative_slope)
    new_actor, new_critic = HistoryActor(config), HistoryCritic(config)
    new_actor.load_state_dict(actor.state_dict())
    new_critic.load_state_dict(critic.state_dict())
    device = next(actor.parameters()).device
    return new_actor.to(device), new_critic.to(device)


def extend_actor(base: HistoryActor, config: HistoryPolicyConfig) -> HistoryActor:
    """The same actor with ``config``'s auxiliary heads added (freshly
    initialised); every other parameter is copied, so the policy is unchanged.
    Only ``aux_heads`` may differ between the two configurations, and heads
    are never removed."""
    if config_record(replace(base.config, aux_heads=config.aux_heads)) != config_record(config):
        raise ValueError("extend_actor changes only the auxiliary heads")
    if not set(base.aux_head_names) <= set(config.aux_head_names):
        raise ValueError("auxiliary heads cannot be removed from a trained actor")
    actor = HistoryActor(config)
    missing, unexpected = actor.load_state_dict(base.state_dict(), strict=False)
    added = actor.auxiliary_parameter_names() - base.auxiliary_parameter_names()
    if unexpected or set(missing) != added:
        raise ValueError(f"extended actor weights do not fit: missing {missing}, extra {unexpected}")
    return actor.to(next(base.parameters()).device)
