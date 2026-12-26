"""History Transformer player for self-play RL (DESIGN.md v0.6, sections 7.2, 7.3, 8.4).

This module is the contract that the sequence trainer (T2) and the
history-aware evaluators (T3) build on. It exposes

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
critic, architecture and checkpoint helpers are re-exported for compatibility.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn

from train.actor import decisions, scoring
from train.actor.checkpoint import (
    STAGE,
    checkpoint_payload as checkpoint_payload,
    extend_actor as extend_actor,
    history_actor_from_payload as history_actor_from_payload,
    load_history_checkpoint as load_history_checkpoint,
    load_history_checkpoint_payload as load_history_checkpoint_payload,
    save_history_checkpoint as save_history_checkpoint,
    with_negative_slope as with_negative_slope,
)
# Older evaluation kits import low-level checkpoint I/O here.
from train.ckpt import (
    load_checkpoint as load_checkpoint, save_checkpoint as save_checkpoint,
    validate_checkpoint_payload as validate_checkpoint_payload,
)
from train.common.critic import HistoryCritic
from train.common.inputs import (
    DecisionInputs, MatchGroup as MatchGroup, PLAY_PHASE as PLAY_PHASE, StreamBatch,
    length_groups as length_groups, sinusoidal,
)
from train.common.segments import segment_log_softmax
from train.public_history import (
    TOKEN_DIM, TOKEN_SCHEMA_VERSION as TOKEN_SCHEMA_VERSION, PublicStream as PublicStream,
    public_token as public_token,
)
from train.model import mlp, select_actions
from train.history_activation import activation_module
from train.history_candidates import afterstate_features
from train.history_candidate_router import CandidateBoardRouter
from train.history_grid import BeliefGrid, GridContext, TeachingHead
from train.history_response import LEAD_CLASSES, RESPONSE_CLASSES
from train.history_aux import (CAN_BEAT_LOGITS, HIDDEN_SEATS, NEXT_LOGITS, NUM_CARDS,
                               RANK_COUNT_LOGITS)
from train.history_attention import private_sdpa, project_independent
from train.history_decoder import PrivateCrossDecoder, mask_public_obs
from train.history_policy_config import (
    HIDDEN_DIM as HIDDEN_DIM, RETIRED_POLICY_KEYS as RETIRED_POLICY_KEYS, HistoryPolicyConfig,
    config_record as config_record,
)
from train.history_round_summary import RoundSummarizer, decode_round_states
from train.history_rank_encoder import RankFieldPrivateEncoder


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
        if torch.compiler.is_compiling():
            # Avoid the encoder's data-dependent causal mask detection.
            return self.stream_norm(self.stream(stream, mask=causal, src_key_padding_mask=padding,
                                                is_causal=True))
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

    _project_independent = staticmethod(project_independent)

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
                base = decisions.decode_decision_states(self, query, encoded, inputs, collect)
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
            attended = decisions.attend_length_groups(self, query, inputs, collect)
        else:
            if encoded is None:
                encoded = self.encode_batch(inputs.streams)
            if collect is not None:
                collect.append((encoded, None))
            attended = decisions.attend_encoded(
                self, query, encoded, inputs.match_index, inputs.prefix,
                inputs.one_decision_per_stream, inputs.match_rank, inputs.match_slots,
            )
        return self.fuse(query, attended)

    def candidate_features(self, cand: Tensor, rows: Tensor, obs: Tensor | None) -> Tensor:
        """Action-tower input of every candidate: the candidate itself and, with
        ``candidate_afterstate``, the hand it leaves (needs the decisions' ``obs``)."""
        if not self.config.candidate_afterstate:
            return cand.float()
        if obs is None:
            raise ValueError("candidate_afterstate scores a candidate with the hand it leaves: "
                             "pass the decisions' observations (obs=inputs.obs)")
        return afterstate_features(obs, cand, rows, include_action=True)

    router_core = scoring.router_core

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
        heads = None
        need_response = mode != "none" and predict
        if need_response or lead_rows is not None or beat_select is not None or value_rows is not None:
            heads = scoring.Predictions(need_response, response_rows, lead_rows, lead_out,
                                        beat_select, beat_out, value_rows, value_out)
        if self.candidate_router is not None:
            logits, response = scoring.router_outputs(
                self, state, cand, offsets, rows, obs, rank_tokens, teaching_out, heads)
        else:
            logits, response = scoring.fusion_outputs(self, state, cand, rows, obs, heads)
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

    def score_candidates(self, inputs: DecisionInputs, encoded: Tensor | None = None, *,
                         precomputed_rank_features: tuple[Tensor, ...] | None = None
                         ) -> tuple[Tensor, Tensor]:
        """Return every raw logit and its decision index, using rank tokens from the same call."""
        rank_out = self.rank_out()
        state = self.decision_states(encoded, inputs, rank_out=rank_out,
                                     precomputed_rank_features=precomputed_rank_features)
        rows = inputs.rows
        logits = self.candidate_logits(state, inputs.cand, inputs.offsets, rows=rows,
                                       obs=inputs.obs, rank_tokens=self.rank_tokens(rank_out))
        return logits, rows

    def candidate_log_probs(self, inputs: DecisionInputs, encoded: Tensor | None = None, *,
                            precomputed_rank_features: tuple[Tensor, ...] | None = None
                            ) -> Tensor:
        """Log-probability of every candidate, ``[sum_k]``, softmax within each decision."""
        logits, rows = self.score_candidates(
            inputs, encoded, precomputed_rank_features=precomputed_rank_features)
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
        if greedy and self.config.greedy_from_logits and inference_log_probs is None:
            logits, rows = self.score_candidates(inputs, encoded)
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


# ---- construction -------------------------------------------------------------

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
