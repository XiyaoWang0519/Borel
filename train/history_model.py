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

Public event storage lives in ``train.public_history`` and is re-exported
here for compatibility. Only ``train.model.mlp`` (a layer helper) is reused
from the old player; no old weights, references or datasets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import math
from pathlib import Path
from typing import Any, Callable

import gd
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from train.ckpt import load_checkpoint, save_checkpoint, validate_checkpoint_payload
from train.public_history import TOKEN_DIM, TOKEN_SCHEMA_VERSION, PublicStream, public_token  # noqa: F401 - compatibility export
from train.model import mlp, select_actions
from train.history_activation import activation_module, check_slope
from train.history_learner_graphs import LearnerGraphs
from train.history_candidates import (AFTERSTATE_DIM, SEAT_FEATURES, afterstate_features,
                                      candidate_context)
from train.history_candidate_router import CandidateBoardRouter
from train.history_grid import BeliefGrid, GridContext, TeachingHead
from train.history_response import LEAD_CLASSES, RESPONSE_CLASSES
from train.history_config import check_architecture
from train.history_aux import (CAN_BEAT_LOGITS, HIDDEN_SEATS, NEXT_LOGITS, NUM_CARDS,
                               RANK_COUNT_LOGITS, canonical_aux_heads, parse_aux_heads)
from train.history_attention import private_sdpa
from train.history_decoder import (PrivateCrossDecoder, extract_stream_pos,
                                   infer_decision_rounds, mask_public_obs)
from train.history_round_summary import RoundPlan, RoundSummarizer, decode_round_states
from train.history_rank_encoder import RankFieldPrivateEncoder, candidate_rank_addon

STAGE = "history_ppo"
PLAY_PHASE = int(gd.Phase.Play)
HIDDEN_DIM = 3 * 54
# Architecture keys of options removed on December 9, 2026 (planted-habit style
# input, private Q/K norms, split private fusion, shared router rounds) and the
# only value a stored ``model_config`` may carry for each (``from_record``).
RETIRED_POLICY_KEYS = {"style_input": False, "private_qk_norm": "none",
                       "private_fusion": "sum", "candidate_share_rounds": False}


_PRIVATE_MLP = ("private_hidden", "private_layers", "trunk_hidden")


def _arch(default: Any, *omit_with: str) -> Any:
    """A ``HistoryPolicyConfig`` field that ``config_record`` leaves out while every
    field in ``omit_with`` (default: the field itself) is at its default, so a
    checkpoint saved before the option existed keeps its exact record."""
    return field(default=default, metadata={"omit_with": omit_with})


@dataclass(frozen=True)
class HistoryPolicyConfig:
    """Architecture of the history player. Frozen into every checkpoint.

    Fields made with ``_arch`` are recorded only when on (``config_record``).
    The meaning of each option is the help text of its ``HistoryPPOConfig``
    field (``train/history_config.py``); the rules shared with it are
    ``check_architecture``."""
    width: int = 128
    layers: int = 4
    heads: int = 4
    max_rounds: int = 16
    # Every stored model_config carries ``window: 0``; the reduced-history
    # control (k > 0, DESIGN 7.3) was removed on December 9, 2026.
    window: int = 0
    action_width: int = 128
    fusion_width: int = 128
    critic_width: int = 256
    critic_layers: int = 3
    obs_dim: int = int(gd.OBS_DIM)
    act_dim: int = int(gd.ACT_DIM)
    # "auxiliary" trains a response head (its zero ``response_bridge`` stays in
    # the state dict of every auxiliary checkpoint); "none" has neither.
    response_mode: str = "none"
    # Canonical order "next", "belief", "outcome", "lead". The heads read the
    # encoder/decision state ("lead": the scorer's input of the executed
    # candidate) and never enter the scoring path.
    aux_heads: str = _arch("")
    private_decoder_layers: int = _arch(0)
    private_query_slots: int = _arch(1)
    private_obs_mode: str = _arch("full")
    private_hidden: int = _arch(0, *_PRIVATE_MLP)
    private_layers: int = _arch(2, *_PRIVATE_MLP)
    trunk_hidden: int = _arch(0, *_PRIVATE_MLP)
    negative_slope: float = _arch(0.0)
    # LayerNorm in the action scorer (``fusion``) and the critic tower, the two
    # plain stacks whose inputs grew without bound (plateau-diagnostics-2026-11-27).
    hidden_norm: bool = _arch(False)
    # ``train.history_candidates``; critic_seat_identity is never an actor input.
    candidate_afterstate: bool = _arch(False)
    candidate_context: bool = _arch(False)
    critic_seat_identity: bool = _arch(False)
    candidate_router_rounds: int = _arch(0)
    candidate_router_width: int = _arch(256, "candidate_router_rounds")
    candidate_router_heads: int = _arch(8, "candidate_router_rounds")
    candidate_router_slots: int = _arch(8, "candidate_router_rounds")
    # Route A (train/history_round_summary.py): the private decoder reads the
    # current round as raw events and every finished round as K seat summaries.
    round_summary_tokens: int = _arch(0)
    round_summary_layers: int = _arch(2, "round_summary_tokens")
    # 15-rank frontend (train/history_rank_encoder.py) replaces the private MLP.
    private_rank_layers: int = _arch(0)
    private_rank_width: int = _arch(192, "private_rank_layers")
    private_rank_heads: int = _arch(8, "private_rank_layers")
    candidate_rank_readout: bool = _arch(False)
    # Private belief grid and optional training-only representation prediction.
    grid_layers: int = _arch(0)
    grid_width: int = _arch(128, "grid_layers")
    grid_reviews: str = _arch("1,3", "grid_layers")
    critic_teaching: bool = _arch(False)
    # Structured four-hand critic and VRPO Q-head (training only).
    critic_rank_layers: int = _arch(0)
    critic_rank_width: int = _arch(256, "critic_rank_layers")
    critic_rank_heads: int = _arch(8, "critic_rank_layers")
    vrpo: bool = _arch(False)
    vrpo_q_width: int = _arch(256, "vrpo")

    def __post_init__(self) -> None:
        check_slope(self.negative_slope)
        object.__setattr__(self, "aux_heads", canonical_aux_heads(self.aux_heads))
        if self.window:
            raise ValueError("window must be 0: the reduced-history control was removed")
        if min(self.width, self.layers, self.heads, self.max_rounds, self.action_width,
               self.fusion_width, self.critic_width, self.critic_layers) <= 0:
            raise ValueError("every size must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.obs_dim != int(gd.OBS_DIM) or self.act_dim != int(gd.ACT_DIM):
            raise ValueError("observation and action widths must match the engine")
        if self.private_hidden < 0 or self.trunk_hidden < 0 or self.private_layers < 1:
            raise ValueError("private_hidden and trunk_hidden must be nonnegative; "
                             "private_layers must be positive")
        if self.private_hidden > 0 and (self.trunk_hidden < 1 or self.private_decoder_layers < 1):
            raise ValueError("private_hidden > 0 requires trunk_hidden > 0 and "
                             "private_decoder_layers >= 1")
        check_architecture(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "HistoryPolicyConfig":
        """The config of a stored ``model_config``. Keys of removed options are
        accepted at their only former default and refused otherwise."""
        record = dict(record)
        for key, default in RETIRED_POLICY_KEYS.items():
            if key in record and record.pop(key) != default:
                raise ValueError(f"model_config sets the removed option {key}; "
                                 "load it with an older source tree")
        return cls(**record)

    @property
    def aux_head_names(self) -> tuple[str, ...]:
        return parse_aux_heads(self.aux_heads)

    @property
    def state_width(self) -> int:
        return self.private_hidden or self.width

    @property
    def action_inputs(self) -> int:
        """Input width of the action tower."""
        return self.act_dim + (AFTERSTATE_DIM if self.candidate_afterstate else 0)

    @property
    def fused_width(self) -> int:
        """Input width of the scorer: decision state, candidate, optional context."""
        return self.state_width + self.action_width * (2 if self.candidate_context else 1)

    @property
    def scorer_feature_width(self) -> int:
        """Candidate feature width read by the lead and response heads."""
        return self.candidate_router_width if self.candidate_router_rounds > 0 else self.fused_width

    @property
    def critic_inputs(self) -> int:
        return self.obs_dim + HIDDEN_DIM + (SEAT_FEATURES if self.critic_seat_identity else 0)


def config_record(config: HistoryPolicyConfig) -> dict[str, Any]:
    """``asdict(config)`` without the ``_arch`` fields that are off (see ``_arch``)."""
    record = asdict(config)
    for f in fields(config):
        if "omit_with" not in f.metadata:
            continue
        names = f.metadata["omit_with"] or (f.name,)
        if all(getattr(config, n) == _DEFAULTS[n] for n in names):
            del record[f.name]
    return record


_DEFAULTS = {f.name: f.default for f in fields(HistoryPolicyConfig)}


@dataclass
class StreamBatch:
    """Padded public streams of several matches on one device."""
    tokens: Tensor    # uint8 [B, T, TOKEN_DIM]
    rounds: Tensor    # int64 [B, T]
    phases: Tensor    # int64 [B, T]
    lengths: Tensor   # int64 [B]
    pos_seat: Tensor | None = None    # optional cached uint8/int64 [B, S]
    pos_round: Tensor | None = None   # optional cached uint8/int64 [B, S]
    decoder_kv: Tensor | None = None  # frozen rollout only: [layers, 2, B, heads, S, depth]
    grid_kv: tuple[Tensor, Tensor] | None = None  # frozen rollout only: ([B, S, D], [B, S, D])
    # Round-summary caches only: the streams are compact contexts [BOS, summaries,
    # current-round events] and this int64 [B] is the number of those positions each
    # decision of the stream may read (``DecisionInputs.prefix`` stays the public
    # prefix, which the observation mask hashes).
    context_prefix: Tensor | None = None

    @staticmethod
    def host_arrays(streams: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Zero-padded ``(tokens, rounds, phases, lengths)`` host arrays, in field order."""
        count = len(streams)
        longest = max((len(t) for t, _, _ in streams), default=0)
        tokens = np.zeros((count, longest, TOKEN_DIM), dtype=np.uint8)
        rounds = np.zeros((count, longest), dtype=np.int64)
        phases = np.full((count, longest), PLAY_PHASE, dtype=np.int64)
        lengths = np.zeros(count, dtype=np.int64)
        for b, (t, r, p) in enumerate(streams):
            n = len(t)
            lengths[b] = n
            if n:
                tokens[b, :n] = t
                rounds[b, :n] = r
                phases[b, :n] = p
        return tokens, rounds, phases, lengths

    @staticmethod
    def from_arrays(streams: list[tuple[np.ndarray, np.ndarray, np.ndarray]], device
                    ) -> "StreamBatch":
        from train.history_transfers import upload_arrays
        # One packed host-to-device copy on CUDA; zero-copy views on the CPU.
        return StreamBatch(*upload_arrays(StreamBatch.host_arrays(streams), device))

    @staticmethod
    def from_streams(streams: list[PublicStream], device) -> "StreamBatch":
        return StreamBatch.from_arrays([s.arrays() for s in streams], device)


@dataclass
class MatchGroup:
    """Matches of one learner length group (``length_groups``) and their decisions."""
    matches: Tensor       # int64 [m], stream indices in the StreamBatch
    rows: Tensor          # int64 [r], decision indices whose match is in this group
    local_match: Tensor   # int64 [r], each decision's position in ``matches``
    tokens: int           # public tokens to encode: the longest cited prefix
    match_rank: Tensor | None = None  # int64 [r], host-planned (see DecisionInputs)
    match_slots: int = 0


def length_groups(cited: np.ndarray, groups: int, width: int) -> list[np.ndarray]:
    """Partition matches into at most ``groups`` sets of similar encode length.

    ``cited[m]`` is the number of tokens match ``m``'s decisions read. Sorted by
    length, contiguous runs are chosen by dynamic programming to minimise the
    padded encoder work, ``sum_g n_g * T_g * (1 + T_g / (6 * width))`` (linear
    layers plus attention, in units of a width-sized token row). Returns match
    index arrays, longest group first.
    """
    order = np.argsort(-cited, kind="stable")
    ordered = cited[order].astype(np.float64) + 1.0          # + BOS
    n = len(order)
    groups = max(1, min(int(groups), n))
    unit = ordered * (1.0 + ordered / (6.0 * width))          # cost per match, group led by i
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    choice = np.zeros((groups + 1, n + 1), np.int64)
    layers = [best]
    ends = np.arange(1, n + 1)
    for g in range(1, groups + 1):
        previous, current = layers[-1], np.full(n + 1, np.inf)
        for start in range(n):
            if not np.isfinite(previous[start]):
                continue
            cost = previous[start] + (ends[start:] - start) * unit[start]
            better = cost < current[start + 1:]
            current[start + 1:][better] = cost[better]
            choice[g, start + 1:][better] = start
        layers.append(current)
    g = int(np.argmin([layer[n] for layer in layers[1:]])) + 1
    bounds, end = [], n
    while g > 0 and end > 0:
        start = int(choice[g, end])
        bounds.append((start, end))
        end, g = start, g - 1
    return [order[a:b] for a, b in reversed(bounds)]


@dataclass
class DecisionInputs:
    """Everything the actor needs for a batch of decisions.

    ``match_index[i]`` selects the stream of decision ``i`` inside the
    ``StreamBatch``; ``prefix[i]`` is how many of its tokens the decision may
    read. Candidates are ragged: ``cand[offsets[i]:offsets[i + 1]]`` are the
    full canonical candidates of decision ``i`` in engine order.
    ``match_groups`` (learner only, optional) encodes the streams in length
    groups, each only as far as its decisions read, instead of one batch
    padded to the longest stream.
    """
    streams: StreamBatch
    match_index: Tensor   # int64 [n]
    prefix: Tensor        # int64 [n]
    obs: Tensor           # uint8 or float [n, obs_dim]
    seat: Tensor          # int64 [n]
    cand: Tensor          # uint8 or float [sum_k, act_dim]
    offsets: Tensor       # int64 [n + 1]
    candidate_rows: Tensor | None = None  # optional precomputed ragged integer index
    one_decision_per_stream: bool = False  # rows match stream order; collector only
    match_groups: list[MatchGroup] | None = None
    # Optional host-planned layout of batched match attention: each decision's
    # rank among its match's decisions (in row order) and the largest per-match
    # count. The same integers the device would compute, without its sync.
    match_rank: Tensor | None = None
    match_slots: int = 0
    # int64 [n], optional 0-based round index for each decision.
    round_index: Tensor | None = None
    # Learner only: built from the same public stream and row indices before upload.
    round_plan: RoundPlan | None = None
    learner_graphs: LearnerGraphs | None = None

    @property
    def decisions(self) -> int:
        return len(self.obs)

    @property
    def counts(self) -> Tensor:
        return self.offsets[1:] - self.offsets[:-1]

    @property
    def rows(self) -> Tensor:
        if self.candidate_rows is not None:
            return self.candidate_rows
        return torch.repeat_interleave(torch.arange(self.decisions, device=self.obs.device),
                                       self.counts, output_size=len(self.cand))


# ---- actor --------------------------------------------------------------------

def sinusoidal(length: int, width: int, device, dtype) -> Tensor:
    positions = torch.arange(length, device=device, dtype=dtype)[:, None]
    frequencies = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype)
                            * (-math.log(10000.0) / width))
    table = torch.zeros(length, width, device=device, dtype=dtype)
    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)
    return table


def segment_log_softmax(scores: Tensor, rows: Tensor, count: int) -> Tensor:
    """Log-softmax of ``scores`` within the segments named by ``rows``."""
    top = torch.full((count,), float("-inf"), device=scores.device, dtype=scores.dtype)
    # Keep the shift in autograd. Its derivative cancels the residual from
    # FP32 segment sums when several hundred legal plays share a row.
    top = top.scatter_reduce(0, rows, scores, reduce="amax")
    centered = scores - top.index_select(0, rows)
    shifted = centered.exp()
    total = torch.zeros(count, device=scores.device, dtype=scores.dtype).index_add_(0, rows, shifted)
    # Take one log per decision. Its backward sums upstream weights before
    # dividing, avoiding many atomic adds of the same small reciprocal.
    # Nonempty segments include exp(0). Clamp only for unused row IDs.
    return centered - total.clamp_min(0.5).log().index_select(0, rows)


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


# ---- critic -------------------------------------------------------------------

class HistoryCritic(nn.Module):
    """Separate value network over the privileged training state.

    Input is the acting seat's observation and the three hidden hands' per-card
    counts (training-time information the actor never sees). Uses the flat MLP
    tower by default, or ``RankFieldCriticEncoder`` when ``critic_rank_layers > 0``.
    With ``vrpo=True``, adds a zero-initialised candidate Q-head so ``Q(s, c) == V(s)``
    at initialisation. Randomly initialised; shares nothing with the actor or any
    old critic.
    """

    def __init__(self, config: HistoryPolicyConfig = HistoryPolicyConfig()) -> None:
        super().__init__()
        self.config = config
        if config.critic_rank_layers > 0:
            from train.history_critic import RankFieldCriticEncoder
            self.rank_encoder = RankFieldCriticEncoder(
                width=config.critic_rank_width, layers=config.critic_rank_layers,
                heads=config.critic_rank_heads, negative_slope=config.negative_slope,
                seat_identity=config.critic_seat_identity)
            feature_width = config.critic_rank_width
        else:
            self.tower = mlp(config.critic_inputs, config.critic_width, config.critic_layers,
                             config.negative_slope, norm=config.hidden_norm)
            feature_width = config.critic_width
        self.head = nn.Linear(feature_width, 1)
        if config.vrpo:
            q_width = config.vrpo_q_width
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0x5652504F)
                self.q_project = nn.Linear(feature_width, q_width)
                self.q_candidate = nn.Sequential(
                    nn.Linear(config.act_dim, q_width),
                    activation_module(config.negative_slope, inplace=True),
                    nn.Linear(q_width, q_width))
                nn.init.zeros_(self.q_candidate[2].weight)
                nn.init.zeros_(self.q_candidate[2].bias)
            self.q_scale = q_width ** -0.5

    @property
    def is_structured(self) -> bool:
        return self.config.critic_rank_layers > 0

    @property
    def feature_width(self) -> int:
        return self.config.critic_rank_width if self.is_structured else self.config.critic_width

    def features(self, obs: Tensor, hidden: Tensor, seats: Tensor | None = None, *,
                 precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``[n, feature_width]`` privileged state representation."""
        if self.is_structured:
            return self.rank_encoder(obs, hidden, seats, precomputed=precomputed_rank_features)
        parts = [obs.float(), hidden.float().reshape(len(obs), -1)]
        if self.config.critic_seat_identity:
            parts.append(obs.new_zeros((len(obs), SEAT_FEATURES), dtype=torch.float32)
                         if seats is None else seats.float().reshape(len(obs), SEAT_FEATURES))
        return self.tower(torch.cat(parts, dim=-1))

    def forward(self, obs: Tensor, hidden: Tensor, seats: Tensor | None = None,
                *, targets: list | None = None,
                precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``seats`` (``train.history_candidates.seat_features``) is read only with
        ``critic_seat_identity``; omitted, every other seat counts as the current
        weights, which is what evaluation of one model in all seats means."""
        if targets is not None:
            return self.head(self.rank_encoder(obs, hidden, seats, targets=targets,
                                               precomputed=precomputed_rank_features)).squeeze(-1)
        return self.head(self.features(obs, hidden, seats,
                                       precomputed_rank_features=precomputed_rank_features)).squeeze(-1)

    def forward_chosen(self, obs: Tensor, hidden: Tensor, chosen_cand: Tensor,
                       seats: Tensor | None = None, *,
                       precomputed_rank_features: tuple[Tensor, ...] | None = None) -> Tensor:
        """``[n]`` Q(s, a_chosen) for one candidate per decision (``vrpo=True``)."""
        if not self.config.vrpo:
            raise ValueError("forward_chosen requires a VRPO critic (vrpo=True)")
        feature = self.features(obs, hidden, seats, precomputed_rank_features=precomputed_rank_features)
        base = self.head(feature).squeeze(-1)
        return base + (self.q_project(feature) * self.q_candidate(chosen_cand.float())).sum(-1) * self.q_scale

    def forward_all(self, obs: Tensor, hidden: Tensor, cand: Tensor, counts: Tensor,
                    seats: Tensor | None = None) -> Tensor:
        """``[sum_k]`` Q(s, c) for every legal candidate in decision order (``vrpo=True``)."""
        if not self.config.vrpo:
            raise ValueError("forward_all requires a VRPO critic (vrpo=True)")
        feature = self.features(obs, hidden, seats)
        base = self.head(feature).squeeze(-1)
        projected = self.q_project(feature)
        rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
        return base[rows] + (projected[rows] * self.q_candidate(cand.float())).sum(-1) * self.q_scale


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
