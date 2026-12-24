"""Checkpoint architecture and serialization for the history policy and critic."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import gd

from train.history_activation import check_slope
from train.history_aux import canonical_aux_heads, parse_aux_heads
from train.history_candidates import AFTERSTATE_DIM, SEAT_FEATURES
from train.history_config import check_architecture
from train.rollout_targets import HIDDEN_DIM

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
