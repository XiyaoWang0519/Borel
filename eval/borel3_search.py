"""Deployable zero-leakage inference-time search for Borel 3.

The deploy bundle keeps Borel 3's 16-slot privileged ``HistoryCritic`` and the
``AllocationHead`` / ``RankCountHead`` belief heads while stripping optimizer,
table, RNG and ``future`` training state. Search evaluates candidate afterstates
only on determinized worlds drawn from public information and the acting seat's
own observation, then weights them with the same public-only heads.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import gd
import numpy as np
import torch
from torch import Tensor

from eval.duplicate import (DuplicateScore, deal_set_sha256, generate_deals, play_duplicate,
                            summarize_duplicates)
from eval.history_policy import HistoryPolicy
from infra.history_artifacts import engine_digest
from train import ckpt
from train.borel3 import DEPTHS, STAGE
from train.borel3.auxiliary import ALLOCATIONS, AllocationHead, RankCountHead
from train.borel3.history import PublicCache
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, make_engine
from train.common.critic import HistoryCritic
from train.history_critic import RECOMMENDED_RANK_CRITIC
from train.history_policy_config import HistoryPolicyConfig
from train.public_history import TOKEN_SCHEMA_VERSION, PublicStream
from train.rollout_targets import hidden_counts, team_return

__all__ = [
    "Borel3SearchBundle",
    "Borel3SearchConfig",
    "Borel3SearchPolicy",
    "allocation_to_card_weights",
    "export_deploy_bundle",
    "load_borel3_search_bundle",
    "verify_borel3_hidden_hand_invariance",
]

_PLAY = int(gd.Phase.Play)
_ALLOCATION_INDEX = {tuple(allocation): index for index, allocation in enumerate(ALLOCATIONS)}
_DEPLOY_KEYS = ("stage", "token_schema", "init", "teacher", "run_identity", "lineage",
                "model_config", "progress", "model", "critic")


@dataclass
class Borel3SearchBundle:
    """Deployment weights: actor, privileged critic and public belief heads."""
    actor: Borel3Actor
    critic: HistoryCritic
    allocation: AllocationHead | None
    rank_count: RankCountHead | None
    model_config: Borel3Config


def export_deploy_bundle(ckpt_path: Path | str, out_path: Path | str) -> Path:
    """Strip training-only state from a Borel 3 checkpoint for deployment."""
    from train.borel3.ppo import _read

    payload = _read(ckpt_path)
    if "auxiliary" not in payload:
        raise ValueError("Borel 3 checkpoint has no auxiliary heads")
    auxiliary = {name: tensor for name, tensor in payload["auxiliary"].items()
                 if not name.startswith("future.")}
    kept = {key: payload[key] for key in _DEPLOY_KEYS if key in payload}
    missing = [key for key in ("stage", "token_schema", "init", "lineage", "model_config",
                               "progress", "model", "critic") if key not in kept]
    if missing:
        raise ValueError(f"incomplete Borel 3 checkpoint: missing {missing}")
    kept.setdefault("teacher", payload.get("teacher"))
    kept.setdefault("run_identity", payload.get("run_identity"))
    kept["auxiliary"] = auxiliary
    kept["deploy_bundle"] = True
    destination = Path(out_path)
    ckpt.save_checkpoint(destination, kept)
    return destination


def _validate_payload(raw: dict[str, Any]) -> dict[str, Any]:
    if raw.get("deploy_bundle") is True:
        required = ("stage", "token_schema", "init", "teacher", "run_identity", "lineage",
                    "model_config", "progress", "model", "critic", "auxiliary")
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValueError(f"incomplete Borel 3 deploy bundle: missing {missing}")
        if (raw.get("stage") != STAGE or raw.get("token_schema") != TOKEN_SCHEMA_VERSION
                or raw.get("init") != "random" or raw.get("teacher") is not None
                or not raw.get("lineage")):
            raise ValueError("expected a Borel 3 deploy bundle from random self-play")
        if raw["run_identity"]["engine_digest"] != engine_digest():
            raise ValueError("engine digest mismatch")
        return raw
    payload = ckpt.validate_checkpoint_payload(raw)
    if (payload.get("stage") != STAGE or payload.get("token_schema") != TOKEN_SCHEMA_VERSION
            or payload.get("init") != "random" or payload.get("teacher") is not None
            or not payload.get("lineage")):
        raise ValueError("expected a Borel 3 checkpoint from random self-play")
    if payload["run_identity"]["engine_digest"] != engine_digest():
        raise ValueError("engine digest mismatch")
    return payload


def load_borel3_search_bundle(path: Path | str, device: str = "cpu") -> Borel3SearchBundle:
    """Load either a full Borel 3 training checkpoint or a deploy bundle."""
    raw = ckpt.load_cpu(path)
    payload = _validate_payload(raw)
    model_config = Borel3Config(**payload["model_config"])
    auxiliary = payload["auxiliary"]
    if not isinstance(auxiliary, dict):
        raise ValueError("auxiliary state must be a mapping")
    unknown = [name for name in auxiliary
               if not name.startswith(("allocation.", "rank_count.", "future."))]
    if unknown:
        raise ValueError(f"unexpected auxiliary keys: {sorted(unknown)}")
    allocation_sd = {name[len("allocation."):]: value for name, value in auxiliary.items()
                     if name.startswith("allocation.")}
    rank_sd = {name[len("rank_count."):]: value for name, value in auxiliary.items()
               if name.startswith("rank_count.")}
    with torch.random.fork_rng(devices=[]):
        actor = Borel3Actor(model_config)
        critic = HistoryCritic(HistoryPolicyConfig(
            critic_seat_identity=True, **RECOMMENDED_RANK_CRITIC))
        allocation = AllocationHead(model_config) if allocation_sd else None
        rank_count = RankCountHead(model_config) if rank_sd else None
    actor.load_state_dict(payload["model"])
    critic.load_state_dict(payload["critic"])
    if allocation is not None:
        allocation.load_state_dict(allocation_sd)
    if rank_count is not None:
        rank_count.load_state_dict(rank_sd)
    target = torch.device(device)
    actor = actor.to(target).eval()
    critic = critic.to(target).eval()
    if allocation is not None:
        allocation = allocation.to(target).eval()
    if rank_count is not None:
        rank_count = rank_count.to(target).eval()
    return Borel3SearchBundle(actor=actor, critic=critic, allocation=allocation,
                              rank_count=rank_count, model_config=model_config)


@dataclass(frozen=True)
class Borel3SearchConfig:
    depth: int = 4
    max_worlds: int = 8
    top_actions: int = 3
    sampler: str = "allocation_rank"
    belief_floor: float = 0.05
    rank_weight: float = 0.25
    trigger: str = "unsure"
    confidence_threshold: float = 0.80
    kl_beta: float = 5.0
    critic_batch_size: int = 256

    def __post_init__(self) -> None:
        if self.depth not in DEPTHS:
            raise ValueError("search depth must be one of 1, 2, 4")
        if self.max_worlds < 1 or self.top_actions < 1 or self.critic_batch_size < 1:
            raise ValueError("max_worlds, top_actions and critic_batch_size must be positive")
        if self.sampler not in ("uniform", "conditional", "allocation_rank"):
            raise ValueError("unknown sampler")
        if self.trigger not in ("all", "unsure"):
            raise ValueError("unknown trigger")
        if not (math.isfinite(self.belief_floor) and 0.0 <= self.belief_floor <= 1.0):
            raise ValueError("belief_floor must be a probability")
        if not (math.isfinite(self.rank_weight) and self.rank_weight >= 0.0):
            raise ValueError("rank_weight must be finite and nonnegative")
        if not (math.isfinite(self.confidence_threshold)
                and 0.0 < self.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in (0, 1]")
        if not math.isfinite(self.kl_beta):
            raise ValueError("kl_beta must be finite")


def allocation_to_card_weights(alloc_logits: Tensor, active: Tensor, obs: Tensor,
                               belief_floor: float = 0.05) -> list[float]:
    """Expected per-face (next, partner, previous) card shares for sampling.

    Returns the flat 3 x 54 layout expected by ``determinize_weighted``:
    ``weights[(relative_seat - 1) * 54 + face]`` for relative seats next,
    partner and previous.
    """
    if not (math.isfinite(belief_floor) and 0.0 <= belief_floor <= 1.0):
        raise ValueError("belief_floor must be a probability")
    logits = torch.as_tensor(alloc_logits)
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.shape != (54, len(ALLOCATIONS)):
        raise ValueError(f"expected allocation logits [54, {len(ALLOCATIONS)}], "
                         f"got {tuple(logits.shape)}")
    mask = torch.as_tensor(active)
    if mask.ndim == 2 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.shape != (54,):
        raise ValueError(f"expected active mask [54], got {tuple(mask.shape)}")
    observation = torch.as_tensor(obs)
    if observation.ndim == 2 and observation.shape[0] == 1:
        observation = observation[0]
    if observation.shape != (1849,):
        raise ValueError(f"expected one observation [1849], got {tuple(observation.shape)}")
    device = logits.device
    mask = mask.to(device=device, dtype=torch.bool)
    obs_f = observation.to(device=device, dtype=torch.float32)
    unseen = obs_f[108:216].reshape(2, 54).sum(0)
    known = obs_f[1687:].reshape(3, 54).transpose(0, 1)  # [54, 3]
    free_unseen = (unseen - known.sum(dim=1)).clamp_min(0.0)
    classes = torch.tensor(ALLOCATIONS, device=device, dtype=torch.float32)
    probs = torch.softmax(logits.to(dtype=torch.float32), dim=-1)
    valid_mask = mask & (unseen > 0)
    if not torch.isfinite(probs[valid_mask]).all():
        raise ValueError("active allocation face has no valid class")
    expected = probs @ classes
    free_expected = (expected - known).clamp_min(0.0)
    free_mask = valid_mask & (free_unseen > 0)
    shares = (free_expected / free_unseen.clamp_min(1.0)[:, None]).clamp(0.0, 1.0)
    blended = (1.0 - belief_floor) * shares + belief_floor / 3.0
    uniform = torch.full_like(blended, 1.0 / 3.0)
    weights = torch.where(free_mask[:, None], blended, uniform)
    # Layout: relative-seat major (next, partner, previous), then face.
    return weights.transpose(0, 1).reshape(-1).detach().cpu().tolist()


def _world_rank_totals(counts: np.ndarray) -> np.ndarray:
    natural = counts[..., :52].reshape(*counts.shape[:-1], 13, 4).sum(-1)
    return np.concatenate((natural, counts[..., 52:54]), axis=-1)


def _pair_correction(world_counts: np.ndarray, card_weights: Sequence[float],
                     alloc_log_probs: np.ndarray, active: np.ndarray,
                     unseen: np.ndarray, known_sum: np.ndarray | None = None) -> np.ndarray:
    """Joint allocation log probability minus independent marginal log probability."""
    worlds = len(world_counts)
    correction = np.zeros(worlds, dtype=np.float64)
    free_pair = active & (unseen == 2)
    if known_sum is not None:
        free_pair = free_pair & (known_sum == 0)
    faces = np.flatnonzero(free_pair)
    for face in faces:
        counts = world_counts[:, :, face].astype(np.int64)
        class_index = np.empty(worlds, dtype=np.int64)
        for wi in range(worlds):
            key = (int(counts[wi, 0]), int(counts[wi, 1]), int(counts[wi, 2]))
            class_index[wi] = _ALLOCATION_INDEX.get(key, -1)
        log_joint = np.full(worlds, -30.0, dtype=np.float64)
        valid = class_index >= 0
        log_joint[valid] = alloc_log_probs[face, class_index[valid]]
        log_joint = np.where(np.isfinite(log_joint), log_joint, -30.0)
        probabilities = np.asarray([card_weights[s * 54 + face] for s in range(3)],
                                   dtype=np.float64)
        log_p = np.log(np.maximum(probabilities, 1e-30))
        # Two copies: multinomial coefficient is 1 for a pair, 2 for a 1-1 split.
        log_coefficient = np.where(counts.max(axis=1) >= 2, 0.0, math.log(2.0))
        log_independent = log_coefficient + (counts.astype(np.float64) * log_p[None, :]).sum(1)
        correction += log_joint - log_independent
    return correction


def _rank_correction(world_counts: np.ndarray, rank_log_probs: np.ndarray,
                     rank_weight: float) -> np.ndarray:
    """RankCountHead log likelihood over the three opponent relative seats."""
    ranks = _world_rank_totals(world_counts).astype(np.int64)  # [W, 3, 15]
    rows = rank_log_probs[1:4].astype(np.float64)               # [3, 15, 9]
    seats = np.arange(3)[None, :, None]
    rank_ids = np.arange(15)[None, None, :]
    log_probs = rows[seats, rank_ids, ranks]                    # [W, 3, 15]
    log_probs = np.where(np.isfinite(log_probs), log_probs, -30.0)
    return rank_weight * log_probs.sum(axis=(1, 2))


class Borel3SearchPolicy(HistoryPolicy):
    """Public-information determinized critic search around a Borel 3 actor."""

    def __init__(self, bundle: Borel3SearchBundle,
                 config: Borel3SearchConfig | None = None, *,
                 cfg: Borel3SearchConfig | None = None,
                 name: str | None = None, device: str | None = None) -> None:
        if cfg is not None:
            if config is not None:
                raise TypeError("pass either config or cfg, not both")
            config = cfg
        config = config or Borel3SearchConfig()
        super().__init__(bundle.actor, name=name or f"Borel 3 search k={config.depth}/{config.sampler}",
                         device=device or str(bundle.actor.history.bos.device))
        self.bundle = bundle
        self.config = config
        self.depth = config.depth
        self.critic = bundle.critic.to(self.device).eval()
        self.allocation = (None if bundle.allocation is None
                           else bundle.allocation.to(self.device).eval())
        self.rank_count = (None if bundle.rank_count is None
                           else bundle.rank_count.to(self.device).eval())
        self._cache = PublicCache()
        self.calls = 0
        self.triggered = 0
        self.overrides = 0

    @property
    def cache(self) -> PublicCache:
        return self._cache

    @cache.setter
    def cache(self, value: PublicCache) -> None:
        self._cache = value

    def start_match(self, match_id: int = -1) -> None:
        super().start_match(match_id)
        self._cache = PublicCache()

    @staticmethod
    def _early_info(baseline: int, top_p: float, log_probs: np.ndarray | None,
                    cfg: Borel3SearchConfig) -> dict[str, Any]:
        value = 0.0 if log_probs is None else float(log_probs[baseline])
        return {
            "chosen": int(baseline),
            "baseline": int(baseline),
            "triggered": False,
            "sampler": cfg.sampler,
            "worlds": 0,
            "candidates": [int(baseline)],
            "log_probs": [value],
            "means": [],
            "scores": [value],
            "world_weights": [],
            "override": False,
            "top_p": float(top_p),
        }

    @staticmethod
    @torch.no_grad()
    def _critic_values(critic: HistoryCritic, observations: list[np.ndarray],
                       hiddens: list[np.ndarray], signs: list[float],
                       device: torch.device, batch_size: int) -> np.ndarray:
        values = np.empty(len(observations), dtype=np.float64)
        if not observations:
            return values
        obs_array = np.stack(observations, axis=0).astype(np.float32, copy=False)
        hidden_array = np.stack(hiddens, axis=0)
        sign_array = np.asarray(signs, dtype=np.float64)
        for start in range(0, len(observations), batch_size):
            end = min(len(observations), start + batch_size)
            obs_t = torch.as_tensor(obs_array[start:end], device=device, dtype=torch.float32)
            hidden_t = torch.as_tensor(hidden_array[start:end], device=device)
            raw = critic(obs_t, hidden_t).detach().float().reshape(-1).cpu().numpy()
            values[start:end] = raw.astype(np.float64) * sign_array[start:end]
        return values

    @torch.no_grad()
    def select_with_info(self, engine: gd.Engine, state: gd.MatchState,
                         actions: Sequence[gd.Action], rng: random.Random | None
                         ) -> tuple[int, dict[str, Any]]:
        self.calls += 1
        self.begin_decision(state)
        cfg = self.config
        actions = list(actions)
        if int(state.phase) != _PLAY:
            if self.heuristic_tribute:
                choice = int(engine.greedy(state))
                return choice, self._early_info(choice, 1.0, None, cfg)
            if len(actions) == 1:
                return 0, self._early_info(0, 1.0, None, cfg)
        inputs = self.decision_inputs(engine, state, actions)
        exit_ = self.actor.exits(inputs, (cfg.depth,), caches=[self._cache])[cfg.depth]
        if not torch.isfinite(exit_.log_probs).all():
            raise FloatingPointError("non-finite Borel 3 policy")
        log_probs = exit_.log_probs.detach().float().cpu().numpy().astype(np.float64)
        if len(log_probs) != len(actions):
            raise RuntimeError("actor log_probs disagree with the legal candidate list")
        baseline = int(np.argmax(log_probs))
        top_p = float(math.exp(float(log_probs[baseline])))
        if len(actions) == 1:
            return baseline, self._early_info(baseline, top_p, log_probs, cfg)
        if int(state.phase) != _PLAY:
            return baseline, self._early_info(baseline, top_p, log_probs, cfg)
        if cfg.trigger == "unsure" and top_p >= cfg.confidence_threshold:
            return baseline, self._early_info(baseline, top_p, log_probs, cfg)

        order = [int(index) for index in np.argsort(-log_probs, kind="stable")]
        candidates = ([baseline] + [index for index in order if index != baseline])
        candidates = candidates[:min(cfg.top_actions, len(actions))]
        if len(candidates) < 2:
            return baseline, self._early_info(baseline, top_p, log_probs, cfg)

        if rng is None:
            rng = random.Random(0)
        seat = int(state.to_move)
        card_weights: list[float] | None = None
        alloc_log_probs: np.ndarray | None = None
        active_np: np.ndarray | None = None
        rank_log_probs: np.ndarray | None = None
        if cfg.sampler != "uniform":
            if self.allocation is None:
                raise ValueError(f"sampler={cfg.sampler!r} requires an AllocationHead in the bundle")
            alloc_logits, active = self.allocation(exit_.board, inputs.obs)
            card_weights = allocation_to_card_weights(
                alloc_logits[0], active[0], inputs.obs[0], belief_floor=cfg.belief_floor)
            if cfg.sampler == "allocation_rank":
                alloc_log_probs = torch.log_softmax(
                    alloc_logits[0].float(), dim=-1).detach().cpu().numpy()
                active_np = active[0].detach().cpu().numpy().astype(bool)
                if self.rank_count is not None and cfg.rank_weight:
                    rank_logits = self.rank_count(exit_.board, inputs.obs)
                    rank_log_probs = torch.log_softmax(
                        rank_logits[0].float(), dim=-1).detach().cpu().numpy()

        worlds: list[gd.MatchState] = []
        for _ in range(cfg.max_worlds):
            seed = int(rng.getrandbits(64))
            if cfg.sampler == "uniform":
                world = state.determinize_uniform(seat, seed)
            else:
                world = state.determinize_weighted(seat, seed, card_weights, conditional=True)
            worlds.append(world)

        if cfg.sampler in ("uniform", "conditional"):
            world_weights = np.full(len(worlds), 1.0 / len(worlds), dtype=np.float64)
        else:
            assert alloc_log_probs is not None and active_np is not None
            obs_np = inputs.obs[0].detach().float().cpu().numpy()
            unseen_np = obs_np[108:216].reshape(2, 54).sum(axis=0)
            known_sum_np = obs_np[1687:].reshape(3, 54).sum(axis=0)
            counts_all = np.stack([hidden_counts(world, seat) for world in worlds], axis=0)
            log_weights = _pair_correction(
                counts_all, card_weights, alloc_log_probs, active_np, unseen_np, known_sum_np)
            if rank_log_probs is not None and cfg.rank_weight:
                log_weights += _rank_correction(counts_all, rank_log_probs, cfg.rank_weight)
            shifted = log_weights - float(np.max(log_weights))
            clipped = np.maximum(shifted, -6.0)
            weights = np.exp(clipped)
            world_weights = weights / weights.sum()

        root_seat = int(state.to_move)
        values = np.zeros((len(worlds), len(candidates)), dtype=np.float64)
        leaf_observations: list[np.ndarray] = []
        leaf_hiddens: list[np.ndarray] = []
        leaf_signs: list[float] = []
        leaf_slots: list[tuple[int, int]] = []
        for wi, world in enumerate(worlds):
            world_bytes = world.serialize()
            for j, candidate in enumerate(candidates):
                branch = gd.MatchState.deserialize(world_bytes)
                engine.apply(branch, actions[candidate])
                while branch.phase != gd.Phase.RoundEnd:
                    legal = engine.legal_actions(branch)
                    if len(legal) != 1:
                        break
                    engine.apply(branch, legal[0])
                if branch.phase == gd.Phase.RoundEnd:
                    values[wi, j] = team_return(
                        engine.end_round(branch).seat_return, root_seat)
                else:
                    acting = int(branch.to_move)
                    leaf_slots.append((wi, j))
                    leaf_observations.append(
                        np.asarray(branch.observation(acting), dtype=np.float32))
                    leaf_hiddens.append(hidden_counts(branch, acting))
                    leaf_signs.append(1.0 if acting % 2 == root_seat % 2 else -1.0)
        if leaf_slots:
            leaf_values = self._critic_values(
                self.critic, leaf_observations, leaf_hiddens, leaf_signs, self.device,
                cfg.critic_batch_size)
            for index, (wi, j) in enumerate(leaf_slots):
                values[wi, j] = leaf_values[index]
        means = world_weights @ values
        candidate_log_probs = np.asarray(
            [float(log_probs[index]) for index in candidates], dtype=np.float64)
        scores = candidate_log_probs + cfg.kl_beta * means
        chosen_local = int(np.argmax(scores))
        chosen = int(candidates[chosen_local])
        self.triggered += 1
        if chosen != baseline:
            self.overrides += 1
        info = {
            "chosen": chosen,
            "baseline": int(baseline),
            "triggered": True,
            "sampler": cfg.sampler,
            "worlds": len(worlds),
            "candidates": [int(c) for c in candidates],
            "log_probs": [float(x) for x in candidate_log_probs],
            "means": [float(x) for x in means],
            "scores": [float(x) for x in scores],
            "world_weights": world_weights,
            "override": bool(chosen != baseline),
            "top_p": top_p,
            "ess": float(1.0 / np.sum(world_weights ** 2)),
        }
        return chosen, info

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        choice, _ = self.select_with_info(engine, state, actions, rng)
        return choice


@torch.no_grad()
def verify_borel3_hidden_hand_invariance(bundle: Borel3SearchBundle,
                                         cfg: Borel3SearchConfig, *,
                                         deals: int = 4, checks: int = 8,
                                         seed: int = 20261230) -> dict[str, Any]:
    """Audit bit-exact search invariance to reshuffled opponent hidden hands."""
    if deals < 1 or checks < 1:
        raise ValueError("deals and checks must be positive")
    engine = make_engine()
    hands = generate_deals(deals, seed)
    move_rng = random.Random(seed + 0x5EED)
    checked = 0
    triggered_checks = 0
    swapped_hands_changed = 0
    mismatches = 0
    max_score_diff = 0.0
    per_deal = max(1, (checks + deals - 1) // deals)
    for deal_index, deal in enumerate(hands):
        if checked >= checks:
            break
        state = gd.MatchState()
        engine.set_deal(state, deal)
        table = Table(state, PublicStream(deal_index))
        for _ in range(move_rng.randint(4, 12)):
            legal = table.pending(engine)
            if not legal:
                break
            table.play(engine, legal[move_rng.randrange(len(legal))])
        target = min(per_deal, checks - checked)
        for _ in range(target):
            if table.state.phase == gd.Phase.RoundEnd:
                break
            legal = table.pending(engine)
            if not legal:
                break
            seat = int(table.state.to_move)
            alt = table.state.determinize_uniform(seat, move_rng.getrandbits(64))
            assert list(table.state.hand(seat)) == list(alt.hand(seat))
            if any(list(table.state.hand(s)) != list(alt.hand(s))
                   for s in range(4) if s != seat):
                swapped_hands_changed += 1
            check_seed = move_rng.getrandbits(64)
            stream_arrays = table.stream.arrays()
            observed = []
            for source in (table.state, alt):
                policy = Borel3SearchPolicy(bundle, cfg)
                policy.start_match(deal_index)
                policy.stream.extend_tokens(*stream_arrays)
                observed.append(policy.select_with_info(
                    engine, source, legal, random.Random(check_seed)))
            (choice_a, info_a), (choice_b, info_b) = observed
            checked += 1
            if info_a["triggered"] and info_b["triggered"]:
                triggered_checks += 1
            scores_a = ([float(x) for x in info_a.get("scores", [])]
                        + [float(x) for x in info_a.get("means", [])])
            scores_b = ([float(x) for x in info_b.get("scores", [])]
                        + [float(x) for x in info_b.get("means", [])])
            if len(scores_a) != len(scores_b):
                mismatches += 1
            else:
                diff = max((abs(a - b) for a, b in zip(scores_a, scores_b)), default=0.0)
                max_score_diff = max(max_score_diff, diff)
                if (choice_a != choice_b or diff > 0.0
                        or info_a["triggered"] != info_b["triggered"]):
                    mismatches += 1
            table.play(engine, legal[move_rng.randrange(len(legal))])
    result = {
        "checked_states": checked,
        "triggered_states": triggered_checks,
        "swapped_hands_changed": swapped_hands_changed,
        "mismatches": mismatches,
        "max_score_diff": float(max_score_diff),
        "sampler": cfg.sampler,
        "deals": deals,
        "checks": checks,
        "seed": seed,
    }
    assert mismatches == 0, f"hidden-hand leakage detected: {result}"
    assert max_score_diff == 0.0, f"hidden-hand leakage detected: {result}"
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--checks", type=int, default=8)
    parser.add_argument("--verify-invariance", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    default = Borel3SearchConfig()
    parser.add_argument("--depth", type=int, choices=DEPTHS, default=default.depth)
    parser.add_argument("--max-worlds", type=int, default=default.max_worlds)
    parser.add_argument("--top-actions", type=int, default=default.top_actions)
    parser.add_argument("--sampler", choices=("uniform", "conditional", "allocation_rank"),
                        default=default.sampler)
    parser.add_argument("--belief-floor", type=float, default=default.belief_floor)
    parser.add_argument("--rank-weight", type=float, default=default.rank_weight)
    parser.add_argument("--trigger", choices=("all", "unsure"), default=default.trigger)
    parser.add_argument("--confidence-threshold", type=float,
                        default=default.confidence_threshold)
    parser.add_argument("--kl-beta", type=float, default=default.kl_beta)
    parser.add_argument("--critic-batch-size", type=int, default=default.critic_batch_size)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.deals < 1:
        parser.error("--deals must be positive")
    torch.set_num_threads(args.threads)
    cfg = Borel3SearchConfig(
        depth=args.depth, max_worlds=args.max_worlds, top_actions=args.top_actions,
        sampler=args.sampler, belief_floor=args.belief_floor, rank_weight=args.rank_weight,
        trigger=args.trigger, confidence_threshold=args.confidence_threshold,
        kl_beta=args.kl_beta, critic_batch_size=args.critic_batch_size)
    bundle = load_borel3_search_bundle(args.checkpoint, device=args.device)
    from eval.borel3 import Borel3Policy

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "search_config": asdict(cfg),
        "deals": args.deals,
        "seed": args.seed,
    }
    if args.verify_invariance:
        report["invariance"] = verify_borel3_hidden_hand_invariance(
            bundle, cfg, deals=args.deals, checks=args.checks, seed=args.seed)
    hands = generate_deals(args.deals, args.seed)
    search = Borel3SearchPolicy(bundle, cfg)
    greedy = Borel3Policy(bundle.actor, cfg.depth)
    scores: list[DuplicateScore] = []
    for index, deal in enumerate(hands):
        scores.append(play_duplicate(deal, search, greedy, args.seed + index))
    report["deal_set_sha256"] = deal_set_sha256(hands)
    report["summary"] = summarize_duplicates(scores, args.seed)
    report["search_stats"] = {
        "calls": search.calls,
        "triggered": search.triggered,
        "overrides": search.overrides,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
