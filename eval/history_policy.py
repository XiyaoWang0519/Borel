"""History-aware evaluation policy over the full public match prefix.

Evaluators deliver events and maintain match boundaries through
``eval.history_events``. Its public names remain re-exported here for callers
using the original evaluator interface. The policy reads only public events
plus the acting seat's private observation and legal candidates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

import gd
import numpy as np

from train.public_history import PublicStream
# Compatibility exports used by the scalar evaluator and archived callers.
from .history_events import (HistoryStreamStore, PublicEvent, apply_and_observe,  # noqa: F401
                             explicit_passes, history_listeners, needs_history,  # noqa: F401
                             resolve_forced_passes)  # noqa: F401

PLAY = int(gd.Phase.Play)
TRIBUTE_POLICIES = ("heuristic", "learned")
CARDS_LEFT_OFFSET = 4 + int(gd.ACT_DIM)   # train.public_history.public_token layout
ACTOR_FORMAT = "borel.actor.v1"


def read_policy_payload(path: Path) -> dict[str, Any]:
    """Keep training state off the accelerator. Actor files contain only tensors and data."""
    import torch
    from train.ckpt import load_checkpoint

    # A local migration can keep the old evaluation path as a relative symlink.
    target = path.resolve(strict=True) if path.is_symlink() else path
    if not (path.name.endswith(".actor.pt") or target.name.endswith(".actor.pt")):
        return load_checkpoint(target, "cpu")
    payload = torch.load(target, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("artifact") != ACTOR_FORMAT or payload.get("stage") != "history_ppo":
        raise ValueError("unsupported Borel actor format")
    return payload


def policy_identity(actor: Any, digest: str, tribute: str, sample: bool) -> str:
    """Weights alone miss non-parametric changes such as the activation slope."""
    from train.history_model import config_record
    from train.public_history import TOKEN_SCHEMA_VERSION

    # Use the checkpoint convention so future default-off options do not invalidate v1.
    record = dict(model=digest, config=config_record(actor.config), token_schema=TOKEN_SCHEMA_VERSION,
                  tribute=tribute, sample=sample)
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class HistoryPolicy:
    """A ``history_ppo`` actor behind the scalar ``Policy`` protocol.

    Tribute and back-tribute choices go to the engine's tribute heuristic
    by default: the declared exchange-only exception of the fixed
    experiment boundary (``docs/archive/STAGE_C_TODO.md``). With
    ``heuristic_tribute=False`` (a ``tribute_policy="learned"`` checkpoint,
    or the loader's override) the actor chooses them too; a forced exchange
    with one candidate takes it without a forward pass. Play decisions build a
    single-decision ``DecisionInputs`` whose prefix is the whole stream
    observed so far (full-prefix recomputation, the correctness reference of
    DESIGN.md 7.3). Greedy by default; ``sample=True`` draws from the
    actor's own softmax with a torch generator seeded from the loop's rng,
    so a fixed rng replays exactly.
    """

    needs_history = True

    def __init__(self, actor: Any, name: str = "history", device: str = "cpu",
                 sample: bool = False, heuristic_tribute: bool = True) -> None:
        import torch

        self.actor = actor.to(device).eval()
        self.name = name
        self.device = torch.device(device)
        self.sample = bool(sample)
        self.heuristic_tribute = bool(heuristic_tribute)
        self.action_mode = "canonical"
        self.stream = PublicStream()
        self.started = False
        self.matches_started = 0
        self.decisions = 0

    @property
    def tribute_policy(self) -> str:
        """Who chooses tribute and back-tribute: ``heuristic`` or ``learned``."""
        return "heuristic" if self.heuristic_tribute else "learned"

    # -- stream bookkeeping ---------------------------------------------------

    def start_match(self, match_id: int = -1) -> None:
        """Forget the previous match; the next events belong to a new one."""
        self.stream.reset(match_id)
        self.started = True
        self.matches_started += 1

    def observe(self, event: Any) -> None:
        """Append one public action (any object shaped like ``PublicEvent``)."""
        if not self.started:
            raise RuntimeError(f"{self.name}: observe() before start_match(); the evaluator "
                               "did not open a match for this history policy")
        self.stream.append(event)

    @property
    def events_seen(self) -> int:
        """Public actions delivered since ``start_match()``; the next decision's prefix."""
        return self.stream.prefix

    def verify_stream(self, state: gd.MatchState) -> None:
        """Cheap public consistency check between the stream and the state.

        The engine does not expose its step counter, so a missing event is
        detected through what is public: every seat that has played this
        round must hold exactly the count its last play-phase token reported.
        This catches a dropped play by any seat; the exact proof of the event
        source is the VecEnv parity test, not this check.
        """
        rounds, phases, tokens = self.stream.rounds, self.stream.phases, self.stream.tokens
        current = int(state.round_index)
        if len(rounds) and rounds[-1] > current:
            raise RuntimeError(f"{self.name}: stream holds round {rounds[-1]} tokens but the "
                               f"state is in round {current}; start_match() is missing")
        seen: set[int] = set()
        for i in range(len(tokens) - 1, -1, -1):
            if rounds[i] != current:
                break
            if phases[i] != PLAY:
                continue
            seat = int(tokens[i][:4].argmax())
            if seat in seen:
                continue
            seen.add(seat)
            recorded = int(tokens[i][CARDS_LEFT_OFFSET:].argmax())
            actual = len(state.hand(seat))
            if recorded != actual:
                raise RuntimeError(f"{self.name}: seat {seat} holds {actual} cards but its last "
                                   f"observed play left {recorded}; a public event was not "
                                   "delivered, or this state is not the match start_match() opened")
            if len(seen) == 4:
                break  # every earlier token belongs to a seat already checked

    # -- decisions ------------------------------------------------------------

    def decision_inputs(self, engine: gd.Engine, state: gd.MatchState,
                        actions: Sequence[gd.Action]):
        """``DecisionInputs`` for one decision over the full prefix of this stream."""
        import torch
        from train.history_model import DecisionInputs, StreamBatch

        seat = int(state.to_move)
        obs = np.asarray(state.observation(seat), dtype=np.float32)[None, :]
        cand = np.stack([engine.encode_action(a, state, seat) for a in actions])
        streams = StreamBatch.from_streams([self.stream], self.device)
        return DecisionInputs(
            streams=streams,
            match_index=torch.zeros(1, dtype=torch.long, device=self.device),
            prefix=torch.tensor([self.stream.prefix], dtype=torch.long, device=self.device),
            obs=torch.as_tensor(obs, device=self.device),
            seat=torch.tensor([seat], dtype=torch.long, device=self.device),
            cand=torch.as_tensor(cand, device=self.device),
            offsets=torch.tensor([0, len(actions)], dtype=torch.long, device=self.device),
            round_index=torch.tensor([int(state.round_index)], dtype=torch.long, device=self.device))

    def batch_inputs(self, streams: Sequence[Any], match_index: np.ndarray, seat: np.ndarray,
                     obs: np.ndarray, cand: np.ndarray, offsets: np.ndarray,
                     stream_batch: Any = None, round_index: np.ndarray | None = None):
        """``DecisionInputs`` for several decisions over the given per-slot streams.

        ``stream_batch`` replaces the uploaded streams when a KV cache already
        encoded them (its metadata carries the lengths only).
        """
        import torch
        from train.history_model import DecisionInputs, StreamBatch

        device = self.device
        prefix = np.asarray([streams[i].prefix for i in match_index], dtype=np.int64)
        return DecisionInputs(
            streams=(stream_batch if stream_batch is not None
                     else StreamBatch.from_streams(list(streams), device)),
            match_index=torch.as_tensor(np.asarray(match_index, dtype=np.int64), device=device),
            prefix=torch.as_tensor(prefix, device=device),
            obs=torch.as_tensor(np.ascontiguousarray(obs), device=device),
            seat=torch.as_tensor(np.asarray(seat, dtype=np.int64), device=device),
            cand=torch.as_tensor(np.ascontiguousarray(cand), device=device),
            offsets=torch.as_tensor(np.asarray(offsets, dtype=np.int64), device=device),
            round_index=(torch.as_tensor(np.asarray(round_index, dtype=np.int64), device=device)
                         if round_index is not None else None))

    def act(self, inputs: Any, generator: Any = None, encoded: Any = None) -> np.ndarray:
        """Choice per decision (local candidate index), greedy or sampled."""
        import torch

        with torch.inference_mode():
            choice, log_prob = self.actor.act(inputs, generator, greedy=not self.sample,
                                              encoded=encoded)
        if not torch.isfinite(log_prob).all():
            raise ValueError(f"{self.name}: policy must produce finite log-probabilities")
        return choice.cpu().numpy()

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        if not self.started:
            raise RuntimeError(f"{self.name}: select() before start_match(); the evaluator "
                               "did not open a match for this history policy")
        self.verify_stream(state)
        self.decisions += 1
        if int(state.phase) != PLAY:
            if self.heuristic_tribute:
                return engine.greedy(state)
            if len(actions) == 1:
                return 0
        generator = None
        if self.sample:
            import torch

            generator = torch.Generator(device=self.device)
            generator.manual_seed(rng.getrandbits(63))
        choice = self.act(self.decision_inputs(engine, state, actions), generator)
        return int(choice[0])


def load_history_policy(path: str | Path, device: str = "cpu", margin: float = 0.0,
                        sample: bool = False, temperature: float | None = None,
                        tribute_policy: str | None = None) -> HistoryPolicy:
    """``load_policy`` branch for ``stage == "history_ppo"`` checkpoints.

    ``tribute_policy`` overrides who chooses tribute and back-tribute: None
    keeps the checkpoint's ``config["tribute_policy"]`` (``heuristic`` when
    absent), ``"heuristic"`` forces the engine heuristic and ``"learned"``
    the actor, so one checkpoint can be compared with itself.
    """
    _validate_history_sampling(margin, temperature)
    validate_tribute_policy(tribute_policy)
    path = Path(path)
    return load_history_policy_payload(path, read_policy_payload(path), device,
                                       margin, sample, temperature,
                                       tribute_policy=tribute_policy)


def validate_tribute_policy(tribute_policy: str | None) -> None:
    """None (keep the checkpoint's setting) or one of ``TRIBUTE_POLICIES``."""
    if tribute_policy is not None and tribute_policy not in TRIBUTE_POLICIES:
        raise ValueError(f"tribute_policy must be one of {TRIBUTE_POLICIES}, "
                         f"got {tribute_policy!r}")


def _validate_history_sampling(margin: float, temperature: float | None) -> None:
    if margin:
        raise ValueError("a near-best margin is not supported for history policies")
    if temperature is not None:
        raise ValueError("history policies sample at their own temperature; use sample:<path>")


def load_history_policy_payload(path: str | Path, payload: dict[str, Any], device: str = "cpu",
                                margin: float = 0.0, sample: bool = False,
                                temperature: float | None = None,
                                tribute_policy: str | None = None) -> HistoryPolicy:
    """Adapt a loaded history checkpoint without opening its path again.

    ``tribute_policy`` is the override of ``load_history_policy``."""
    from train.ckpt import validate_checkpoint_payload
    from train.history_model import history_actor_from_payload

    from .policies import model_digest

    _validate_history_sampling(margin, temperature)
    validate_tribute_policy(tribute_policy)
    path = Path(path)
    if payload.get("artifact") != ACTOR_FORMAT:
        validate_checkpoint_payload(payload)
    actor = history_actor_from_payload(payload)
    digest = model_digest(payload["model"])
    trained = payload.get("config", {}).get("tribute_policy", "heuristic")
    if trained not in TRIBUTE_POLICIES:
        raise ValueError("unsupported checkpoint tribute policy marker")
    if (payload.get("artifact") == ACTOR_FORMAT
            and payload.get("policy_id") != policy_identity(actor, digest, trained, False)):
        raise ValueError("actor policy identity mismatch")
    if tribute_policy is None:
        tribute_policy = trained
    name = f"{path.name}@{digest[:16]}/history"
    if tribute_policy != "heuristic" or trained != "heuristic":
        # Name both arms of a same-checkpoint comparison apart.
        name += f"/tribute={tribute_policy}"
    if sample:
        name += "/sample"
    policy = HistoryPolicy(actor, name=name, device=device, sample=sample,
                           heuristic_tribute=tribute_policy == "heuristic")
    policy.checkpoint_id = digest
    policy.policy_id = policy_identity(actor, digest, tribute_policy, sample)
    policy.checkpoint_tribute_policy = trained
    policy.training_seed = payload.get("seed")
    policy.stage = payload["stage"]
    policy.base_checkpoint_id = None
    policy.base_training_seed = None
    policy.collection_seed = None
    return policy
