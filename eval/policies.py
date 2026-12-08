"""A small policy interface shared by the arena and scripted probes."""
from __future__ import annotations


from dataclasses import dataclass, fields
import math
from pathlib import Path
import random
from typing import Protocol, Sequence

import gd
import numpy as np

from infra.model_identity import model_digest


class Policy(Protocol):
    name: str

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        """Return an index in the supplied legal candidate list."""
        ...


@dataclass
class RandomPolicy:
    name: str = "random"

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        # Stage A uses the same tribute heuristic for every play policy.
        if state.phase != gd.Phase.Play:
            return engine.greedy(state)
        return rng.randrange(len(actions))


@dataclass
class GreedyPolicy:
    name: str = "greedy"

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        return engine.greedy(state)


class StyledPolicy:
    """The C++ style-parameterised heuristic bot at one fixed style vector.

    Tribute phases go to the shared tribute heuristic inside `styled_bot`.
    The per-decision seed comes from the caller's RNG, so a style with
    temperature above 0 is still reproducible under the arena seeds.
    """

    def __init__(self, style: Sequence[float], name: str = "styled") -> None:
        vector = np.asarray(style, dtype=np.float32).reshape(-1)
        if vector.shape != (int(gd.STYLE_DIM),) or not np.isfinite(vector).all():
            raise ValueError(f"style must be {int(gd.STYLE_DIM)} finite floats")
        self.style = vector
        self.name = name

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        return engine.styled(state, self.style, rng.getrandbits(64))


class ModelPolicy:
    """Greedy Q inference from public observation and the acting hand only.

    Ordinary DMC checkpoints retain heuristic tribute. Only explicit Stage A2
    artifacts deploy the learned tribute heads.
    """

    def __init__(self, model: object, name: str = "checkpoint", device: str = "cpu",
                 heuristic_tribute: bool = True, margin: float = 0.0) -> None:
        import torch

        if not math.isfinite(margin) or margin < 0:
            raise ValueError("sampling margin must be nonnegative and finite")
        self.model = model.to(device).eval()
        self.name = name
        self.device = torch.device(device)
        self.heuristic_tribute = heuristic_tribute
        self.margin = margin
        self.action_mode = "canonical"

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        import torch

        if self.heuristic_tribute and state.phase != gd.Phase.Play:
            return engine.greedy(state)
        seat = state.to_move
        obs = np.asarray(state.observation(seat), dtype=np.float32)[None, :]
        cand = np.stack([engine.encode_action(a, state, seat) for a in actions])
        with torch.inference_mode():
            scores = self.model.score_candidates(
                torch.as_tensor(obs, device=self.device),
                torch.as_tensor(cand, device=self.device),
                torch.tensor([0, len(actions)], device=self.device),
                torch.tensor([int(state.phase)], device=self.device),
            )
            if scores.shape != (len(actions),) or not torch.isfinite(scores).all():
                raise ValueError("policy must produce one finite score per legal action")
            if self.margin > 0:
                eligible = torch.nonzero(scores >= scores.max() - self.margin).flatten().tolist()
                return rng.choice(eligible)
            return int(scores.argmax().item())


class PrunedPolicy(ModelPolicy):
    """Stage B play: frozen-reference top-k pruning, then the policy logits.

    Greedy mode takes the best logit in the pruned set (at initialization that
    is the M1 argmax). Sampling mode draws from softmax(logits) with a torch
    Generator seeded from the arena rng, so a fixed rng replays exactly.
    """

    def __init__(self, stage_b: object, name: str = "stage-b", device: str = "cpu",
                 heuristic_tribute: bool = True, margin: float = 0.0,
                 sample: bool = False) -> None:
        if sample and margin:
            raise ValueError("sampling and a near-best margin are exclusive")
        super().__init__(stage_b.net, name=name, device=device,
                         heuristic_tribute=heuristic_tribute, margin=margin)
        self.stage_b = stage_b.to(device)
        self.stage_b.net.eval()
        self.sample = sample

    def select(self, engine: gd.Engine, state: gd.MatchState,
               actions: Sequence[gd.Action], rng: random.Random) -> int:
        import torch

        from train.policy import sample_segments, segment_log_softmax

        if self.heuristic_tribute and state.phase != gd.Phase.Play:
            return engine.greedy(state)
        seat = state.to_move
        code = int(state.phase)
        obs = torch.as_tensor(np.asarray(state.observation(seat), dtype=np.float32)[None, :],
                              device=self.device)
        cand = torch.as_tensor(np.stack([engine.encode_action(a, state, seat) for a in actions]),
                               device=self.device)
        offsets = torch.tensor([0, len(actions)], device=self.device)
        phase = torch.tensor([code], device=self.device)
        # Pruning keeps a set of at most top_k candidates whole, so most
        # decisions can skip the reference forward with identical results.
        whole = len(actions) <= self.stage_b.config.top_k
        with torch.inference_mode():
            if self.sample:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(rng.getrandbits(63))
                if not whole:
                    return int(self.stage_b.act(obs, cand, offsets, phase, generator=generator,
                                                phase_code=code).choice.item())
                logits = self.stage_b.logits(obs, cand, offsets, phase, code)
                if not torch.isfinite(logits).all():
                    raise ValueError("policy must produce finite logits")
                return int(sample_segments(segment_log_softmax(logits, offsets), offsets,
                                           generator).item())
            if whole:
                keep, pruned_offsets = torch.arange(len(actions), device=self.device), offsets
            else:
                generator = None
                if self.stage_b.config.candidate_extra:
                    generator = torch.Generator(device=self.device)
                    generator.manual_seed(rng.getrandbits(63))
                keep, pruned_offsets = self.stage_b.prune(obs, cand, offsets, phase, code,
                                                          generator=generator)
            logits = self.stage_b.logits(obs, cand[keep], pruned_offsets, phase, code)
            if not torch.isfinite(logits).all():
                raise ValueError("policy must produce finite logits")
            if self.margin > 0:
                eligible = keep[logits >= logits.max() - self.margin].tolist()
                return rng.choice(eligible)
            return int(keep[logits.argmax()].item())


def _parse_loop_prefix(spec: str) -> tuple[int | None, str]:
    if not spec.startswith("loop="):
        return None, spec
    head, sep, rest = spec.partition(":")
    try:
        steps = int(head.removeprefix("loop="))
    except ValueError:
        raise ValueError("loop depth must be a positive integer") from None
    if steps < 1:
        raise ValueError("loop depth must be a positive integer")
    if not sep or not rest:
        raise ValueError("loop policy requires a checkpoint path")
    return steps, rest


def _parse_checkpoint_spec(spec: str) -> tuple[str, bool, float | None, int | None]:
    loop_steps, spec = _parse_loop_prefix(spec)
    sample, temperature = False, None
    if spec.startswith("sample:") or spec.startswith("sample="):
        head, _, spec = spec.partition(":")
        sample = True
        if head != "sample":
            temperature = float(head.removeprefix("sample="))
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("sampling temperature must be positive and finite")
    inner_loop_steps, spec = _parse_loop_prefix(spec)
    if inner_loop_steps is not None:
        if loop_steps is not None:
            raise ValueError("loop depth may only be specified once")
        loop_steps = inner_loop_steps
    return spec, sample, temperature, loop_steps


def _parse_tribute_prefix(spec: str) -> tuple[str | None, str]:
    """``tribute=<heuristic|learned>:<rest>`` -> (value, rest); (None, spec) otherwise."""
    if not spec.startswith("tribute="):
        return None, spec
    head, sep, rest = spec.partition(":")
    value = head.removeprefix("tribute=")
    if value not in ("heuristic", "learned"):
        raise ValueError("tribute= must be heuristic or learned")
    if not sep or not rest:
        raise ValueError("tribute policy override requires a policy spec")
    return value, rest


def checkpoint_path_from_spec(spec: str) -> Path:
    """Return the checkpoint file path, without tribute, sampling or loop-depth prefixes."""
    _, spec = _parse_tribute_prefix(spec)
    path, _, _, _ = _parse_checkpoint_spec(spec)
    return Path(path)


def _resolve_tribute(trained: str, override: str | None) -> str:
    return trained if override is None else override


def load_policy(spec: str, device: str = "cpu", margin: float = 0.0,
                tribute_policy: str | None = None) -> Policy:
    """Load a policy from a spec string.

    - ``random`` / ``greedy``: the scripted baselines.
    - ``styled:<name>``: a styled heuristic bot; ``<name>`` is a key of
      ``train.styles.FIXED_STYLES``, for example ``styled:bomb-happy``.
    - ``<path>``: a checkpoint written by ``train.ckpt``. A Stage A/A2 (DMC)
      checkpoint plays greedy Q as before. A Stage B checkpoint (``stage ==
      "ppo"``, see ``train.policy``) plays the argmax policy logit over the
      frozen-reference top-k set, which at initialization is the M1 argmax.
    - ``sample:<path>`` / ``sample=<T>:<path>``: sample from softmax(logits)
      over the pruned set. A Stage B checkpoint uses its own temperature unless
      ``T`` overrides it; a DMC checkpoint needs ``T`` and prunes with itself,
      so it plays softmax(Q / T) over its own top-k plus pass.
    - a ``stage == "history_ppo"`` checkpoint (``train.history_model``) loads
      as an ``eval.history_policy.HistoryPolicy`` (greedy, or ``sample:`` at
      its own temperature). Its ``needs_history`` flag tells the round loops
      to feed it every public action; any other stage marker is rejected.
    - ``loop=<K>:<path>``: override the evaluation depth of a shared-round
      candidate-router history checkpoint. May be combined with ``sample:``
      in either order.
    - ``tribute=<heuristic|learned>:<spec>``: the ``tribute_policy`` override.

    ``tribute_policy`` chooses who makes tribute and back-tribute decisions
    of a checkpoint: None keeps the checkpoint's own marker, ``"heuristic"``
    forces the engine heuristic, ``"learned"`` forces the network. Scripted
    bots always use the heuristic and refuse ``"learned"``.
    """
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("sampling margin must be nonnegative and finite")
    prefix, spec = _parse_tribute_prefix(spec)
    if prefix is not None:
        if tribute_policy is not None and tribute_policy != prefix:
            raise ValueError("conflicting tribute policy overrides")
        tribute_policy = prefix
    if tribute_policy not in (None, "heuristic", "learned"):
        raise ValueError("tribute_policy must be heuristic, learned or None")
    if (spec in ("random", "greedy") or spec.startswith("styled:")) and tribute_policy == "learned":
        raise ValueError(f"{spec} has no learned tribute")
    if spec == "random":
        return RandomPolicy()
    if spec == "greedy":
        return GreedyPolicy()
    if spec.startswith("styled:"):
        from train.styles import fixed_style

        style_name = spec[len("styled:"):]
        return StyledPolicy(fixed_style(style_name), name=spec)
    if spec.startswith("search:") or spec.startswith("search@"):
        from .search import SearchConfig, SearchPolicy

        # search:<checkpoint>, or search@key=value,...:<checkpoint> with
        # SearchConfig fields, e.g. search@unseen_threshold=30:ckpt.pt.
        head, _, checkpoint_path = spec.partition(":")
        overrides = {}
        if head.startswith("search@"):
            types = {f.name: type(f.default) for f in fields(SearchConfig)}
            for item in head.removeprefix("search@").split(","):
                key, _, value = item.partition("=")
                if key not in types or not value:
                    raise ValueError(f"unknown search setting {item!r}")
                kind = types[key]
                if kind is str:
                    overrides[key] = value
                elif kind is bool and value.lower() in ("true", "false"):
                    overrides[key] = value.lower() == "true"
                else:
                    # Numbers keep the spelling rule existing specs rely on: a
                    # decimal point means float, otherwise int (so 30.0 stays a
                    # float threshold and 0/1 stay ints). Float fields also
                    # take scientific notation.
                    try:
                        overrides[key] = float(value) if "." in value else int(value)
                    except ValueError:
                        if kind is not float:
                            raise
                        overrides[key] = float(value)
                    if not math.isfinite(overrides[key]):
                        raise ValueError(f"search setting {item!r} must be finite")
        if not checkpoint_path:
            raise ValueError("search policy requires a checkpoint path")
        return SearchPolicy(load_policy(checkpoint_path, device, margin, tribute_policy),
                            SearchConfig(**overrides))
    from train.ckpt import load_checkpoint
    from train.model import GuandanModel, ModelConfig

    spec, sample, temperature, loop_steps = _parse_checkpoint_spec(spec)
    path = Path(spec)
    checkpoint = load_checkpoint(path, device=device)
    stage = checkpoint.get("stage", "dmc")
    if stage == "history_ppo":
        # A history Transformer player (train.history_model). It needs every
        # public action fed in order: see eval.history_policy and the
        # ``needs_history`` flag the round loops read.
        from .history_policy import load_history_policy_payload

        return load_history_policy_payload(path, checkpoint, device, margin, sample, temperature,
                                           loop_steps=loop_steps, tribute_policy=tribute_policy)
    if loop_steps is not None:
        raise ValueError("loop depth override requires a history_ppo checkpoint")
    trained = checkpoint.get("tribute_policy", "heuristic")
    if (stage, trained) not in (("dmc", "heuristic"), ("a2", "learned"),
                                ("ppo", "heuristic"), ("ppo", "learned")):
        raise ValueError("unsupported checkpoint stage/tribute policy marker")
    if stage == "ppo" or sample:
        return _load_pruned(path, checkpoint, device, margin, sample, temperature, tribute_policy)
    base_id = checkpoint.get("base_checkpoint_id")
    if stage == "a2" and (not isinstance(base_id, str) or len(base_id) != 64
                          or any(char not in "0123456789abcdef" for char in base_id)):
        raise ValueError("Stage A2 requires a valid base_checkpoint_id")
    action_mode = checkpoint.get("config", {}).get("action_mode", "canonical")
    if action_mode not in ("canonical", "full"):
        raise ValueError("unsupported checkpoint action_mode")
    model = GuandanModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    # latest.pt is overwritten during training. Identify the actual loaded
    # weights so historical Elo reports never conflate different checkpoints.
    # Hashing this payload also avoids racing an atomic replacement of path.
    digest = model_digest(checkpoint["model"])
    name = f"{path.name}@{digest[:16]}"
    chosen = _resolve_tribute(trained, tribute_policy)
    if chosen != "heuristic" or trained != "heuristic":
        name += f"/tribute={chosen}"
    if margin:
        name += f"/margin={margin:g}"
    policy = ModelPolicy(model, name=name, device=device, margin=margin,
                         heuristic_tribute=chosen == "heuristic")
    policy.checkpoint_id = digest
    policy.training_seed = checkpoint.get("config", {}).get("seed")
    policy.action_mode = action_mode
    policy.stage = stage
    policy.base_checkpoint_id = base_id
    policy.base_training_seed = checkpoint.get("base_training_seed")
    policy.collection_seed = checkpoint.get("tribute_fit", {}).get("dataset_provenance", {}).get("seed")
    return policy


def _load_pruned(path: Path, checkpoint: dict, device: str, margin: float,
                 sample: bool, temperature: float | None,
                 override: str | None = None) -> Policy:
    from dataclasses import replace

    from train.model import GuandanModel, ModelConfig
    from train.policy import PolicyConfig, StageBPolicy, policy_from_payload

    stage = checkpoint.get("stage", "dmc")
    tribute_policy = checkpoint.get("tribute_policy", "heuristic")
    if stage == "ppo":
        stage_b = policy_from_payload(checkpoint, device=device)
        if temperature is not None:
            stage_b.config = replace(stage_b.config, temperature=temperature)
    else:
        if temperature is None:
            raise ValueError("sampling a DMC checkpoint needs sample=<T>:<path>")
        model = GuandanModel(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model"])
        stage_b = StageBPolicy(model, model, PolicyConfig(temperature=temperature))
    digest = model_digest(checkpoint["model"])
    name = f"{path.name}@{digest[:16]}"
    if stage == "ppo":
        name += "/ppo"
    chosen = _resolve_tribute(tribute_policy, override)
    if chosen != "heuristic" or tribute_policy != "heuristic":
        name += f"/tribute={chosen}"
    if sample:
        name += f"/sample={stage_b.config.temperature:g}"
    if margin:
        name += f"/margin={margin:g}"
    policy = PrunedPolicy(stage_b, name=name, device=device, margin=margin, sample=sample,
                          heuristic_tribute=chosen == "heuristic")
    policy.checkpoint_id = digest
    policy.training_seed = checkpoint.get("config", {}).get("seed")
    policy.action_mode = checkpoint.get("config", {}).get("action_mode", "canonical")
    policy.stage = stage
    policy.base_checkpoint_id = (checkpoint.get("reference_checkpoint_id") if stage == "ppo"
                                 else checkpoint.get("base_checkpoint_id"))
    policy.base_training_seed = checkpoint.get("base_training_seed")
    policy.collection_seed = None
    return policy


def choose_action(policy: Policy, engine: gd.Engine, state: gd.MatchState,
                  rng: random.Random) -> gd.Action:
    actions = engine.legal_actions(state)
    if not actions:
        raise RuntimeError(f"no legal actions in phase {state.phase}")
    index = policy.select(engine, state, actions, rng)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"{policy.name}: action index must be an integer")
    if not 0 <= index < len(actions):
        raise ValueError(f"{policy.name}: action index {index} outside legal set")
    return actions[index]
