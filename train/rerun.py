"""Round continuations for self-play branches and offline replay.

Callers supply the four actors and public histories. File I/O, checkpoint
selection and the replay CLI live in eval.rerun.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import gd
import numpy as np

from train.history_events import PLAY, apply_and_observe, resolve_forced_passes
from train.public_history import PublicStream
from train.rollout_targets import team_return

if TYPE_CHECKING:
    from train.common.inputs import DecisionInputs

ROUND_END = int(gd.Phase.RoundEnd)
MAX_STEPS = 2000
MODES = ("sample", "greedy")
POINT_SCHEMA = "rerun-point-v1"


def inverse_cdf(probs: np.ndarray, uniform: float) -> int:
    """Candidate whose cumulative probability interval holds ``uniform``."""
    cumulative = np.cumsum(probs, dtype=np.float64)
    pick = int(np.searchsorted(cumulative, uniform * cumulative[-1], side="right"))
    return min(pick, len(probs) - 1)


class _Listener:
    def __init__(self, stream: PublicStream) -> None:
        self.stream = stream

    def observe(self, event) -> None:
        self.stream.append(event)


def branch_inputs(engine: gd.Engine, branches: Sequence[Any], device) -> tuple[DecisionInputs, list[int]]:
    """Encode each branch's public stream, acting seat and full ordered legal list."""
    import torch
    from train.common.inputs import DecisionInputs, StreamBatch

    obs, cand, offsets, seats, rounds = [], [], [0], [], []
    for b in branches:
        seat = int(b.state.to_move)
        actions = engine.legal_actions(b.state)
        seats.append(seat)
        rounds.append(int(b.state.round_index))
        obs.append(np.asarray(b.state.observation(seat), np.float32))
        cand.append(np.asarray([engine.encode_action(a, b.state, seat) for a in actions],
                               np.float32))
        offsets.append(offsets[-1] + len(actions))
    inputs = DecisionInputs(
        streams=StreamBatch.from_streams([b.stream for b in branches], device),
        match_index=torch.arange(len(branches), device=device),
        prefix=torch.as_tensor([b.stream.prefix for b in branches], device=device),
        obs=torch.as_tensor(np.stack(obs), device=device),
        seat=torch.as_tensor(seats, dtype=torch.long, device=device),
        cand=torch.as_tensor(np.concatenate(cand), device=device),
        offsets=torch.as_tensor(offsets, dtype=torch.long, device=device),
        round_index=torch.as_tensor(rounds, dtype=torch.long, device=device))
    return inputs, offsets


def advance_to_choice(engine: gd.Engine, state: gd.MatchState, stream: PublicStream) -> bool:
    """Resolve passes, fixed tribute and single plays. False leaves the round ready to close."""
    listeners = [_Listener(stream)]
    while True:
        resolve_forced_passes(engine, state, listeners)
        phase = int(state.phase)
        if phase == ROUND_END:
            return False
        actions = engine.legal_actions(state)
        if phase != PLAY:
            action = actions[engine.greedy(state)]
        elif len(actions) == 1:
            action = actions[0]
        else:
            return True
        apply_and_observe(engine, state, action, listeners)


def apply_choice(engine: gd.Engine, state: gd.MatchState, stream: PublicStream, choice: int) -> None:
    """Apply an index into the complete legal list without consuming a random draw."""
    actions = engine.legal_actions(state)
    if not 0 <= choice < len(actions):
        raise IndexError("forced candidate outside the legal list")
    apply_and_observe(engine, state, actions[choice], [_Listener(stream)])


@dataclass(frozen=True)
class SeatSpec:
    """One seat: the model key (``SeatRerunner.actors``) and its move rule."""
    model: str
    greedy: bool

    @property
    def mode(self) -> str:
        return "greedy" if self.greedy else "sample"


def seat_specs(models: Sequence[str], modes: Sequence[str]) -> tuple[SeatSpec, ...]:
    if len(models) != 4 or len(modes) != 4:
        raise ValueError("four seats need four models and four modes")
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"seat mode must be one of {MODES}")
    return tuple(SeatSpec(str(m), mode == "greedy") for m, mode in zip(models, modes))


def all_greedy(seats: Sequence[SeatSpec]) -> tuple[SeatSpec, ...]:
    return tuple(SeatSpec(s.model, True) for s in seats)


def copy_stream(stream: PublicStream) -> PublicStream:
    """An independent stream with the same events (no shared buffer)."""
    out = PublicStream(stream.match_id)
    tokens, rounds, phases = stream.arrays()
    if len(tokens):
        out.extend_tokens(np.array(tokens), np.array(rounds), np.array(phases))
    return out


def stream_record(stream: PublicStream) -> dict[str, np.ndarray]:
    tokens, rounds, phases = stream.arrays()
    return {"tokens": np.array(tokens), "rounds": np.array(rounds), "phases": np.array(phases),
            "match_id": int(stream.match_id)}


def stream_from_record(record: Mapping[str, Any]) -> PublicStream:
    out = PublicStream(int(record.get("match_id", -1)))
    if len(record["tokens"]):
        out.extend_tokens(record["tokens"], record["rounds"], record["phases"])
    return out


# ---- branches -------------------------------------------------------------------------

@dataclass
class RerunBranch:
    """One continuation of a match with its own draws.

    ``replay`` (uniforms) replaces ``rng`` to repeat another branch's draws.
    ``to_round_end`` stops at the end of the current round (every branch of a
    point); otherwise the match is played on, at most ``max_rounds`` rounds
    (0: until the match ends). ``point_rate`` keeps that share of the model
    decisions as start points (``record_points``).
    """
    state: gd.MatchState
    stream: PublicStream
    seats: tuple[SeatSpec, ...]
    rng: np.random.Generator | None = None
    replay: list[float] | None = None
    to_round_end: bool = True
    max_rounds: int = 0
    match_seed: int | None = None
    point_rng: random.Random | None = None
    point_rate: float = 0.0
    points: list[dict] = field(default_factory=list)
    draws: list[float] = field(default_factory=list)
    choices: list[int] = field(default_factory=list)
    result: list[int] | None = None
    rounds: list[dict] = field(default_factory=list)
    steps: int = 0
    done: bool = False

    def uniform(self) -> float:
        if self.replay is not None:
            if not self.replay:
                raise RuntimeError("replay ran out of draws: the rerun took a different path")
            value = self.replay.pop(0)
        else:
            value = float(self.rng.random())
        self.draws.append(value)
        return value


@dataclass
class _Table:
    probs: np.ndarray          # float64 candidate probabilities
    top: int                   # highest-scored candidate, first on ties


class SeatRerunner:
    """Actors keyed by model name, one engine, batched decisions per model.

    ``actors`` maps a model key to a ``HistoryActor``; ``identities`` (optional)
    records each key's identity (checkpoint path, model digest) in points.
    ``action_config`` is the lineage's action set (``HistoryPPOConfig.action_config``).
    ``prepare=False`` uses the actors as given (no device move, no mode switch;
    each runs on its own device): the trainer's branches (``train.history_branch``)
    share the live learner and the population's snapshots this way.
    """

    def __init__(self, actors: Mapping[str, Any], action_config=None, device: str = "cpu",
                 identities: Mapping[str, dict] | None = None, prepare: bool = True) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.actors = ({str(k): a.to(self.device).eval() for k, a in actors.items()} if prepare
                       else {str(k): a for k, a in actors.items()})
        self.identities = {k: dict((identities or {}).get(k, {"model": k})) for k in self.actors}
        self.engine = gd.Engine(gd.RuleConfig.house(),
                                action_config if action_config is not None else gd.ActionConfig.full())
        self.engine.auto_pass = False   # lone passes become public events (explicit_passes)
        self.forward_calls = 0
        # Optional observer ``hook(branch, table, choice)``, called before a model
        # decision is applied (eval.exploration_audit). It must not change the branch.
        self.decision_hook = None

    # -- model calls ------------------------------------------------------------

    def _forward(self, key: str, branches: list[RerunBranch]) -> list[_Table]:
        torch = self.torch
        from train.common.segments import segment_log_softmax

        actor = self.actors[key]
        inputs, offsets = branch_inputs(self.engine, branches, actor.bos.device)
        with torch.inference_mode():
            # candidate_log_probs, step by step, so the scores are kept for the greedy rule.
            rank_out = actor.rank_out()
            state = actor.decision_states(None, inputs, rank_out=rank_out)
            rows = inputs.rows
            logits = actor.candidate_logits(state, inputs.cand, inputs.offsets, rows=rows,
                                            obs=inputs.obs, rank_tokens=actor.rank_tokens(rank_out))
            log_probs = segment_log_softmax(logits, rows, inputs.decisions)
            log_probs = log_probs.float().cpu().numpy()
            scores = logits.float().cpu().numpy()
        self.forward_calls += 1
        if not np.isfinite(log_probs).all():
            raise ValueError("non-finite actor log-probabilities")
        probs = np.exp(log_probs.astype(np.float64))
        # HistoryActor.act(greedy=True): raw scores for these scorers, whose distinct
        # logits can be closer than one ULP of the log-probabilities; else log-probs.
        by_logit = actor.config.private_hidden or actor.config.candidate_router_rounds > 0
        rank = scores if by_logit else log_probs
        out = []
        for i in range(len(branches)):
            lo, hi = offsets[i], offsets[i + 1]
            out.append(_Table(probs[lo:hi], int(np.argmax(rank[lo:hi]))))
        return out

    def tables(self, branches: list[RerunBranch]) -> list[_Table]:
        """The pending decision of each branch, one actor call per model."""
        groups: dict[str, list[int]] = {}
        for i, b in enumerate(branches):
            groups.setdefault(b.seats[int(b.state.to_move)].model, []).append(i)
        out: list[_Table | None] = [None] * len(branches)
        for key in sorted(groups):
            idx = groups[key]
            for i, table in zip(idx, self._forward(key, [branches[i] for i in idx])):
                out[i] = table
        return out  # type: ignore[return-value]

    # -- playing ----------------------------------------------------------------

    def new_match(self, seed: int, seats: Sequence[SeatSpec], rng=None, **kwargs) -> RerunBranch:
        """A whole match from ``Engine.new_match(seed)`` (as ``VecEnv`` starts one)."""
        state = gd.MatchState()
        self.engine.new_match(state, int(seed))
        kwargs.setdefault("to_round_end", False)
        return RerunBranch(state, PublicStream(), tuple(seats), rng=rng, match_seed=int(seed),
                           **kwargs)

    def new_round(self, deal: gd.DealSpec, seats: Sequence[SeatSpec], rng=None,
                  **kwargs) -> RerunBranch:
        """One round from a deal (``eval.q_offline.make_deal``)."""
        state = gd.MatchState()
        self.engine.set_deal(state, deal)
        return RerunBranch(state, PublicStream(), tuple(seats), rng=rng, **kwargs)

    def branch(self, point: "RerunPoint", seats: Sequence[SeatSpec] | None = None,
               **kwargs) -> RerunBranch:
        """A fresh branch at ``point`` (its own state and stream copies)."""
        state = point.match_state()
        # The caller can override how a seat chooses, but the saved root
        # probabilities and action indices belong to these exact policies.
        for i, saved in enumerate(point.seats):
            identity = self.identities[saved["model"]]
            for key in ("model_digest", "policy_id", "wild_usage"):
                if key in saved and saved[key] != identity.get(key):
                    raise ValueError(f"point {point.key} seat {i}: {key} mismatch")
        # Older disk points only recorded the weights. Check the engine order
        # before interpreting their saved indices, too.
        if [a.as_tuple() for a in self.engine.legal_actions(state)] != point.candidates:
            raise ValueError(f"point {point.key}: legal candidates differ from the recording")
        return RerunBranch(state,
                           stream_from_record(point.stream),
                           tuple(seats) if seats is not None else point.seat_specs(),
                           match_seed=point.match_seed, **kwargs)

    def force(self, branch: RerunBranch, choice: int) -> None:
        """Apply candidate ``choice`` of the pending play decision without a draw."""
        apply_choice(self.engine, branch.state, branch.stream, choice)
        branch.choices.append(int(choice))
        branch.steps += 1

    def _advance(self, b: RerunBranch) -> bool:
        """Play everything that needs no model; True when a model decision waits."""
        while not advance_to_choice(self.engine, b.state, b.stream):
            result = self.engine.end_round(b.state)
            b.result = [int(x) for x in result.seat_return]
            b.rounds.append({"round_index": int(result.round_index),
                             "seat_return": list(b.result), "order": list(result.order),
                             "choices_end": len(b.choices), "draws_end": len(b.draws)})
            if (b.to_round_end or int(b.state.winner) >= 0
                    or (b.max_rounds and len(b.rounds) >= b.max_rounds)):
                b.done = True
                return False
            self.engine.begin_round(b.state)
        return True

    def run(self, branches: list[RerunBranch]) -> None:
        """Play every branch to its end, model decisions batched across branches."""
        active = list(branches)
        for _ in range(MAX_STEPS * 64):
            active = [b for b in active if not b.done and self._advance(b)]
            if not active:
                return
            for b, table in zip(active, self.tables(active)):
                seat = int(b.state.to_move)
                point = None
                if b.point_rate and b.point_rng.random() < b.point_rate:
                    point = self._point(b, table)
                if b.seats[seat].greedy:
                    choice = table.top
                else:
                    choice = inverse_cdf(table.probs, b.uniform())
                if point is not None:
                    point["chosen"] = int(choice)
                    b.points.append(point)
                if self.decision_hook is not None:
                    self.decision_hook(b, table, int(choice))
                self.force(b, choice)
        raise RuntimeError("a branch did not end")

    def _point(self, b: RerunBranch, table: _Table) -> dict:
        state = b.state
        actions = self.engine.legal_actions(state)
        return {"state": state.serialize(), "stream": stream_record(b.stream),
                "seats": [{"model": s.model, "mode": s.mode, **self.identities.get(s.model, {})}
                          for s in b.seats],
                "match_seed": b.match_seed, "round_index": int(state.round_index),
                "round_in_branch": len(b.rounds), "decision_index": len(b.choices),
                "draw_index": len(b.draws), "seat": int(state.to_move),
                "candidates": [a.as_tuple() for a in actions],
                "probs": table.probs.copy(), "top": int(table.top)}

    # -- continuations ------------------------------------------------------------

    def expand(self, points: Sequence["RerunPoint"],
               candidates: Sequence[Sequence[int]] | None = None,
               max_candidates: int = 0) -> list[dict]:
        """Force each candidate once, then all seats greedy to the round end.

        ``candidates[i]`` lists point ``i``'s candidates (default
        ``point.default_candidates(max_candidates)``); duplicates are dropped and the
        highest-scored candidate is always included as the reference.
        """
        plans = []
        branches = []
        for i, point in enumerate(points):
            wanted = (list(candidates[i]) if candidates is not None
                      else point.default_candidates(max_candidates))
            picked = list(dict.fromkeys([point.top, *[int(c) for c in wanted]]))
            group = []
            for choice in picked:
                b = self.branch(point, all_greedy(point.seat_specs()))
                self.force(b, choice)
                group.append(b)
            plans.append((point, picked, group))
            branches.extend(group)
        self.run(branches)
        out = []
        for point, picked, group in plans:
            mover = point.seat
            returns = [team_return(b.result, mover) for b in group]
            reference = returns[picked.index(point.top)]
            out.append({"point": point.key, "seat": mover, "team": mover % 2,
                        "top": point.top, "chosen": point.chosen,
                        "greedy_candidates": picked,
                        "greedy_actions": [point.candidates[c] for c in picked],
                        "greedy_probs": [float(point.probs[c]) for c in picked],
                        "greedy_returns": returns,
                        "greedy_diff_vs_top": [r - reference for r in returns],
                        "greedy_steps": int(sum(b.steps for b in group))})
        return out

    def resample(self, point: "RerunPoint", choice: int, reruns: int, seed: Sequence[int]
                 ) -> dict:
        """Force ``choice``, then ``reruns`` continuations with the recorded seat rules."""
        branches = [self.branch(point, rng=np.random.default_rng([*seed, i]))
                    for i in range(int(reruns))]
        for b in branches:
            self.force(b, int(choice))
        self.run(branches)
        returns = np.asarray([team_return(b.result, point.seat) for b in branches], np.float64)
        return {"point": point.key, "resample_choice": int(choice), "resample_reruns": int(reruns),
                "resample_returns": returns.tolist(), "resample_mean": float(returns.mean()),
                "resample_var": float(returns.var(ddof=1)) if len(returns) > 1 else 0.0,
                "resample_steps": int(sum(b.steps for b in branches))}


# ---- start points ----------------------------------------------------------------------

@dataclass
class RerunPoint:
    """A stored decision; see eval.rerun for the record format."""
    state: bytes
    stream: dict
    seats: list[dict]
    seat: int
    candidates: list
    probs: np.ndarray
    top: int
    chosen: int
    round_index: int
    decision_index: int
    match_seed: int | None = None
    match: int = 0
    round_in_branch: int = 0
    draw_index: int = 0
    later_draws: list[float] = field(default_factory=list)      # to the round end
    later_choices: list[int] = field(default_factory=list)     # to the round end, from this one
    round_result: list[int] | None = None
    schema: str = POINT_SCHEMA

    @property
    def key(self) -> str:
        return f"{self.match}:{self.round_index}:{self.decision_index}"

    def seat_specs(self) -> tuple[SeatSpec, ...]:
        return seat_specs([s["model"] for s in self.seats], [s["mode"] for s in self.seats])

    def default_candidates(self, limit: int = 0) -> list[int]:
        """Highest-scored, the original choice, then by probability (``limit`` 0: all)."""
        order = [self.top, self.chosen,
                 *np.argsort(-np.asarray(self.probs), kind="stable").tolist()]
        picked = list(dict.fromkeys(int(c) for c in order))
        return picked[:limit] if limit else picked

    def match_state(self) -> gd.MatchState:
        return gd.MatchState.deserialize(self.state)

    def to_record(self) -> dict:
        record = dict(self.__dict__)
        record["probs"] = np.asarray(self.probs, np.float64)
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "RerunPoint":
        if record.get("schema") != POINT_SCHEMA:
            raise ValueError(f"not a {POINT_SCHEMA} record")
        return cls(**dict(record))


def points_of(branch: RerunBranch, match: int = 0) -> list[RerunPoint]:
    """``branch``'s recorded decisions as start points, with the original's later
    draws and choices up to the end of each point's round."""
    out = []
    for p in branch.points:
        rnd = branch.rounds[p["round_in_branch"]] if p["round_in_branch"] < len(branch.rounds) else None
        end_c = rnd["choices_end"] if rnd else len(branch.choices)
        end_d = rnd["draws_end"] if rnd else len(branch.draws)
        out.append(RerunPoint(
            state=p["state"], stream=p["stream"], seats=p["seats"], seat=p["seat"],
            candidates=p["candidates"], probs=p["probs"], top=p["top"], chosen=p["chosen"],
            round_index=p["round_index"], decision_index=p["decision_index"],
            match_seed=p["match_seed"], match=match, round_in_branch=p["round_in_branch"],
            draw_index=p["draw_index"],
            later_draws=list(branch.draws[p["draw_index"]:end_d]),
            later_choices=list(branch.choices[p["decision_index"]:end_c]),
            round_result=list(rnd["seat_return"]) if rnd else None))
    return out
