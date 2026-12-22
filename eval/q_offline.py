"""Offline check of Q-boosting against GAE on one history checkpoint.

Port of the October 2026 scripts (``critic_noise.py``, ``q_boost_offline.py``,
removed in 53f0030) to the current actor, critic and engine. Design and the
October result: docs/reports/vrpo-design-2026-10-04.md; the stage-0 plan that
reuses it: docs/reports/borel2-research-plan-2026-12-09.md.

Every seat plays the checkpoint. Per round a learner seat samples from the
actor's softmax, and each other seat is a greedy "snapshot" seat with
probability ``--greedy-probability`` (0 = pure sampled self-play, 0.5 = the
training seat rule with ``--snapshot-greedy``). Tribute and back-tribute use
the engine heuristic, as the checkpoints were trained.

A sampled choice is the inverse CDF of the candidate probabilities at one
uniform draw, and each branch owns its own draw stream. That makes a rerun
from a stored state a function of (state, public stream, forced action,
draws) only, which ``check`` verifies.

Subcommands:

    check     plumbing checks on a few deals (no fitting): reruns change only
              the later random draws, and returns have the right sign from
              both teams' view. Exits non-zero on a failed check.
    collect   play rounds and store every play decision (observation, hidden
              hands, all candidates, the policy's probabilities, the choice);
              ``--point-rate`` adds truth points: K reruns after the taken
              action (Q) and K from the state (V).
    fit       fit a candidate-scoring Q critic (train.q_critic, warm-started
              from the V critic) to four-seat Expected SARSA(lambda) targets.
    evaluate  compare GAE and Q-boosting advantages against the rerun truth.

    PYTHONPATH=python:oracle:. python -m eval.q_offline check --checkpoint CKPT \\
        --deals 4 --points-per-deal 3 --reruns 16 --output OUT.json
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any

import gd
import numpy as np

from eval.history_events import apply_and_observe, resolve_forced_passes
from train.history_rollout import compute_gae
from train.public_history import PublicStream
from train.q_boost import q_boost_advantages

PLAY = int(gd.Phase.Play)
ROUND_END = int(gd.Phase.RoundEnd)
ACT_DIM = int(gd.ACT_DIM)
OBS_DIM = int(gd.OBS_DIM)
SPLIT_SEED = {"check": 0, "train": 1_000_000, "val": 2_000_000, "test": 3_000_000}
MAX_STEPS = 2000


# ---- rules of the measurement ---------------------------------------------------------

def make_deal(rng: random.Random, tribute_fraction: float) -> gd.DealSpec:
    """One independent round; a share of them opens with tribute (random previous order)."""
    deck = [card for card in range(54) for _ in range(2)]
    rng.shuffle(deck)
    deal = gd.DealSpec()
    deal.hands = [sorted(deck[seat * 27:(seat + 1) * 27]) for seat in range(4)]
    deal.level = rng.randrange(13)
    deal.team_levels = [deal.level, deal.level]
    deal.owner = -1
    if rng.random() < tribute_fraction:
        order = list(range(4))
        rng.shuffle(order)
        deal.prev_order = order
    else:
        deal.leader = rng.randrange(4)
    return deal


def hidden_counts(state: gd.MatchState, seat: int) -> np.ndarray:
    """The critic's privileged input: per-card counts of seats seat+1..seat+3 (VecEnv order)."""
    out = np.zeros((3, 54), np.uint8)
    for rel in range(1, 4):
        for card in state.hand((seat + rel) % 4):
            out[rel - 1, card] += 1
    return out


def team_return(seat_return, seat: int) -> float:
    """Round return of ``seat``'s team, the trainer's reward (``finish_round``).

    Refuses a result that is not zero-sum between the teams, so a sign or seat
    mix-up surfaces here instead of in an estimate.
    """
    r = [float(x) for x in seat_return]
    if len(r) != 4 or r[0] != r[2] or r[1] != r[3] or r[0] != -r[1]:
        raise ValueError(f"round result is not zero-sum by team: {r}")
    return r[seat % 2]


def inverse_cdf(probs: np.ndarray, uniform: float) -> int:
    """Candidate whose cumulative probability interval holds ``uniform``."""
    cumulative = np.cumsum(probs, dtype=np.float64)
    pick = int(np.searchsorted(cumulative, uniform * cumulative[-1], side="right"))
    return min(pick, len(probs) - 1)


def unpack(rows: np.ndarray, dim: int) -> np.ndarray:
    """Binary features are stored bit-packed; rows already unpacked pass through."""
    return rows if rows.shape[1] == dim else np.unpackbits(rows, axis=1, count=dim)


# ---- branches -------------------------------------------------------------------------

class _Listener:
    def __init__(self, stream: PublicStream) -> None:
        self.stream = stream

    def observe(self, event) -> None:
        self.stream.append(event)


@dataclass
class Branch:
    """One continuation of a round with its own random draws.

    ``replay`` (uniforms) replaces ``rng`` for a rerun that must repeat another
    branch's draws. ``record`` keeps every decision's inputs.
    """
    state: gd.MatchState
    stream: PublicStream
    greedy: tuple[bool, bool, bool, bool]
    rng: np.random.Generator | None = None
    replay: list[float] | None = None
    record: bool = False
    rows: list[dict] = field(default_factory=list)
    choices: list[int] = field(default_factory=list)
    result: list[int] | None = None
    point_rng: random.Random | None = None
    point_rate: float = 0.0
    points: list[dict] = field(default_factory=list)

    def uniform(self) -> float:
        if self.replay is not None:
            if not self.replay:
                raise RuntimeError("replay ran out of draws: the rerun took a different path")
            return self.replay.pop(0)
        return float(self.rng.random())


class Rerunner:
    """The checkpoint's actor and critic plus the training engine configuration."""

    def __init__(self, checkpoint: str, device: str = "cpu", threads: int = 1) -> None:
        import torch
        from train.ckpt import load_checkpoint
        from train.history_config import HistoryPPOConfig
        from train.history_model import load_history_checkpoint_payload

        torch.set_num_threads(threads)
        payload = load_checkpoint(checkpoint, "cpu")
        actor, critic, payload = load_history_checkpoint_payload(payload, "cpu")
        if critic is None:
            raise ValueError("the checkpoint has no critic; a slim copy must keep it")
        config = HistoryPPOConfig.from_payload(payload["config"])
        if payload["config"].get("tribute_policy", "heuristic") not in (None, "heuristic"):
            raise ValueError("learned-tribute checkpoints are not supported here yet")
        self.torch = torch
        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.critic = critic.eval()
        self.engine = gd.Engine(gd.RuleConfig.house(), config.action_config())
        self.engine.auto_pass = False   # lone passes become public events (explicit_passes)
        self.checkpoint = checkpoint

    # -- model calls ------------------------------------------------------------

    def tables(self, branches: list[Branch]) -> list[np.ndarray]:
        """Candidate probabilities (float64) of each branch's pending decision, one batch."""
        torch = self.torch
        from train.history_model import DecisionInputs, StreamBatch

        engine = self.engine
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
        device = self.device
        inputs = DecisionInputs(
            streams=StreamBatch.from_streams([b.stream for b in branches], device),
            match_index=torch.arange(len(branches), device=device),
            prefix=torch.as_tensor([b.stream.prefix for b in branches], device=device),
            obs=torch.as_tensor(np.stack(obs), device=device),
            seat=torch.as_tensor(seats, dtype=torch.long, device=device),
            cand=torch.as_tensor(np.concatenate(cand), device=device),
            offsets=torch.as_tensor(offsets, dtype=torch.long, device=device),
            round_index=torch.as_tensor(rounds, dtype=torch.long, device=device))
        with torch.inference_mode():
            log_probs = self.actor.candidate_log_probs(inputs).float().cpu().numpy()
        if not np.isfinite(log_probs).all():
            raise ValueError("non-finite actor log-probabilities")
        probs = np.exp(log_probs.astype(np.float64))
        return [probs[offsets[i]:offsets[i + 1]] for i in range(len(branches))]

    def values(self, states: list[gd.MatchState], seats: list[int]) -> np.ndarray:
        """V critic from ``seats[i]``'s view of ``states[i]`` (all seats current weights)."""
        if self.critic.config.vrpo:
            raise ValueError("VRPO state values require the mover's candidates and probabilities")
        torch = self.torch
        obs = np.stack([np.asarray(s.observation(seat), np.float32) for s, seat in zip(states, seats)])
        hidden = np.stack([hidden_counts(s, seat).astype(np.float32).reshape(-1)
                           for s, seat in zip(states, seats)])
        with torch.inference_mode():
            return self.critic(torch.as_tensor(obs), torch.as_tensor(hidden)).double().numpy()

    # -- playing ----------------------------------------------------------------

    def new_round(self, deal: gd.DealSpec, greedy, rng, **kwargs) -> Branch:
        state = gd.MatchState()
        self.engine.set_deal(state, deal)
        return Branch(state, PublicStream(), tuple(greedy), rng=rng, **kwargs)

    def branch(self, state_bytes: bytes, stream: PublicStream, greedy, **kwargs) -> Branch:
        return Branch(gd.MatchState.deserialize(state_bytes), copy.deepcopy(stream),
                      tuple(greedy), **kwargs)

    def force(self, branch: Branch, choice: int) -> None:
        """Apply candidate ``choice`` of the pending play decision without a draw."""
        actions = self.engine.legal_actions(branch.state)
        apply_and_observe(self.engine, branch.state, actions[choice], [_Listener(branch.stream)])
        branch.choices.append(int(choice))

    def _advance(self, b: Branch) -> bool:
        """Play everything that needs no model; True when a sampled/greedy decision waits."""
        listener = [_Listener(b.stream)]
        while True:
            resolve_forced_passes(self.engine, b.state, listener)
            phase = int(b.state.phase)
            if phase == ROUND_END:
                b.result = [int(x) for x in self.engine.end_round(b.state).seat_return]
                return False
            actions = self.engine.legal_actions(b.state)
            if phase != PLAY:
                apply_and_observe(self.engine, b.state, actions[self.engine.greedy(b.state)], listener)
                continue
            if len(actions) == 1:
                apply_and_observe(self.engine, b.state, actions[0], listener)
                continue
            return True

    def run(self, branches: list[Branch]) -> None:
        """Play every branch to the round end, model decisions batched across branches."""
        active = list(branches)
        for _ in range(MAX_STEPS):
            active = [b for b in active if b.result is None and self._advance(b)]
            if not active:
                return
            tables = self.tables(active)
            for b, probs in zip(active, tables):
                seat = int(b.state.to_move)
                uniform = None
                if b.greedy[seat]:
                    choice = int(np.argmax(probs))
                    followed = np.zeros_like(probs)
                    followed[choice] = 1.0
                else:
                    uniform = b.uniform()
                    choice = inverse_cdf(probs, uniform)
                    followed = probs
                if b.record:
                    self._record(b, seat, probs, followed, choice, uniform)
                actions = self.engine.legal_actions(b.state)
                apply_and_observe(self.engine, b.state, actions[choice], [_Listener(b.stream)])
                b.choices.append(choice)
        raise RuntimeError("a round did not end")

    def _record(self, b: Branch, seat: int, probs, followed, choice: int, uniform) -> None:
        state = b.state
        index = len(b.rows)
        actions = self.engine.legal_actions(state)
        row = {"seat": seat, "greedy": b.greedy[seat], "probs": probs.astype(np.float32),
               "followed": followed.astype(np.float32), "chosen": choice, "uniform": uniform,
               "cards_left": len(state.hand(seat)),
               "obs": np.asarray(state.observation(seat), np.uint8),
               "hidden": hidden_counts(state, seat).reshape(-1),
               "cand": np.asarray([self.engine.encode_action(a, state, seat) for a in actions],
                                  np.uint8)}
        b.rows.append(row)
        if b.point_rate and b.point_rng.random() < b.point_rate:
            b.points.append({"index": index, "state": state.serialize(),
                             "stream": copy.deepcopy(b.stream)})


def round_greedy(rng: random.Random, probability: float) -> tuple[bool, ...]:
    """Training seat rule: one learner seat samples; each other seat is greedy w.p. ``probability``."""
    learner = rng.randrange(4)
    return tuple(seat != learner and rng.random() < probability for seat in range(4))


# ---- truth by reruns ------------------------------------------------------------------

def truth_reruns(runner: Rerunner, point: dict, greedy, choice: int, k: int, seed: list[int]
                 ) -> dict:
    """K reruns forcing ``choice`` (Q) and K from the state (V), the mover's team's returns."""
    state = gd.MatchState.deserialize(point["state"])
    mover = int(state.to_move)
    branches = [runner.branch(point["state"], point["stream"], greedy,
                              rng=np.random.default_rng([*seed, i])) for i in range(2 * k)]
    for b in branches[:k]:
        runner.force(b, choice)
    runner.run(branches)
    returns = np.asarray([team_return(b.result, mover) for b in branches])
    q, v = returns[:k], returns[k:]
    return {"mean_q": float(q.mean()), "var_q": float(q.var(ddof=1)),
            "mean_v": float(v.mean()), "var_v": float(v.var(ddof=1)), "k": k,
            "results": [b.result for b in branches]}


# ---- check ----------------------------------------------------------------------------

def stream_equal(a: PublicStream, b: PublicStream) -> bool:
    ta, ra, pa = a.arrays()
    tb, rb, pb = b.arrays()
    return (a.prefix == b.prefix and np.array_equal(ta, tb) and np.array_equal(ra, rb)
            and np.array_equal(pa, pb))


def check(args: argparse.Namespace) -> int:
    """Plumbing checks; see the module docstring. Returns the process exit code."""
    runner = Rerunner(args.checkpoint, args.device, args.threads)
    rng = random.Random(args.seed)
    started = time.perf_counter()
    originals = []
    for d in range(args.deals):
        deal = make_deal(rng, args.tribute_fraction)
        greedy = round_greedy(rng, args.greedy_probability)
        originals.append((deal, runner.new_round(deal, greedy, np.random.default_rng([args.seed, d]),
                                                 record=True)))
    for _, b in originals:
        b.point_rng = random.Random(rng.random())
        b.point_rate = 1.0           # keep every decision's state; points are picked below
    runner.run([b for _, b in originals])
    failures: list[str] = []
    checks: dict[str, Any] = {"deals": args.deals}

    def fail(message: str) -> None:
        failures.append(message)
        print("FAIL", message, flush=True)

    # 0. a whole round replayed from the deal with the recorded draws is the same round
    same_round = 0
    for d, (deal, b) in enumerate(originals):
        draws = [row["uniform"] for row in b.rows if row["uniform"] is not None]
        again = runner.new_round(deal, b.greedy, None, replay=list(draws))
        runner.run([again])
        if again.choices == b.choices and again.result == b.result:
            same_round += 1
        else:
            fail(f"deal {d}: replaying the recorded draws from the deal gave another round")
    checks["round_replays_identical"] = f"{same_round}/{args.deals}"

    sign_rows = []
    point_rows = []
    for d, (deal, b) in enumerate(originals):
        mover_points = [p for p in b.points
                        if not b.rows[p["index"]]["greedy"] and len(b.rows[p["index"]]["probs"]) > 1]
        chosen = rng.sample(mover_points, min(args.points_per_deal, len(mover_points)))
        for p in sorted(chosen, key=lambda p: p["index"]):
            t = p["index"]
            row = b.rows[t]
            root = gd.MatchState.deserialize(p["state"])
            mover = int(root.to_move)
            k = args.reruns
            # (a) K sampled reruns after the recorded action, own draw stream each
            branches = [runner.branch(p["state"], p["stream"], b.greedy,
                                      rng=np.random.default_rng([args.seed, d, t, i]))
                        for i in range(k)]
            # (b) the recorded draws after this decision: must repeat the original round
            later = [r["uniform"] for r in b.rows[t + 1:] if r["uniform"] is not None]
            replay = runner.branch(p["state"], p["stream"], b.greedy, replay=list(later))
            # (c) all seats greedy, twice: must be identical (no randomness left anywhere)
            all_greedy = [runner.branch(p["state"], p["stream"], (True,) * 4) for _ in range(2)]
            group = branches + [replay] + all_greedy
            for g in group:
                if g.state.serialize() != p["state"]:
                    fail(f"deal {d} point {t}: a branch starts from another state")
                if any(list(g.state.hand(s)) != list(root.hand(s)) for s in range(4)):
                    fail(f"deal {d} point {t}: a branch starts with other hands")
                if not stream_equal(g.stream, p["stream"]):
                    fail(f"deal {d} point {t}: a branch starts from another public history")
            tables = runner.tables(group)
            root_drift = max(float(np.abs(tab - row["probs"]).max()) for tab in tables)
            for g in branches + [replay]:
                runner.force(g, row["chosen"])
            runner.run(group)
            replay_ok = replay.choices[1:] == b.choices[t + 1:] and replay.result == b.result
            if not replay_ok:
                fail(f"deal {d} point {t}: the recorded draws did not repeat the original round")
            greedy_ok = (all_greedy[0].choices == all_greedy[1].choices
                         and all_greedy[0].result == all_greedy[1].result)
            if not greedy_ok:
                fail(f"deal {d} point {t}: two all-greedy reruns differ")
            paths = {tuple(g.choices) for g in branches}
            ours = np.asarray([team_return(g.result, mover) for g in branches])
            theirs = np.asarray([team_return(g.result, mover + 1) for g in branches])
            if not np.array_equal(ours, -theirs):
                fail(f"deal {d} point {t}: the two teams' returns are not opposite")
            point_rows.append({
                "deal": d, "decision": t, "seat": mover, "cards_left": row["cards_left"],
                "candidates": len(row["probs"]), "root_prob_max_abs_diff": root_drift,
                "replay_repeats_original": replay_ok, "greedy_reruns_identical": greedy_ok,
                "distinct_paths": len(paths), "reruns": k,
                "mean_return_mover": float(ours.mean()), "var_return_mover": float(ours.var(ddof=1)),
                "mean_return_opponent": float(theirs.mean())})
            print(json.dumps(point_rows[-1]), flush=True)
            if root_drift > args.prob_tolerance:
                fail(f"deal {d} point {t}: root probabilities drift {root_drift:.2e} between "
                     "the recorded single decision and the batched rerun")
            sign_rows.append((root, mover))
        # whole-round sign: each team's rows read their own return
        result = b.result
        seats = np.asarray([r["seat"] for r in b.rows])
        own = np.asarray([team_return(result, s) for s in seats])
        if not np.all(own[seats % 2 == 0] == result[0]) or not np.all(own[seats % 2 == 1] == result[1]):
            fail(f"deal {d}: rows do not read their own team's return")
        zero = np.zeros(len(seats))
        est = round_estimates({"seat": seats, "team_return": [result[0], result[1]]},
                              zero, zero, zero, lam=1.0)
        for name in ("mc", "gae_own", "gae_four", "qboost_own", "qboost_four"):
            if not np.allclose(est[name], own):
                fail(f"deal {d}: with zero critics and lambda 1, {name} is not the own team's return")

    # critic sign: the same state valued from the mover's and from the next seat's view
    if sign_rows and runner.critic.config.vrpo:
        # Only the mover has an action distribution at this decision.
        checks["critic_views"] = {"skipped": "VRPO has no off-turn candidate distribution"}
        if not args.no_critic_sign:
            fail("VRPO cannot check off-turn critic signs; use --no-critic-sign for replay checks")
    elif sign_rows:
        states = [s for s, _ in sign_rows]
        v_mover = runner.values(states, [m for _, m in sign_rows])
        v_next = runner.values(states, [(m + 1) % 4 for _, m in sign_rows])
        v_partner = runner.values(states, [(m + 2) % 4 for _, m in sign_rows])
        checks["critic_views"] = {
            "points": len(states),
            "mover_mean": float(v_mover.mean()), "next_seat_mean": float(v_next.mean()),
            "mover_plus_next_rms": float(np.sqrt(np.mean((v_mover + v_next) ** 2))),
            "mover_minus_next_rms": float(np.sqrt(np.mean((v_mover - v_next) ** 2))),
            "corr_mover_next": float(np.corrcoef(v_mover, v_next)[0, 1]) if len(states) > 2 else None,
            "corr_mover_partner": float(np.corrcoef(v_mover, v_partner)[0, 1]) if len(states) > 2 else None,
            "corr_mover_rerun_mean": (float(np.corrcoef(v_mover, [r["mean_return_mover"]
                                                                    for r in point_rows])[0, 1])
                                      if len(states) > 2 else None)}
        cv = checks["critic_views"]
        if len(states) > 2 and not args.no_critic_sign:
            if not cv["corr_mover_next"] < 0 < cv["corr_mover_partner"]:
                fail("critic: the next seat's value does not move against the mover's, "
                     "or the partner's does not move with it")
            if not cv["corr_mover_rerun_mean"] > 0:
                fail("critic: the mover's value does not move with the mover's rerun returns")
    checks["points"] = point_rows
    checks["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    checks["failures"] = failures
    report = {"checkpoint": args.checkpoint, "args": vars(args), "checks": checks}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    summary = {k: v for k, v in checks.items() if k != "points"}
    print(json.dumps(summary, indent=1))
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED", flush=True)
    return 0 if not failures else 1


# ---- collect --------------------------------------------------------------------------

_RUNNER: Rerunner | None = None


def _init(checkpoint: str, device: str, threads: int) -> None:
    global _RUNNER
    _RUNNER = Rerunner(checkpoint, device, threads)


def _play(job: dict) -> dict:
    runner = _RUNNER
    rng = random.Random(job["seed"])
    deal = make_deal(rng, job["tribute_fraction"])
    greedy = round_greedy(rng, job["greedy_probability"])
    b = runner.new_round(deal, greedy, np.random.default_rng(job["seed"]), record=True,
                         point_rng=random.Random(job["seed"] + 7), point_rate=job["point_rate"])
    runner.run([b])
    points = []
    for p in b.points:
        row = b.rows[p["index"]]
        if row["greedy"] or len(row["probs"]) < 2:
            continue
        found = truth_reruns(runner, p, greedy, row["chosen"], job["truth_rollouts"],
                             [job["seed"], p["index"]])
        found.pop("results")
        found["index"] = p["index"]
        points.append(found)
    rows = b.rows
    counts = np.asarray([len(r["probs"]) for r in rows], np.int32)
    return {"seat": np.asarray([r["seat"] for r in rows], np.int8),
            "greedy": np.asarray([r["greedy"] for r in rows], bool),
            "obs": np.packbits(np.stack([r["obs"] for r in rows]), axis=1),
            "hidden": np.stack([r["hidden"] for r in rows]),
            "counts": counts,
            "cand": np.packbits(np.concatenate([r["cand"] for r in rows]), axis=1),
            "probs": np.concatenate([r["followed"] for r in rows]),
            "actor_probs": np.concatenate([r["probs"] for r in rows]),
            "chosen": np.asarray([r["chosen"] for r in rows], np.int32),
            "cards_left": np.asarray([r["cards_left"] for r in rows], np.int16),
            "team_return": [team_return(b.result, 0), team_return(b.result, 1)],
            "greedy_seats": list(greedy), "points": points, "seed": job["seed"]}


def collect(args: argparse.Namespace) -> None:
    jobs = [{"seed": SPLIT_SEED[args.split] + args.seed_offset + i,
             "tribute_fraction": args.tribute_fraction, "greedy_probability": args.greedy_probability,
             "point_rate": args.point_rate, "truth_rollouts": args.truth_rollouts}
            for i in range(args.rounds)]
    started = time.perf_counter()
    rounds = []
    if args.workers <= 1:
        _init(args.checkpoint, args.device, args.threads)
        results = map(_play, jobs)
        pool = None
    else:
        pool = get_context("spawn").Pool(args.workers, _init, (args.checkpoint, args.device, args.threads))
        results = pool.imap(_play, jobs, chunksize=1)
    try:
        for i, round_ in enumerate(results, 1):
            rounds.append(round_)
            if i % 25 == 0 or i == len(jobs):
                print(json.dumps({"split": args.split, "rounds": i, "of": len(jobs),
                                  "decisions": int(sum(len(r["seat"]) for r in rounds)),
                                  "points": int(sum(len(r["points"]) for r in rounds)),
                                  "elapsed": round(time.perf_counter() - started, 1)}), flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as handle:
        pickle.dump({"checkpoint": args.checkpoint, "args": vars(args), "rounds": rounds}, handle,
                    protocol=pickle.HIGHEST_PROTOCOL)


# ---- estimators -----------------------------------------------------------------------

def round_estimates(round_: dict, q_chosen: np.ndarray, v_pi: np.ndarray, v_base: np.ndarray,
                    lam: float) -> dict[str, np.ndarray]:
    """Advantage estimates for every decision of one round, in the mover's own team's view.

    ``q_chosen``: Q of the taken candidate, ``v_pi``: policy expectation of Q,
    ``v_base``: the V critic's value of the state; all from the mover's view.
    Own-team chains use that team's rows only (the trainer's trajectory);
    four-seat chains use every row, the other team's values sign-flipped.
    """
    seat = np.asarray(round_["seat"], np.int64)
    n = len(seat)
    team_of = seat % 2
    out = {name: np.zeros(n) for name in ("mc", "gae_own", "gae_four", "qboost_own", "qboost_four")}
    for team in (0, 1):
        reward = float(round_["team_return"][team])
        mine = np.flatnonzero(team_of == team)
        if not len(mine):
            continue
        sign = np.where(team_of == team, 1.0, -1.0)
        last = np.zeros((1, len(mine)))
        last[0, -1] = reward
        dones = np.zeros((1, len(mine)), bool)
        dones[0, -1] = True
        gae, _ = compute_gae(v_base[mine][None], last, dones, 1.0, lam)
        out["gae_own"][mine] = gae[0]
        boost, _ = q_boost_advantages(q_chosen[mine][None], v_pi[mine][None], last, dones, 1.0, lam)
        out["qboost_own"][mine] = boost[0]
        out["mc"][mine] = reward - v_base[mine]
        full = np.zeros((1, n))
        full[0, -1] = reward
        done_full = np.zeros((1, n), bool)
        done_full[0, -1] = True
        gae4, _ = compute_gae((sign * v_base)[None], full, done_full, 1.0, lam)
        out["gae_four"][mine] = gae4[0][mine]
        boost4, _ = q_boost_advantages((sign * q_chosen)[None], (sign * v_pi)[None], full,
                                       done_full, 1.0, lam)
        out["qboost_four"][mine] = boost4[0][mine]
    return out


def four_seat_targets(round_: dict, q: np.ndarray, v_pi: np.ndarray, lam: float) -> np.ndarray:
    """Q-critic regression targets of every row, each in its mover's team's view."""
    seat = np.asarray(round_["seat"], np.int64)
    n = len(seat)
    targets = np.zeros(n, np.float32)
    for team in (0, 1):
        sign = np.where(seat % 2 == team, 1.0, -1.0)
        reward = np.zeros((1, n))
        reward[0, -1] = round_["team_return"][team]
        done = np.zeros((1, n), bool)
        done[0, -1] = True
        _, tgt = q_boost_advantages((sign * q)[None], (sign * v_pi)[None], reward, done, 1.0, lam)
        mine = seat % 2 == team
        targets[mine] = tgt[0][mine]
    return targets


# ---- fit and evaluate -----------------------------------------------------------------

def load_rounds(paths: list[str]) -> tuple[list[dict], str]:
    rounds, checkpoints = [], set()
    for path in paths:
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        rounds.extend(data["rounds"])
        checkpoints.add(data["checkpoint"])
    if len(checkpoints) != 1:
        raise ValueError(f"data from more than one checkpoint: {sorted(checkpoints)}")
    return rounds, checkpoints.pop()


def load_critic(checkpoint: str):
    from train.history_model import load_history_checkpoint

    _, critic, _ = load_history_checkpoint(checkpoint, "cpu")
    return critic.eval()


def forward_round(model, critic, round_: dict, torch, chunk: int = 4096):
    """Q of the taken candidate, ``sum pi Q`` and the V critic's value, per decision."""
    from train.q_critic import expected_value

    n = len(round_["seat"])
    starts = np.concatenate([[0], np.cumsum(round_["counts"])])
    q_chosen, v_pi, v_base = np.zeros(n), np.zeros(n), np.zeros(n)
    with torch.no_grad():
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            obs = torch.as_tensor(unpack(round_["obs"][begin:end], OBS_DIM))
            hidden = torch.as_tensor(round_["hidden"][begin:end])
            counts = torch.as_tensor(round_["counts"][begin:end].astype(np.int64))
            lo, hi = starts[begin], starts[end]
            cand = torch.as_tensor(unpack(round_["cand"][lo:hi], ACT_DIM))
            probs = torch.as_tensor(round_["probs"][lo:hi])
            q_flat = model.forward_all(obs, hidden, cand, counts)
            v_pi[begin:end] = expected_value(q_flat, probs.to(q_flat.dtype), counts).double().numpy()
            picks = torch.as_tensor(starts[begin:end] - lo + round_["chosen"][begin:end])
            q_chosen[begin:end] = q_flat[picks].double().numpy()
            if model is critic:
                v_base[begin:end] = v_pi[begin:end]
            elif critic.config.vrpo:
                base_q = critic.forward_all(obs, hidden, cand, counts)
                v_base[begin:end] = expected_value(base_q, probs.to(base_q.dtype), counts).double().numpy()
            else:
                v_base[begin:end] = critic(obs.float(), hidden.float()).double().numpy()
    return q_chosen, v_pi, v_base


def fit(args: argparse.Namespace) -> None:
    import torch
    from train.q_critic import QCritic

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train_rounds, checkpoint = load_rounds(args.train)
    val_rounds, val_checkpoint = load_rounds(args.val)
    if val_checkpoint != checkpoint:
        raise ValueError("train and validation data come from different checkpoints")
    critic = load_critic(checkpoint)
    model = QCritic(critic, ACT_DIM)
    sizes = [len(r["seat"]) for r in train_rounds]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    total = int(offsets[-1])
    print(json.dumps({"train_rounds": len(train_rounds), "train_decisions": total,
                      "val_rounds": len(val_rounds)}), flush=True)
    obs = np.concatenate([r["obs"] for r in train_rounds])
    hidden = torch.as_tensor(np.concatenate([r["hidden"] for r in train_rounds]))
    chosen_cand = []
    for r in train_rounds:
        starts = np.concatenate([[0], np.cumsum(r["counts"])])[:-1]
        chosen_cand.append(r["cand"][starts + r["chosen"]])
    chosen_cand = np.concatenate(chosen_cand)
    optimizer = torch.optim.Adam([
        {"params": model.tower.parameters(), "lr": args.lr * 0.3},
        {"params": list(model.head.parameters()) + list(model.project.parameters())
         + list(model.candidate.parameters()), "lr": args.lr}])
    history = []
    best = (float("inf"), copy.deepcopy(model.state_dict()), 0)

    def validation() -> dict:
        errors, base_errors, returns = [], [], []
        for r in val_rounds:
            q, _, vb = forward_round(model, critic, r, torch)
            ret = np.asarray([r["team_return"][int(s) % 2] for s in r["seat"]])
            errors.append((q - ret) ** 2)
            base_errors.append((vb - ret) ** 2)
            returns.append(ret)
        errors, base_errors, returns = map(np.concatenate, (errors, base_errors, returns))
        return {"q_mse": float(errors.mean()), "v_mse": float(base_errors.mean()),
                "return_var": float(returns.var())}

    for epoch in range(args.epochs + 1):
        started = time.perf_counter()
        train_loss = float("nan")
        if epoch:                 # epoch 0 is the untrained (== GAE) starting point
            targets = np.zeros(total, np.float32)
            for index, r in enumerate(train_rounds):
                q, vpi, _ = forward_round(model, critic, r, torch)
                targets[offsets[index]:offsets[index + 1]] = four_seat_targets(r, q, vpi, args.lam)
            target_t = torch.as_tensor(targets)
            model.train()
            order = torch.randperm(total)
            running = 0.0
            for begin in range(0, total, args.batch):
                idx = order[begin:begin + args.batch]
                rows = idx.numpy()
                pred = model.forward_chosen(torch.as_tensor(unpack(obs[rows], OBS_DIM)), hidden[idx],
                                            torch.as_tensor(unpack(chosen_cand[rows], ACT_DIM)))
                loss = ((pred - target_t[idx]) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                running += float(loss.detach()) * len(idx)
            model.eval()
            train_loss = running / total
        row = {"epoch": epoch, "train_loss": train_loss, **validation(),
               "seconds": round(time.perf_counter() - started, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["q_mse"] < best[0]:
            best = (row["q_mse"], copy.deepcopy(model.state_dict()), epoch)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best[1], "best_epoch": best[2], "history": history,
                "checkpoint": checkpoint, "args": vars(args)}, args.output)
    print(json.dumps({"best_epoch": best[2], "best_val_q_mse": best[0]}), flush=True)


ESTIMATORS = ("mc", "gae_own", "gae_four", "qboost_own", "qboost_four")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with exact tie handling, pure NumPy."""
    x = np.asarray(values, np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation of two 1-D arrays (nan if either is constant)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = _average_ranks(x), _average_ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def regression_slope(estimate: np.ndarray, truth: np.ndarray) -> float:
    """OLS slope of ``truth`` on ``estimate`` (1: calibrated; >1: shrunk; <1: over-spread)."""
    est = np.asarray(estimate, np.float64)
    tgt = np.asarray(truth, np.float64)
    if len(est) < 2:
        return float("nan")
    var = float(est.var(ddof=1))
    if var <= 1e-12:
        return float("nan")
    return float(np.cov(est, tgt)[0, 1] / var)


def predict_v_round(critic, round_: dict, torch, chunk: int = 4096) -> np.ndarray:
    """State values under the recorded policy, including the full VRPO candidate term."""
    from train.q_critic import expected_value

    n = len(round_["obs"])
    device = next(critic.parameters()).device
    if critic.config.vrpo:
        starts = np.concatenate(([0], np.cumsum(round_["counts"])))
    values = np.zeros(n, np.float64)
    with torch.no_grad():
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            obs = torch.as_tensor(unpack(round_["obs"][begin:end], OBS_DIM), device=device)
            hidden = torch.as_tensor(round_["hidden"][begin:end], device=device)
            if critic.config.vrpo:
                lo, hi = starts[begin], starts[end]
                cand = torch.as_tensor(unpack(round_["cand"][lo:hi], ACT_DIM), device=device)
                counts = torch.as_tensor(round_["counts"][begin:end], device=device, dtype=torch.long)
                q = critic.forward_all(obs, hidden, cand, counts)
                probs = torch.as_tensor(round_["probs"][lo:hi], device=device, dtype=q.dtype)
                pred = expected_value(q, probs, counts)
            else:
                pred = critic(obs.float(), hidden.float())
            values[begin:end] = pred.cpu().double().numpy()
    return values


def fit_v_critic(critic, train_rounds: list[dict], val_rounds: list[dict], *,
                 epochs: int, lr: float, batch: int, seed: int, torch) -> dict[str, Any]:
    """Fit a V critic to realized round returns; returns best state dict and history."""
    torch.manual_seed(seed)
    obs = np.concatenate([r["obs"] for r in train_rounds])
    hidden = torch.as_tensor(np.concatenate([r["hidden"] for r in train_rounds]))
    targets = np.concatenate([
        np.asarray([r["team_return"][int(s) % 2] for s in r["seat"]], np.float32)
        for r in train_rounds])
    target_t = torch.as_tensor(targets)
    total = len(targets)
    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    def val_mse() -> float:
        errs = []
        for r in val_rounds:
            pred = predict_v_round(critic, r, torch)
            ret = np.asarray([r["team_return"][int(s) % 2] for s in r["seat"]], np.float64)
            errs.append((pred - ret) ** 2)
        return float(np.concatenate(errs).mean()) if errs else float("nan")

    critic.eval()
    best = (val_mse(), copy.deepcopy(critic.state_dict()), 0)
    history = [{"epoch": 0, "train_loss": float("nan"), "val_mse": best[0]}]
    for epoch in range(1, epochs + 1):
        critic.train()
        order = torch.randperm(total)
        running = 0.0
        for begin in range(0, total, batch):
            idx = order[begin:begin + batch]
            rows = idx.numpy()
            pred = critic(torch.as_tensor(unpack(obs[rows], OBS_DIM)).float(), hidden[idx].float())
            loss = ((pred - target_t[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            optimizer.step()
            running += float(loss.detach()) * len(idx)
        critic.eval()
        vmse = val_mse()
        history.append({"epoch": epoch, "train_loss": running / max(total, 1), "val_mse": vmse})
        if vmse < best[0]:
            best = (vmse, copy.deepcopy(critic.state_dict()), epoch)
    critic.load_state_dict(best[1])
    critic.eval()
    return {"best_epoch": best[2], "best_val_mse": best[0], "history": history,
            "parameters": int(sum(p.numel() for p in critic.parameters()))}


def evaluate_critics(critics: dict[str, Any], test_rounds: list[dict], lambdas: list[float], *,
                     bootstrap: int, seed: int, torch) -> dict[str, Any]:
    """Compare several V critics and GAE lambdas on the same test rounds with rerun truth.

    Reports within-state sampling variance, debiased MSE, OLS regression slope of the
    rerun mean on the estimate, Pearson and Spearman rank correlations, with 95%
    bootstrap intervals resampled by whole round (deal).
    """
    round_rows: list[list[dict[str, Any]]] = []
    for r in test_rounds:
        if not r["points"]:
            continue
        preds = {name: predict_v_round(model, r, torch) for name, model in critics.items()}
        gae_by = {
            (name, lam): round_estimates(r, v, v, v, lam)
            for name, v in preds.items() for lam in lambdas
        }
        items = []
        for p in r["points"]:
            t = p["index"]
            entry: dict[str, Any] = {
                "mean_v": float(p["mean_v"]), "var_v": float(p["var_v"]),
                "mean_q": float(p["mean_q"]), "var_q": float(p["var_q"]),
                "k": int(p["k"]),
                "truth_adv": float(p["mean_q"] - p["mean_v"]),
                "truth_v_noise": float(p["var_v"] / p["k"]),
                "truth_adv_noise": float((p["var_q"] + p["var_v"]) / p["k"]),
            }
            for name, v in preds.items():
                entry[f"{name}:v"] = float(v[t])
                for lam in lambdas:
                    est = gae_by[(name, lam)]
                    entry[f"{name}:gae_own:{lam:g}"] = float(est["gae_own"][t])
                    entry[f"{name}:gae_four:{lam:g}"] = float(est["gae_four"][t])
            items.append(entry)
        if items:
            round_rows.append(items)
    if sum(len(x) for x in round_rows) < 3:
        raise SystemExit("fewer than three truth points in the test data")

    def summarize(selected_rounds: list[list[dict[str, Any]]]) -> dict[str, Any]:
        flat = [row for grp in selected_rounds for row in grp]
        col = lambda key: np.asarray([row[key] for row in flat], np.float64)
        mean_v, var_v, var_q = col("mean_v"), col("var_v"), col("var_q")
        v_noise = col("truth_v_noise")
        truth_adv, adv_noise = col("truth_adv"), col("truth_adv_noise")
        out: dict[str, Any] = {
            "rounds": len(selected_rounds), "points": len(flat),
            "within_state_var_v": float(var_v.mean()),
            "within_state_var_q": float(var_q.mean()),
            "truth_adv_rms": float(np.sqrt(max(((truth_adv ** 2) - adv_noise).mean(), 0.0))),
            "critics": {},
        }
        for name in critics:
            pred = col(f"{name}:v")
            v_mse_raw = float(np.mean((pred - mean_v) ** 2))
            v_mse = float(np.mean((pred - mean_v) ** 2 - v_noise))
            by_lam = {}
            for lam in lambdas:
                tag = f"{lam:g}"
                lam_block = {}
                for chain in ("gae_own", "gae_four"):
                    est = col(f"{name}:{chain}:{tag}")
                    lam_block[chain] = {
                        "mse": float(np.mean((est - truth_adv) ** 2 - adv_noise)),
                        "slope": regression_slope(est, truth_adv),
                        "pearson": (float(np.corrcoef(est, truth_adv)[0, 1])
                                    if len(est) >= 2 and est.std() > 0 and truth_adv.std() > 0
                                    else float("nan")),
                        "spearman": spearman_corr(est, truth_adv),
                    }
                by_lam[tag] = lam_block
            out["critics"][name] = {
                "v_mse_raw": v_mse_raw,
                "v_mse": v_mse,
                "v_rms": float(np.sqrt(max(v_mse, 0.0))),
                "v_slope": regression_slope(pred, mean_v),
                "v_pearson": (float(np.corrcoef(pred, mean_v)[0, 1])
                              if len(pred) >= 2 and pred.std() > 0 and mean_v.std() > 0
                              else float("nan")),
                "v_spearman": spearman_corr(pred, mean_v),
                "by_lambda": by_lam,
            }
        return out

    point = summarize(round_rows)
    rng = np.random.default_rng(seed)
    n_rounds = len(round_rows)
    boots = [summarize([round_rows[i] for i in rng.integers(0, n_rounds, n_rounds)])
             for _ in range(bootstrap)]

    def ci_of(fn) -> list[float]:
        if not boots:
            return [float("nan"), float("nan")]
        vals = [fn(b) for b in boots]
        return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]

    ci: dict[str, Any] = {
        "within_state_var_v": ci_of(lambda b: b["within_state_var_v"]),
        "within_state_var_q": ci_of(lambda b: b["within_state_var_q"]),
        "critics": {},
    }
    for name in critics:
        ci["critics"][name] = {
            metric: ci_of(lambda b, n=name, m=metric: b["critics"][n][m])
            for metric in ("v_mse", "v_slope", "v_pearson", "v_spearman")
        }
        ci["critics"][name]["by_lambda"] = {
            f"{lam:g}": {
                chain: {
                    metric: ci_of(lambda b, n=name, t=f"{lam:g}", c=chain, m=metric:
                                  b["critics"][n]["by_lambda"][t][c][m])
                    for metric in ("mse", "slope", "pearson", "spearman")
                }
                for chain in ("gae_own", "gae_four")
            }
            for lam in lambdas
        }
    return {"point": point, "ci95": ci, "lambdas": [float(x) for x in lambdas]}


def compare(args: argparse.Namespace) -> None:
    """Compare existing, fresh MLP, and 16-slot structured Critics across GAE lambdas."""
    from dataclasses import replace
    import torch
    from train.history_model import HistoryCritic, count_parameters

    torch.set_num_threads(args.threads)
    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    if not lambdas or any(not 0.0 <= lam <= 1.0 for lam in lambdas):
        raise ValueError("--lambdas must be a non-empty comma-separated list in [0, 1]")
    if args.train and not args.val:
        raise ValueError("compare --train requires a separate --val split for early stopping")
    test_rounds, checkpoint = load_rounds(args.test)
    checkpoint_critic = load_critic(checkpoint)
    critics: dict[str, Any] = {"checkpoint_v": checkpoint_critic}
    fit_info: dict[str, Any] = {
        "checkpoint_v": {"parameters": int(count_parameters(checkpoint_critic))}
    }
    if args.train:
        train_rounds, tr_ckpt = load_rounds(args.train)
        val_rounds, va_ckpt = load_rounds(args.val)
        if tr_ckpt != checkpoint or va_ckpt != checkpoint:
            raise ValueError("train, val and test data must come from the same checkpoint")
        # collect seeds identify deals even when a split is copied or resharded.
        train_seeds = {r["seed"] for r in train_rounds}
        val_seeds = {r["seed"] for r in val_rounds}
        test_seeds = {r["seed"] for r in test_rounds}
        if not val_seeds or train_seeds & val_seeds or test_seeds & (train_seeds | val_seeds):
            raise ValueError("train, val and test need disjoint deals and a nonempty validation set")
        fit_cfg = replace(checkpoint_critic.config, vrpo=False, critic_teaching=False)
        if not args.no_fit_mlp:
            mlp_cfg = replace(fit_cfg, critic_rank_layers=0)
            torch.manual_seed(args.seed)
            mlp_critic = HistoryCritic(mlp_cfg)
            fit_info["mlp_v"] = fit_v_critic(
                mlp_critic, train_rounds, val_rounds, epochs=args.epochs, lr=args.lr,
                batch=args.batch, seed=args.seed, torch=torch)
            critics["mlp_v"] = mlp_critic
        rank_cfg = replace(
            fit_cfg,
            critic_rank_layers=args.critic_rank_layers,
            critic_rank_width=args.critic_rank_width,
            critic_rank_heads=args.critic_rank_heads,
        )
        torch.manual_seed(args.seed + 1)
        rank_critic = HistoryCritic(rank_cfg)
        fit_info["rank_v"] = fit_v_critic(
            rank_critic, train_rounds, val_rounds, epochs=args.epochs, lr=args.lr,
            batch=args.batch, seed=args.seed + 1, torch=torch)
        critics["rank_v"] = rank_critic
    result = evaluate_critics(critics, test_rounds, lambdas, bootstrap=args.bootstrap,
                              seed=args.seed, torch=torch)
    report = {"args": vars(args), "checkpoint": checkpoint, "fit": fit_info, **result}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"fit": {k: {fk: fv for fk, fv in v.items() if fk != "history"}
                              for k, v in fit_info.items()},
                      "point": result["point"]}, indent=1))


def evaluate(args: argparse.Namespace) -> None:
    import torch
    from train.q_critic import QCritic

    torch.set_num_threads(args.threads)
    test_rounds, checkpoint = load_rounds(args.test)
    critic = load_critic(checkpoint)
    model = critic if critic.config.vrpo and not args.qcritic else QCritic(critic, ACT_DIM)
    saved = torch.load(args.qcritic, map_location="cpu") if args.qcritic else None
    if saved:
        if saved["checkpoint"] != checkpoint:
            raise ValueError("the Q critic was fitted on another checkpoint's data")
        model.load_state_dict(saved["model"])
    model.eval()
    rows = []
    for r in test_rounds:
        if not r["points"]:
            continue
        q, vpi, vb = forward_round(model, critic, r, torch)
        est = round_estimates(r, q, vpi, vb, args.lam)
        for p in r["points"]:
            t = p["index"]
            rows.append({"truth": p["mean_q"] - p["mean_v"],
                         "truth_noise": (p["var_q"] + p["var_v"]) / p["k"],
                         "truth_q_noise": p["var_q"] / p["k"], "truth_v_noise": p["var_v"] / p["k"],
                         "var_q": p["var_q"], "var_v": p["var_v"],
                         "q_err": q[t] - p["mean_q"], "vbase_err": vb[t] - p["mean_v"],
                         "vpi_err": vpi[t] - p["mean_v"], "cards_left": int(r["cards_left"][t]),
                         **{name: float(est[name][t]) for name in est}})
    if len(rows) < 3:
        raise SystemExit("fewer than three truth points in the test data")

    def column(key: str, idx: np.ndarray) -> np.ndarray:
        return np.asarray([rows[i][key] for i in idx])

    def stats(idx: np.ndarray) -> dict:
        truth, noise = column("truth", idx), column("truth_noise", idx)
        out = {"points": int(len(idx)),
               "within_state_var_v": float(column("var_v", idx).mean()),
               "within_state_var_q": float(column("var_q", idx).mean()),
               "truth_rms": float(np.sqrt(max((truth ** 2 - noise).mean(), 0)))}
        for name in ESTIMATORS:
            diff = column(name, idx) - truth
            out[f"{name}_mse"] = float((diff ** 2 - noise).mean())
            out[f"{name}_corr"] = float(np.corrcoef(column(name, idx), truth)[0, 1])
            out[f"{name}_spearman"] = spearman_corr(column(name, idx), truth)
            # slope of truth on the estimate: below 1 means the estimate is too spread,
            # above 1 that it is shrunk (the October Q critic gained mostly by shrinking)
            est = column(name, idx)
            out[f"{name}_slope"] = float(np.cov(est, truth)[0, 1] / max(est.var(ddof=1), 1e-12))
        for key, noise_key in (("q_err", "truth_q_noise"), ("vbase_err", "truth_v_noise"),
                               ("vpi_err", "truth_v_noise")):
            out[f"{key}_rms"] = float(np.sqrt(max((column(key, idx) ** 2
                                                   - column(noise_key, idx)).mean(), 0)))
        return out

    rng = np.random.default_rng(args.seed)
    everyone = np.arange(len(rows))
    point = stats(everyone)
    boots = [stats(rng.integers(0, len(rows), len(rows))) for _ in range(args.bootstrap)]
    ci = {key: [float(np.nanpercentile([b[key] for b in boots], 2.5)),
                float(np.nanpercentile([b[key] for b in boots], 97.5))]
          for key in point if key != "points"}
    corr_diff = {}
    for name in ESTIMATORS:
        diffs = [b[f"{name}_corr"] - b["gae_own_corr"] for b in boots]
        corr_diff[name] = {"point": point[f"{name}_corr"] - point["gae_own_corr"],
                           "ci95": [float(np.nanpercentile(diffs, 2.5)),
                                    float(np.nanpercentile(diffs, 97.5))]}
    cards = column("cards_left", everyone)
    strata = {}
    for label, low, high in (("19-27", 19, 27), ("11-18", 11, 18), ("1-10", 1, 10)):
        idx = np.flatnonzero((cards >= low) & (cards <= high))
        if len(idx) > 30:
            strata[label] = stats(idx)
    report = {"args": vars(args), "checkpoint": checkpoint, "trained_q": bool(saved),
              "point": point, "ci95": ci, "corr_minus_gae_own": corr_diff,
              "by_cards_left": strata, "rows": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"point": point, "corr_minus_gae_own": corr_diff}, indent=1))


# ---- CLI ------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def play_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--tribute-fraction", type=float, default=0.5)
        p.add_argument("--greedy-probability", type=float, default=0.0,
                       help="chance each non-learner seat plays greedily (training rule: 0.5)")
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=4)

    c = sub.add_parser("check")
    play_options(c)
    c.add_argument("--deals", type=int, default=4)
    c.add_argument("--points-per-deal", type=int, default=3)
    c.add_argument("--reruns", type=int, default=16)
    c.add_argument("--prob-tolerance", type=float, default=1e-4)
    c.add_argument("--no-critic-sign", action="store_true",
                   help="report the critic's views without failing on them (untrained critics)")
    c.add_argument("--seed", type=int, default=20261209)
    c.add_argument("--output")
    k = sub.add_parser("collect")
    play_options(k)
    k.add_argument("--split", choices=sorted(SPLIT_SEED), required=True)
    k.add_argument("--rounds", type=int, required=True)
    k.add_argument("--point-rate", type=float, default=0.0)
    k.add_argument("--truth-rollouts", type=int, default=48)
    k.add_argument("--seed-offset", type=int, default=0)
    k.add_argument("--workers", type=int, default=1)
    k.add_argument("--output", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", nargs="+", required=True)
    f.add_argument("--val", nargs="+", required=True)
    f.add_argument("--epochs", type=int, default=12)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--lam", type=float, default=0.95)
    f.add_argument("--batch", type=int, default=1024)
    f.add_argument("--threads", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--output", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--qcritic")
    e.add_argument("--test", nargs="+", required=True)
    e.add_argument("--lam", type=float, default=0.95)
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--bootstrap", type=int, default=500)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--output", required=True)
    m = sub.add_parser("compare")
    m.add_argument("--train", nargs="+", help="training rounds to fit fresh MLP and structured critics")
    m.add_argument("--val", nargs="+", help="independent early-stopping rounds (required with --train)")
    m.add_argument("--test", nargs="+", required=True, help="test rounds with rerun truth points")
    m.add_argument("--lambdas", default="0.5,0.8,0.9,0.95,1.0",
                   help="comma-separated GAE lambdas to evaluate on the same data")
    m.add_argument("--critic-rank-layers", type=int, default=4)
    m.add_argument("--critic-rank-width", type=int, default=256)
    m.add_argument("--critic-rank-heads", type=int, default=8)
    m.add_argument("--no-fit-mlp", action="store_true",
                   help="skip fitting a fresh flat MLP critic (compare checkpoint_v and rank_v only)")
    m.add_argument("--epochs", type=int, default=10)
    m.add_argument("--lr", type=float, default=3e-4)
    m.add_argument("--batch", type=int, default=1024)
    m.add_argument("--threads", type=int, default=8)
    m.add_argument("--bootstrap", type=int, default=500)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args)
    {"collect": collect, "fit": fit, "evaluate": evaluate, "compare": compare}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
