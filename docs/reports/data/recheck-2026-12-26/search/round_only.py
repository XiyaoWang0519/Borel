"""123 public-history pilot, single search at the first eligible third-round turn.

Run from repository root with --root PATH_TO_DOT_WORK. Only the engine and the
live adversary use the live adversary's hand. Style weights are a crude proxy
from public counts, calibrated on separate, balanced games. They are not the
historical observer's privileged posterior. No network is fitted.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import gd
import numpy as np
import torch
from eval.history_policy import HistoryPolicy, apply_and_observe
from eval.policies import load_policy
from infra.model_identity import model_digest
from train.history_inference import BatchedHistoryCache, ForkedHistoryCache

SEED = 17102200
CALIBRATION = 2026122603
WORLDS = 4
STYLES = {"pass": 1., "bomb": 2.}
SIGNS = (-1, 1)


def feature(action, axis: str) -> int:
    return int(action.is_pass if axis == "pass" else
               str(action.type) in {"Bomb", "StraightFlush", "JokerBomb"})


def draw(logp, legal, axis, sign, rng):
    if sign:
        logp = logp + sign * STYLES[axis] * np.array([feature(a, axis) for a in legal])
    cdf = np.cumsum(np.exp(logp - max(logp)))
    return min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), len(legal) - 1)


class View(HistoryPolicy):
    def __init__(self, actor, axis):
        super().__init__(actor)
        self.start_match()
        self.axis = axis
        self.counts = np.zeros(2, dtype=int)

    def observe(self, event):
        super().observe(event)
        # Count every opponent Play action, including forced passes. No legal-set filter.
        if event.seat % 2 and event.phase == int(gd.Phase.Play):
            self.counts[feature(event.action, self.axis)] += 1


def logits(view, engine, state, legal):
    inputs = view.decision_inputs(engine, state, legal)
    return view.actor.candidate_log_probs(inputs).double().numpy()


def prefix(actor, axis, sign, seed, deal):
    engine, state = gd.Engine(), gd.MatchState()
    engine.auto_pass = False
    engine.new_match(state, deal)
    live, worlds, first = np.random.SeedSequence([seed, deal]).spawn(3)
    rng, view = np.random.default_rng(first), View(actor, axis)
    for _ in range(2):
        while state.phase != gd.Phase.RoundEnd:
            legal = engine.legal_actions(state)
            if state.phase != gd.Phase.Play:
                pick = engine.greedy(state)
            elif len(legal) == 1:
                pick = 0
            else:
                pick = draw(logits(view, engine, state, legal), legal, axis,
                            sign if int(state.to_move) % 2 else 0, rng)
            apply_and_observe(engine, state, legal[pick], [view])
        engine.end_round(state)
        engine.begin_round(state)
    assert state.round_index == 2
    return state, view, live, worlds


def simulate(engine, root, view, legal, candidates, seeds):
    """Paired sampled worlds and per-seat random numbers under both styles."""
    worlds = [root.determinize_uniform(root.to_move, int(s)) for s in seeds]
    states, players, labels, draws = [], [], [], []
    for sign in SIGNS:
        for pick in candidates:
            for world, seed in zip(worlds, seeds):
                state = gd.MatchState.deserialize(world.serialize())
                player = copy.copy(view)
                player.stream = copy.deepcopy(view.stream)
                player.counts = view.counts.copy()
                apply_and_observe(engine, state, legal[pick], [player])
                states.append(state)
                players.append(player)
                labels.append(sign)
                draws.append([np.random.default_rng([int(seed), seat]) for seat in range(4)])
    streams = [v.stream for v in players]
    cache = BatchedHistoryCache(view.actor)
    cache.prefill([(0, 0)], [view.stream])
    branches = ForkedHistoryCache(cache, (0, 0), streams)
    results = np.zeros((len(states), 2))
    pending = list(range(len(states)))
    while pending:
        rows, sets, seats, obs, cand, offsets = [], [], [], [], [], [0]
        for i in pending:
            s = states[i]
            while s.phase == gd.Phase.Play:
                actions = engine.legal_actions(s)
                if len(actions) > 1:
                    break
                apply_and_observe(engine, s, actions[0], [players[i]])
            if s.phase == gd.Phase.RoundEnd:
                score = engine.end_round(s)
                results[i] = [score.winning_team == 0, score.seat_return[0]]
                continue
            seat = int(s.to_move)
            rows.append(i)
            sets.append(actions)
            seats.append(seat)
            obs.append(s.observation(seat))
            cand.extend(engine.encode_action(a, s, seat) for a in actions)
            offsets.append(len(cand))
        pending = rows
        if rows:
            meta, memory = branches.encode(rows)
            inputs = view.batch_inputs([streams[i] for i in rows], np.arange(len(rows)),
                                       np.array(seats), np.stack(obs), np.asarray(cand),
                                       np.array(offsets), stream_batch=meta,
                                       round_index=np.full(len(rows), 2))
            inputs.one_decision_per_stream = True
            logp = view.actor.candidate_log_probs(inputs, encoded=memory).double().numpy()
            for k, (i, seat, actions) in enumerate(zip(rows, seats, sets)):
                pick = draw(logp[offsets[k]:offsets[k+1]], actions, view.axis,
                            labels[i] if seat % 2 else 0, draws[i][seat])
                apply_and_observe(engine, states[i], actions[pick], [players[i]])
    return results.reshape(2, len(candidates), len(seeds), 2).mean(axis=2)


def search(engine, state, view, legal, logp, rates, worlds):
    # No true sign, opponent probabilities, other planner state or posterior-gap gate.
    evidence = np.log(rates) @ view.counts
    weights = np.exp(evidence - evidence.max())
    weights /= weights.sum()
    candidates = np.argsort(-logp, kind="stable")[:4]
    seeds = np.random.default_rng(worlds).integers(1, 2**63 - 1, size=WORLDS)
    q = simulate(engine, state, view, legal, candidates, seeds)
    values = np.tensordot(weights, q, axes=1)
    best = max(range(len(values)), key=lambda i: tuple(values[i]))
    selected = best if values[best, 0] >= values[0, 0] + .02 else 0
    return int(candidates[selected]), dict(tokens=view.events_seen, plus=round(float(weights[1]), 5),
                                           changed=bool(selected), candidates=len(candidates))


def target(start, full, live, worlds, sign, rates, reset):
    engine = gd.Engine()
    engine.auto_pass = False
    state = gd.MatchState.deserialize(start.serialize())
    adversary = copy.copy(full)
    adversary.stream = copy.deepcopy(full.stream)
    adversary.counts = full.counts.copy()
    player = View(full.actor, full.axis) if reset else adversary
    listeners = [adversary, player] if reset else [adversary]
    rng = np.random.default_rng(live)
    record, trace = None, []
    while state.phase != gd.Phase.RoundEnd:
        legal = engine.legal_actions(state)
        if state.phase != gd.Phase.Play:
            pick = engine.greedy(state)
        elif len(legal) == 1:
            pick = 0
        elif int(state.to_move) % 2:
            pick = draw(logits(adversary, engine, state, legal), legal, full.axis, sign, rng)
        else:
            if reset:
                assert np.all(player.stream.rounds == 2)
            logp = logits(player, engine, state, legal)
            if record is None and min(len(state.hand(i)) for i in range(4)) <= 10:
                pick, record = search(engine, state, player, legal, logp, rates, worlds)
            else:
                pick = int(logp.argmax())
        trace.append(int(pick))
        apply_and_observe(engine, state, legal[pick], listeners)
    score = engine.end_round(state)
    return dict(win=int(score.winning_team == 0), ret=int(score.seat_return[0]), root=record), trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=8)
    args = parser.parse_args()
    if args.matches < 2 or args.matches % 2:
        parser.error("--matches must be positive and even for balanced style signs")
    torch.set_num_threads(1)
    path = args.root / "lineage/main/u02623-172M.pt"
    actor = load_policy(str(path), device="cpu").actor.eval()
    print(json.dumps(dict(seed=SEED, calibration_seed=CALIBRATION, worlds=WORLDS,
                          styles=STYLES, actor=model_digest(actor.state_dict()),
                          checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())), flush=True)
    calibration = np.random.default_rng(CALIBRATION).integers(1, 2**63 - 1, size=4)
    matches = np.random.default_rng(SEED).integers(1, 2**63 - 1, size=args.matches)
    assert not set(calibration) & set(matches)
    with torch.inference_mode():
        rates = {}
        for axis in STYLES:
            counts = np.zeros((2, 2), int)
            for i, deal in enumerate(calibration):
                counts[i % 2] += prefix(actor, axis, SIGNS[i % 2], CALIBRATION, int(deal))[1].counts
            rates[axis] = (counts + 1) / (counts + 1).sum(axis=1, keepdims=True)
            print(json.dumps(dict(axis=axis, calibration_counts=counts.tolist())), flush=True)
        for i, deal in enumerate(matches):
            sign = SIGNS[i % 2]
            for axis in STYLES:
                start = prefix(actor, axis, sign, SEED, int(deal))
                full, a = target(*start, sign, rates[axis], False)
                current, b = target(*start, sign, rates[axis], True)
                print(json.dumps(dict(axis=axis, index=i, sign=sign, full=full,
                                      current=current, diverged=a != b)), flush=True)


if __name__ == "__main__":
    main()
