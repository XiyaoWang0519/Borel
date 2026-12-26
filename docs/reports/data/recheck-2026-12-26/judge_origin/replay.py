"""Face-level replication, run from a repository with Git history and gd.

PYTHONPATH=python:oracle:. OPENBLAS_NUM_THREADS=1 python replay.py --root .work
The old arm uses the October Python engine, public stream and NumPy policy
from the pinned commit. The current arms use gd directly for speed. Neither
retests JSON transport or torch parity. The optional --judge is the raw
balanced judge.run() report from ../botzone/compare.py before summarization.
The included judge_returns.json preserves only its seed, seats and returns.
The current canonical arm restores the old switches, not the old engine:
today's suit merging retains known faces and uses a revised flush mask.
The six arms are successive interventions on the same 120 deals. Their
differences are conditional on that order, not a decomposition of 600 games.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import types

import gd
import numpy as np

from eval.botzone import judge, pyengine
from eval.botzone.mirror import TokenStream
from eval.botzone.numpy_actor import NumpyHistoryActor
from train.history_events import apply_and_observe

MODES = ("full", "no_low", "minimal", "suit", "canonical", "both")
REV = "8bc9dfa3b0e5a6c75a5cff4430c9826daa8f8c5f"
SEED = 20261004


def archived_modules():
    pkg = types.ModuleType("october")
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    for name in ("protocol", "pyengine", "mirror", "numpy_actor"):
        path = f"{REV}:eval/botzone/{name}.py"
        code = subprocess.check_output(["git", "show", path])
        mod = types.ModuleType(f"october.{name}")
        mod.__package__ = pkg.__name__
        sys.modules[mod.__name__] = mod
        setattr(pkg, name, mod)
        exec(compile(code, path, "exec"), vars(mod))
    return pkg


old = archived_modules()
pe = old.pyengine


def greedy(s, actions):
    """8bc9dfa cpp/src/bots.cpp greedy_bot, tie broken in generator order."""
    p = s.to_move
    partner = (p + 2) % 4
    urgent = any(s.active(i) and sum(s.hands[i]) <= 2 for i in ((p + 1) % 4, (p + 3) % 4))
    out_size = sum(s.hands[p])
    held = not s.top.is_pass and s.holder == partner
    best, least = None, float("inf")
    for a in actions:
        if a.is_pass:
            continue
        out = a.size == out_size
        bomb = pe.is_bomb_class(a.type)
        if not out and (held or (bomb and not urgent)):
            continue
        cost = (1000000 * (bomb + (a.type == pe.JOKER_BOMB)) + a.wilds * 20000
                + a.key * 100 - a.size * 10 - out * 10000000)
        if cost < least:
            best, least = a, cost
    if best is None:
        assert actions[0].is_pass  # A leader can always play at least one single.
        return actions[0]
    return best


def deal(seed, i, balanced=False):
    rng = random.Random(seed)
    deck = list(range(108))
    rng.shuffle(deck)
    hands = [sorted(map(old.protocol.card_to_gd, deck[27 * p:27 * p + 27])) for p in range(4)]
    log = old.protocol.RoundLog()
    log.level = rng.randrange(13)
    log.tribute = i % 3 if balanced or i % 6 < 3 else (i // 2) % 3
    if log.tribute:
        log.first = rng.randrange(4)
        log.last = rng.choice([(log.first + 1) % 4, (log.first + 3) % 4])
    log.leader_hint = 0
    return log, hands


def replay(actor, i, seed):
    log, hands = deal(seed, i)
    s = old.mirror.make_state(log, hands)
    stream = old.mirror.TokenStream()
    built = old.mirror.Rebuilt(s, stream)
    decisions = multi = masked = 0
    while s.phase != pe.PHASE_ROUND_END:
        ours = (s.to_move % 2 == i % 2)
        actions = s.legal_actions(canonical=True)
        if s.phase != pe.PHASE_PLAY:
            if ours:
                a = actions[pe.tribute_choice(s, actions)]
            else:
                a = actions[-1 if s.phase == pe.PHASE_TRIBUTE else 0]
        else:
            decisions += 1
            if not ours:
                a = greedy(s, actions)
            elif len(actions) == 1:
                a = actions[0]
            else:
                multi += 1
                obs, cand = old.mirror.decision_arrays(built, actions)
                scores = actor.logits(*stream.arrays(), obs, s.to_move, cand)
                while True:
                    idx = int(scores.argmax())
                    a = actions[idx]
                    if a.is_pass or old.protocol.claim_faces(a.type_name, a.key, a.cards, s.level) is not None:
                        break
                    scores[idx] = -np.inf
                    masked += 1
                    assert np.isfinite(scores).any()
        old.mirror.apply_and_record(s, a, stream)
    score = (4 - s.order.index((s.order[0] + 2) % 4)) * (1 if s.order[0] % 2 == i % 2 else -1)
    return score, decisions, multi, int(s.anti_tribute), masked


def generator(mode):
    rules, actions = gd.RuleConfig.botzone(), gd.ActionConfig.full()
    rules.pure_wild_declarations = mode == "full"
    if mode in ("minimal", "suit", "canonical", "both"):
        actions.wild_usage = gd.WildUsage.Minimal
    if mode == "suit":
        actions.suit_dedup = True
    if mode in ("canonical", "both"):
        actions.prune_dominated_readings = actions.suit_dedup = True
    engine = gd.Engine(rules, actions)
    engine.auto_pass = False
    return engine


def simulate(actor, i, seed, mode):
    log, hands = deal(seed, i, balanced=True)
    state = gd.MatchState()
    engine = generator("full")
    mine = generator(mode)
    opponent = mine if mode == "both" else engine
    engine.set_deal(state, judge.make_deal(log, hands))
    stream = TokenStream()
    stream.observe = stream.append
    resisted = log.tribute > 0 and int(state.phase) == 3
    decisions = multi = low_wilds = 0
    while int(state.phase) in (1, 2, 3):
        seat, phase = int(state.to_move), int(state.phase)
        ours = seat % 2 == i % 2
        if phase != 3:
            choices = engine.legal_actions(state)
            if ours:
                move = choices[engine.greedy(state)]
            elif phase == 1:
                move = max((a for a in choices if a.cards[0] != pyengine.wild_id(log.level)),
                           key=lambda a: a.cards[0])
            else:
                move = min(choices, key=lambda a: a.cards[0])
        else:
            decisions += 1
            if not ours:
                move = opponent.legal_actions(state)[opponent.greedy(state)]
            else:
                choices = mine.legal_actions(state)
                if len(choices) == 1:
                    move = choices[0]
                else:
                    multi += 1
                    obs = judge.platform_observation(state, seat, tribute=log.tribute,
                                                     resist=resisted)
                    cand = np.stack([engine.encode_action(a, state, seat) for a in choices])
                    logits = actor.logits(*stream.arrays(), obs, seat, cand, state.round_index)
                    move = choices[int(logits.argmax())]
                if move.wilds and move.wilds == len(move.cards) and move.key != 12:
                    low_wilds += 1
        apply_and_observe(engine, state, move, [stream])
    result = engine.end_round(state)
    return int(result.seat_return[i % 2]), decisions, multi, int(resisted), low_wilds


def stats(rows):
    score = rows[:, 0]
    return dict(games=len(score), wins=int((score > 0).sum()), net_levels=int(score.sum()),
                plays=int(rows[:, 1].sum()), multi_candidate=int(rows[:, 2].sum()),
                resisted=int(rows[:, 3].sum()))


def paired(a, b, cells=6):
    """Difference a minus b at fixed seat and opening, bootstrap within each cell."""
    delta = np.stack([(a > 0).astype(int) - (b > 0), a - b], axis=1)
    rng = np.random.default_rng(20261226)
    draws = np.zeros((10000, 2))
    for k in range(cells):
        x = delta[k::cells]
        draws += x[rng.integers(len(x), size=(len(draws), len(x)))].sum(axis=1)
    ci = np.quantile(draws / len(delta), [.025, .975], axis=0)
    return dict(loss_to_win=int((delta[:, 0] > 0).sum()), win_to_loss=int((delta[:, 0] < 0).sum()),
                win_rate=float(delta[:, 0].mean()), win_rate_95=ci[:, 0].tolist(),
                levels=float(delta[:, 1].mean()), levels_95=ci[:, 1].tolist())


def summarize(root, historical, arms, raw=None):
    archive = []
    for name in ["u15094-greedy", "pyengine-u15094-greedy", "platformfmt"]:
        r = json.loads((root / f"botzone/judge-{name}-600.json").read_text())
        assert r["seed"] == SEED and r["seats"] == ["bot", "greedy"] * 2
        assert r["weights"] == ".work/botzone/u15094.npz" and not r["illegal"]
        archive.append(dict(games=r["games"], wins=r["team_a_round_wins"],
                            net_levels=round(600 * r["team_a_levels_per_round"]),
                            plays=r["counts"]["decisions"], multi_candidate=r["counts"]["agree_same"],
                            resisted=r["counts"]["resist"]))
    assert archive[0] == archive[1] == archive[2] == stats(historical)
    n = len(arms)
    assert n % 6 == 0
    scores = {k: arms[:, j, 0] for j, k in enumerate(MODES)}
    report = json.loads((raw or Path(__file__).with_name("judge_returns.json")).read_text())
    assert report["seed"] == SEED and report["seats"] == ["bot", "greedy"] * 2
    current = np.asarray(report["team_a_returns"])
    assert len(current) == 600 and np.array_equal(scores["full"], current[:n])
    unchanged = ~np.isin(np.arange(600) % 6, (3, 4))
    oct_scores = historical[unchanged, 0]
    dec_scores = current[unchanged]
    fixed = dict(games=len(oct_scores), historical_wins=int((oct_scores > 0).sum()),
                 current_wins=int((dec_scores > 0).sum()), historical_net=int(oct_scores.sum()),
                 current_net=int(dec_scores.sum()), historical_minus_current=paired(oct_scores, dec_scores, 4))
    return dict(seed=SEED, npz_sha256=hashlib.sha256((root / "botzone/u15094.npz").read_bytes()).hexdigest(),
                historical_source=REV, three_archives=archive[0], historical_replay=stats(historical),
                current_judge_sha256=hashlib.sha256(Path(judge.__file__).read_bytes()).hexdigest(),
                same_opening_and_seats=fixed, matched_raw_judge_returns=n,
                masked=int(historical[:, 4].sum()),
                balanced_prefix={k: stats(arms[:, j]) for j, k in enumerate(MODES)},
                low_declarations_by_actor=int(arms[:, 0, 4].sum()),
                low_declaration_games=int((arms[:, 0, 4] > 0).sum()),
                modes=["current Botzone", "actor: disable low pure-wild declarations",
                       "also restrict actor to minimal wild usage",
                       "also merge suits for actor", "also prune weaker readings for actor",
                       "also use the same restrictions for greedy"],
                method="paired percentile, 10000 draws within 6 schedule positions (4 for unchanged deals), seed 20261226",
                effects={f"{a}_minus_{b}": paired(scores[a], scores[b])
                         for a, b in list(zip(MODES[1:], MODES)) + [("suit", "full"), ("canonical", "full"), ("both", "full")]},
                current_score_sha256=hashlib.sha256(scores["full"].astype("i1").tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    parser.add_argument("--judge", type=Path)
    args = parser.parse_args()
    weights = args.root / "botzone/u15094.npz"
    old_actor = old.numpy_actor.NumpyHistoryActor.load(weights)
    actor = NumpyHistoryActor.load(weights)
    rng = random.Random(SEED)
    seeds = [rng.getrandbits(63) for _ in range(600)]
    historical = np.array([replay(old_actor, i, seed) for i, seed in enumerate(seeds)])
    arms = np.array([[simulate(actor, i, seed, k) for k in MODES]
                     for i, seed in enumerate(seeds[:120])])
    print(json.dumps(summarize(args.root, historical, arms, args.judge), indent=2))
