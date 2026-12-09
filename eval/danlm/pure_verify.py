"""Decision-for-decision check of ``eval.danlm.pure`` against DanLM's compiled agent.

macOS only (DanLM's binaries). Every round runs in ``eval.danlm.arena``'s
lockstep harness with the COMPILED DanLM v1 agent in all four seats: DanLM's
engine referees, ours mirrors, and the pure player hears every mirrored action
through the history protocol. At every decision of the compiled agent (play,
tribute give, tribute back) the pure player decides on our engine's state
first; then the compiled agent decides while its network call is recorded.
Compared per decision:

* ``tokens``: the token sequence, exactly;
* ``hand``: the 54 card counts, exactly;
* ``legal``: the set of 80-dim play rows (DanLM's order is not reproduced;
  Q values are row-independent, so only the set matters);
* ``q``: the largest difference over the common rows (the two networks compose
  the same weights differently, so not bit for bit);
* ``choice``: the chosen 80-dim play (tribute: the chosen card).

    PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python -m eval.danlm.pure_verify \\
        --deals 400 --seed 7 --tribute-fraction 0.75 --output .work/danlm-pure-verify.json

``--fixture FILE`` also records one clean round per tribute kind (the applied
actions and, at every decision, the compiled agent's tokens, legal rows, Q
values and choice) for ``tests/test_danlm_pure.py``, which replays them on any
platform.

A round is tagged ``after_declaration`` from the first time the compiled agent
declares a lone wild card at another rank (a DanLM-only play our engine plays
at the level rank): from then on the two engines' tricks differ, so the later
decisions of that round are counted separately, not dropped.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np

from eval.danlm.pure import DanLMPlayer, PureDanLM
from eval.v1t import encoder as enc
from eval.v1t.player import action_identity

SAMPLES = 20


class Recorder:
    """Stands in for the compiled agent's network; keeps the calls of one decision."""

    def __init__(self, model) -> None:
        self._model = model
        self.calls: list[tuple] = []

    def __call__(self, tokens, lengths, hand, legal, **kwargs):
        out = self._model(tokens, lengths, hand, legal, **kwargs)
        length = int(lengths[0])
        self.calls.append((tokens[0, :length].tolist(), int(kwargs["self_abs"][0]),
                           hand[0].numpy().copy(), legal[0].numpy().copy(),
                           out[0].detach().numpy().copy()))
        return out

    def __getattr__(self, name: str):
        return getattr(self._model, name)


class Verifier:
    def __init__(self, player: DanLMPlayer) -> None:
        self.player = player
        self.counts: Counter = Counter()
        self.samples: dict[str, list] = {}
        self.max_q_diff = 0.0
        self.round = None
        self.round_id = ""
        self.declared = False
        self.steps: list[dict] | None = None     # fixture capture of the current round

    def note(self, key: str, detail=None) -> None:
        self.counts[key] += 1
        if detail is not None:
            bucket = self.samples.setdefault(key, [])
            if len(bucket) < SAMPLES:
                bucket.append(f"{self.round_id}: {detail}")

    def compare(self, phase: str, mine, recorder: Recorder, chosen_theirs: np.ndarray) -> None:
        tag = f"{phase}/after_declaration" if self.declared else phase
        self.counts[f"decisions/{tag}"] += 1
        if len(recorder.calls) != 1:
            self.note(f"model_calls_not_one/{tag}", len(recorder.calls))
            return
        tokens, seat, hand, legal, q = recorder.calls[0]
        inputs_ok = True
        if tokens != mine.tokens or seat != mine.tokens[-1] - 1:
            inputs_ok = False
            first = next((i for i, (a, b) in enumerate(zip(tokens, mine.tokens)) if a != b),
                         min(len(tokens), len(mine.tokens)))
            self.note(f"tokens_mismatch/{tag}",
                      f"at {first} of {len(tokens)}/{len(mine.tokens)}: theirs "
                      f"{tokens[max(0, first - 6):first + 6]} ours {mine.tokens[max(0, first - 6):first + 6]}")
        if not np.array_equal(hand, mine.hand):
            inputs_ok = False
            self.note(f"hand_mismatch/{tag}", np.nonzero(hand != mine.hand)[0].tolist())
        theirs = {r.tobytes(): i for i, r in enumerate(legal)}
        ours = {r.tobytes(): i for i, r in enumerate(mine.legal)}
        only_t, only_o = theirs.keys() - ours.keys(), ours.keys() - theirs.keys()
        if only_t or only_o:
            self.note(f"legal_mismatch/{tag}", f"theirs_only {len(only_t)} ours_only {len(only_o)}")
        common = theirs.keys() & ours.keys()
        if inputs_ok and common:
            diff = float(max(abs(float(q[theirs[k]]) - float(mine.q[ours[k]])) for k in common))
            self.max_q_diff = max(self.max_q_diff, diff)
            if diff > 1e-4:
                self.note(f"q_differs/{tag}", f"max diff {diff:.3g}")
        if np.array_equal(chosen_theirs, mine.vector):
            self.counts[f"choice_equal/{tag}"] += 1
        else:
            margin = float(np.sort(q)[-1] - np.sort(q)[-2]) if len(q) > 1 else float("inf")
            self.note(f"choice_mismatch/{tag}",
                      f"theirs {np.nonzero(chosen_theirs)[0].tolist()} "
                      f"ours {np.nonzero(mine.vector)[0].tolist()} top-two margin {margin:.3g}")
        if mine.declared or (phase == "play" and self._is_declaration(chosen_theirs)):
            self.declared = True
            self.note("declared_wild_choice", np.nonzero(chosen_theirs)[0].tolist())
        if self.steps is not None:
            self.steps.append({"decision": {
                "phase": phase, "tokens": tokens, "legal": [sparse(row) for row in legal],
                "q": q.astype(float).tolist(), "chosen": sparse(chosen_theirs)}})

    def _is_declaration(self, vector: np.ndarray) -> bool:
        """A lone wild (or wild pair) whose rank bit is not the level rank."""
        level = self.player.round.level
        cards = np.nonzero(vector[:enc.DIM_CARDS])[0].tolist()
        rank = int(vector[enc.DIM_CARDS + 11:].argmax())
        return cards == [level] and rank != level        # DanLM heart = suit 0: card = rank

    def wrap(self, agent) -> None:
        recorder = Recorder(agent._model)
        agent._model = recorder
        select_play, give, back = agent.select_play, agent.select_tribute_give, agent.select_tribute_back

        def play(obs, rnd):
            mine = self.player.decide(self.round.state)
            recorder.calls.clear()
            index = select_play(obs, rnd)
            self.compare("play", mine, recorder, np.asarray(obs.legal_plays[index], np.float32))
            return index

        def tribute(fn, phase):
            def call(hand, legal, *args):
                mine = self.player.decide(self.round.state)
                if mine.legal_cards != sorted(int(c) for c in legal):
                    self.note(f"tribute_legal_mismatch/{phase}",
                              f"theirs {sorted(legal)} ours {mine.legal_cards}")
                recorder.calls.clear()
                card = int(fn(hand, legal, *args))
                self.compare(phase, mine, recorder, enc.single_play(card))
                return card
            return call

        agent.select_play = play
        agent.select_tribute_give = tribute(give, "give")
        agent.select_tribute_back = tribute(back, "back")


def sparse(vector: np.ndarray) -> list:
    nz = np.nonzero(vector)[0]
    return [nz.tolist(), vector[nz].astype(float).tolist()]


def run(deals: int, seed: int, tribute_fraction: float, fixture: bool = False) -> tuple[dict, list]:
    from eval.danlm import arena

    seats = arena.DanLMSeats()
    player = DanLMPlayer(PureDanLM(arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT))
    verifier = Verifier(player)
    for agent in seats.agents:
        verifier.wrap(agent)
    wanted = {"none", "single", "double", "anti"} if fixture else set()
    fixture_rounds: list[dict] = []

    def logged(apply_ours):
        # Actions are logged when applied, not when heard: the first choice of
        # a double exchange stays private until the phase settles, so a replay
        # must apply it before the second decision while the stream lacks it.
        def apply(action):
            if verifier.steps is not None:
                kind, cards, key = action_identity(action)
                verifier.steps.append({"action": [kind, list(cards), key]})
            apply_ours(action)
        return apply

    statuses: Counter = Counter()
    tributes: Counter = Counter()
    divergences: Counter = Counter()
    started = time.monotonic()
    for i, deal in enumerate(arena.generate_deals(deals, seed, tribute_fraction)):
        lockstep = arena.LockstepRound(deal, ("danlm",) * 4, player, seats, random.Random(seed + i),
                                       round_id=f"deal-{i}")
        lockstep.apply_ours = logged(lockstep.apply_ours)
        verifier.round, verifier.round_id, verifier.declared = lockstep, f"deal-{i}", False
        verifier.steps = [] if wanted else None
        before = sum(v for k, v in verifier.counts.items() if "mismatch" in k or "differs" in k)
        player.begin_round(deal, lockstep.state)
        record = lockstep.play()
        after = sum(v for k, v in verifier.counts.items() if "mismatch" in k or "differs" in k)
        if verifier.steps is not None and record.tribute in wanted and record.status == "ok" \
                and not verifier.declared and not record.divergences.counts and before == after:
            wanted.discard(record.tribute)
            fixture_rounds.append({"id": f"deal-{i}", "tribute": record.tribute,
                                   "deal": arena.deal_to_json(deal), "steps": verifier.steps})
        statuses[record.status] += 1
        tributes[record.tribute] += 1
        divergences.update(record.divergences.counts)
    counts = dict(sorted(verifier.counts.items()))
    decided = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith("decisions/")}
    equal = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith("choice_equal/")}
    report = {"deals": deals, "seed": seed, "tribute_fraction": tribute_fraction,
            "elapsed_seconds": time.monotonic() - started,
            "rounds": dict(statuses), "tribute_kinds": dict(tributes),
            "lockstep_divergences": dict(divergences),
            "decisions": decided, "choices_equal": equal,
            "decisions_total": sum(decided.values()), "choices_equal_total": sum(equal.values()),
            "max_abs_q_diff_common_rows": verifier.max_q_diff,
            "counts": counts, "samples": verifier.samples}
    return report, fixture_rounds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--deals", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tribute-fraction", type=float, default=0.75)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fixture", type=Path, default=None,
                        help="also write one round per tribute kind here (gzip JSON) for "
                             "tests/test_danlm_pure.py")
    args = parser.parse_args(argv)
    report, fixture = run(args.deals, args.seed, args.tribute_fraction, bool(args.fixture))
    if args.fixture:
        import gzip

        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        payload = {"weights": "DanLM_v1/dansformer_v1_best_eval.pt", "seed": args.seed,
                   "tribute_fraction": args.tribute_fraction, "rounds": fixture}
        with gzip.open(args.fixture, "wt") as stream:
            json.dump(payload, stream, separators=(",", ":"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    for key, items in report["samples"].items():
        print(key, items[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
