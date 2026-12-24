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
import json
from pathlib import Path
import time

import numpy as np

from eval.danlm.pure import DanLMPlayer, PureDanLM
from eval.danlm.verification import DecisionVerifier, SAMPLES as SAMPLES, sparse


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


class Verifier(DecisionVerifier):
    recorder_type = Recorder

    def check_call(self, phase: str, tag: str, mine, call: tuple, chosen_theirs: np.ndarray) -> None:
        tokens, seat, hand, legal, q = call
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


def run(deals: int, seed: int, tribute_fraction: float, fixture: bool = False) -> tuple[dict, list]:
    from eval.danlm import arena

    seats = arena.DanLMSeats()
    player = DanLMPlayer(PureDanLM(arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT))
    verifier = Verifier(player)
    for agent in seats.agents:
        verifier.wrap(agent)
    started = time.monotonic()
    specs = arena.generate_deals(deals, seed, tribute_fraction)
    results, fixtures = verifier.check_rounds(seats, specs, seed, fixture=fixture, require_agreement=True)
    return {"deals": deals, "seed": seed, "tribute_fraction": tribute_fraction,
            "elapsed_seconds": time.monotonic() - started, **results}, fixtures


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
