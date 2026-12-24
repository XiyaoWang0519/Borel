"""Compare pure players with the compiled agent and record replay fixtures.

Both agents use the same play and tribute interface. The model-specific
verifiers record and check their own network inputs, scores and choices.
"""
from __future__ import annotations

from collections import Counter
import random
from typing import TYPE_CHECKING

import numpy as np

from eval.danlm.plays import DIM_CARDS, RANK_OFFSET, action_identity, single_play

if TYPE_CHECKING:
    from eval.danlm.player import FullModePlayer

SAMPLES = 20


def sparse(vector: np.ndarray) -> list:
    """[indices, values] of the nonzero entries."""
    nz = np.nonzero(vector)[0]
    return [nz.tolist(), vector[nz].astype(float).tolist()]


class DecisionVerifier:
    """Record one model call per decision and keep examples of discrepancies."""

    recorder_type: type

    def __init__(self, player: FullModePlayer) -> None:
        self.player = player
        self.counts: Counter = Counter()
        self.samples: dict[str, list] = {}
        self.max_q_diff = 0.0
        self.round = None
        self.round_id = ""
        self.declared = False
        self.mismatch = False
        self.steps: list[dict] | None = None     # fixture capture of the current round

    def note(self, key: str, detail=None) -> None:
        self.counts[key] += 1
        if "mismatch" in key or "differs" in key:
            self.mismatch = True
        if detail is not None:
            bucket = self.samples.setdefault(key, [])
            if len(bucket) < SAMPLES:
                bucket.append(f"{self.round_id}: {detail}")

    def compare(self, phase: str, mine, recorder, chosen_theirs: np.ndarray) -> None:
        tag = f"{phase}/after_declaration" if self.declared else phase
        self.counts[f"decisions/{tag}"] += 1
        if len(recorder.calls) != 1:
            # Keep the diagnostic, but a missing or ambiguous decision cannot be replayed.
            self.steps = None
            self.note(f"model_calls_not_one/{tag}", len(recorder.calls))
            return
        self.check_call(phase, tag, mine, recorder.calls[0], chosen_theirs)

    def check_call(self, phase: str, tag: str, mine, call: tuple, chosen_theirs: np.ndarray) -> None:
        raise NotImplementedError

    def _is_declaration(self, vector: np.ndarray) -> bool:
        """A lone wild (or wild pair) whose rank bit is not the level rank."""
        level = self.player.round.level
        cards = np.nonzero(vector[:DIM_CARDS])[0].tolist()
        rank = int(vector[RANK_OFFSET:].argmax())
        return cards == [level] and rank != level        # DanLM heart = suit 0: card = rank

    def wrap(self, agent) -> None:
        recorder = self.recorder_type(agent._model)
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
                self.compare(phase, mine, recorder, single_play(card))
                return card
            return call

        agent.select_play = play
        agent.select_tribute_give = tribute(give, "give")
        agent.select_tribute_back = tribute(back, "back")

    def _log_actions(self, apply_ours):
        # Record application order. During a double exchange, publication of
        # the first action waits for the second decision.
        def apply(action):
            if self.steps is not None:
                kind, cards, key = action_identity(action)
                self.steps.append({"action": [kind, list(cards), key]})
            apply_ours(action)

        return apply

    def check_rounds(self, seats, deals: list, seed: int, *, fixture: bool,
                     require_agreement: bool) -> tuple[dict, list]:
        """Play the fixed deals and retain at most one fixture per tribute kind."""
        from eval.danlm import arena

        wanted = {"none", "single", "double", "anti"} if fixture else set()
        fixtures = []
        statuses, tributes, divergences = Counter(), Counter(), Counter()
        for i, deal in enumerate(deals):
            self.round_id = f"deal-{i}"
            self.round = arena.LockstepRound(deal, ("danlm",) * 4, self.player, seats,
                                             random.Random(seed + i), round_id=self.round_id)
            self.declared = False
            self.steps = [] if wanted else None
            if wanted:
                self.round.apply_ours = self._log_actions(self.round.apply_ours)
            self.mismatch = False
            self.player.begin_round(deal, self.round.state)
            record = self.round.play()
            statuses[record.status] += 1
            tributes[record.tribute] += 1
            divergences.update(record.divergences.counts)
            if (self.steps is not None and record.tribute in wanted and record.status == "ok"
                    and not self.declared and not record.divergences.counts
                    and not (require_agreement and self.mismatch)):
                wanted.remove(record.tribute)
                fixtures.append({"id": self.round_id, "tribute": record.tribute,
                                 "deal": arena.deal_to_json(deal), "steps": self.steps})

        counts = dict(sorted(self.counts.items()))
        decided = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith("decisions/")}
        equal = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith("choice_equal/")}
        return {
            "rounds": dict(statuses), "tribute_kinds": dict(tributes),
            "lockstep_divergences": dict(divergences),
            "decisions": decided, "choices_equal": equal,
            "decisions_total": sum(decided.values()), "choices_equal_total": sum(equal.values()),
            "max_abs_q_diff_common_rows": self.max_q_diff,
            "counts": counts, "samples": self.samples,
        }, fixtures
