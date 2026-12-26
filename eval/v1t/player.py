"""DanZero-V1T as a ``gd`` player: pure Python, numpy and onnxruntime.

The compiled DanLM agent (``danzero.eval.agents.MLPTributeAgent``, spec
``v1t:<onnx>``) was probed as a black box (``eval/v1t/verify.py``); this is
what it does, reproduced on our engine's state:

* **Play.** One 964-float row per legal play (``encoder.play_state`` +
  the play's 80-dim vector), one ONNX call, the first row with the largest
  Q value is chosen (``np.argmax``). Nothing is sampled; no rule overrides
  the network. The agent keeps no history beyond the tribute exchange: the
  state reads only the current hand, cards played per seat, the current
  trick, finished seats, the round level and the tribute record.
* **Legal plays** are DanLM's set, rebuilt from our full-mode list: plays
  identical in DanLM's 80-dim encoding are merged; a full house made of
  level-rank cards only (wilds standing in for another rank) is dropped,
  since DanLM lists those cards as a bomb only; and DanLM's extra wild
  declarations are added: a lone wild card as a single of any natural rank,
  two wild cards as a pair of any natural rank (``RULES.md`` 13.3). When the
  network picks such a declaration, our engine plays the same cards at the
  level rank, as the lockstep arena does (``their_choice_reading``).
* **Tribute and back-tribute** are model-driven: one row per legal card (the
  card as a single), state from ``encoder.tribute_state`` with the receiver's
  relative seat (3 when a double tribute's receiver is not yet known) and the
  cards received so far, argmax over the rows.
* **Anti-tribute**: the record marks big-joker holders (2 for a lone holder,
  1 each for two), exactly as ``eval/danlm/arena.py`` tells the compiled agent.

The player follows the ``eval.policies`` protocol (``select``) plus the
history protocol (``needs_history``, ``start_match``, ``observe``): every
applied action of every seat must reach ``observe``, with forced passes
explicit. ``begin_round(deal, state)`` must be called once per round after
``set_deal`` with the round's ``gd.DealSpec`` (the previous finishing order is
public and decides who receives tribute).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

import gd
import numpy as np

from eval.danlm.bridge import card_theirs_to_ours, hand_ours_to_theirs
from eval.danlm.player import (BACK_PHASE as BACK_PHASE, PLAY_PHASE as PLAY_PHASE,
                               TRIBUTE_PHASE as TRIBUTE_PHASE, FullModePlayer,
                               RoundRecord as RoundRecord, anti_tribute_matrix as anti_tribute_matrix,
                               danlm_card_power as danlm_card_power)
from eval.danlm.plays import (LegalPlays as LegalPlays, action_identity as action_identity,
                              action_vector as action_vector, break_ties,
                              danlm_legal_plays, danlm_order_key as danlm_order_key,
                              play_vector as play_vector, tribute_plays)
from eval.v1t import encoder as enc

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / ".work/external/DanLM/ckpts/DanZero_v3_rep_v1t/v3_rep_v1t_best_eval_001_int8.onnx"
MODEL_ENV = "V1T_ONNX"


def default_model_path() -> Path:
    return Path(os.environ.get(MODEL_ENV, DEFAULT_MODEL))


class V1TModel:
    """The int8 ONNX Q-network, one thread, the session options DanLM uses."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        import onnxruntime as ort

        self.path = Path(path) if path else default_model_path()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.path), options,
                                            providers=["CPUExecutionProvider"])

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"input": np.ascontiguousarray(rows, np.float32)})[0]


@dataclass
class Decision:
    """One V1T decision: model rows, Q values, the chosen row and gd action."""
    phase: str                       # "play", "give" or "back"
    rows: np.ndarray                 # (N, 964)
    q: np.ndarray                    # (N,)
    choice: int
    vector: np.ndarray               # chosen 80-dim play
    action: Any                      # gd action to apply
    declared: bool = False           # DanLM-only wild declaration, played at the level rank
    legal_cards: list[int] | None = None   # tribute: DanLM card ints, ascending


class V1TPlayer(FullModePlayer):
    """DanZero-V1T behind the scalar ``Policy`` and history protocols."""

    def __init__(self, model: Any = None, name: str = "danzero-v1t") -> None:
        super().__init__(name)
        # A path (or None for the default file), or any callable rows -> Q values.
        self.model = V1TModel(model) if model is None or isinstance(model, (str, os.PathLike)) else model

    def decide(self, state: gd.MatchState) -> Decision:
        return self.decide_from_actions(state, self.engine_full.legal_actions(state))

    def decide_from_actions(self, state: gd.MatchState, actions: Sequence[gd.Action]) -> Decision:
        """Score the referee's complete full-mode legal list in its original order."""
        record = self._record()
        seat = int(state.to_move)
        level = record.level
        level_t = level + 2
        hand_ours = [int(c) for c in state.hand(seat)]
        hand = hand_ours_to_theirs(hand_ours)
        phase = state.phase
        if phase in (gd.Phase.Tribute, gd.Phase.BackTribute):
            cards, plays = tribute_plays(actions)
            if phase == gd.Phase.Tribute:
                receiver = None if record.is_double else record.prev_order[0]
                receiver_rel = 3 if receiver is None else (receiver - seat) % 4 - 1
                tribute_rel = enc.tribute_received_rel([], seat)
                name = "give"
            else:
                receiver_rel = (record.back_to(seat) - seat) % 4 - 1
                tribute_rel = enc.tribute_received_rel(record.records, seat)
                name = "back"
            state_row = enc.tribute_state(hand, level_t, name, receiver_rel, tribute_rel)
            rows = enc.batch(state_row, plays)
            q = self.model(rows)
            choice = int(np.argmax(q))
            card = card_theirs_to_ours(cards[choice])
            action = next(a for a in actions if int(a.cards[0]) == card)
            self.decisions += 1
            return Decision(name, rows, q, choice, rows[choice, enc.DIM_STATE:], action,
                            legal_cards=cards)
        if phase != gd.Phase.Play:
            raise ValueError(f"no decision in phase {phase}")
        leading = not any(a.is_pass for a in actions)
        legal = danlm_legal_plays(actions, hand_ours, level, None if leading else record.top)
        state_row = enc.play_state(seat, hand, record.played, record.visible_trick(),
                                   record.finished, level_t, enc.relative(record.tribute_absolute(), seat))
        rows = enc.batch(state_row, legal.rows)
        q = self.model(rows)
        choice = break_ties(q, legal.rows, level)
        self.decisions += 1
        self.declared_choices += int(legal.declared[choice])
        return Decision("play", rows, q, choice, legal.rows[choice], legal.actions[choice],
                        declared=legal.declared[choice])
