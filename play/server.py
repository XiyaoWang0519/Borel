"""Play a full Guandan match in the browser against Borel.

One human sits at seat 0; the partner (seat 2) and both opponents (seats 1
and 3) normally use the same checkpoint, each deciding from its own private
observation plus the shared public action stream (the evaluation setup of
``eval.history_policy``). Tribute and back-tribute of the model seats use the
engine heuristic, as in training, unless the checkpoint was trained with
``tribute_policy="learned"`` (or ``--tribute-policy`` overrides it): then the
model chooses them, and the hint button also works for the human's exchange.
Exchange events come from the engine's settled ``tribute_moves``; both cards
of a double exchange appear together, once both are chosen.

Every seat uses the same complete list of house actions, including lower declarations.

At each of the human's play decisions the server also reads the checkpoint's
own prediction heads from the human seat's observation, as if the model sat
there: the probability of each legal play, who leads the next trick after
each of them, the round outcome and a projected hand for every other seat.
The browser shows them only when its AI view switch is on. In a blind trial
the partner stays fixed and the server randomly assigns one opponent pair
for the match. Hints and predictions are unavailable in that mode.

Usage:
    PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python -m play.server \
        --checkpoint .work/velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt --port 18688
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlparse

import gd
import numpy as np

from eval.history_policy import HistoryPolicy, apply_and_observe, load_history_policy
from play.trial import Record, move, player_key
from train.public_history import PublicStream

HUMAN = 0
PLAY = int(gd.Phase.Play)
TRIBUTE = int(gd.Phase.Tribute)
BACK = int(gd.Phase.BackTribute)
ROUND_END = int(gd.Phase.RoundEnd)
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
TYPE_ZH = {
    "Single": "单张", "Pair": "对子", "Triple": "三张", "FullHouse": "三带二",
    "Straight": "顺子", "Tube": "三连对", "Plate": "钢板", "Bomb": "炸弹",
    "StraightFlush": "同花顺", "JokerBomb": "天王炸",
}
SEQUENCES = ("Straight", "Tube", "Plate", "StraightFlush")
WEB = Path(__file__).resolve().parent / "web"
GAME_TTL = 6 * 3600          # idle games are dropped after six hours
MAX_GAMES = 64
FACE_ID = {gd.card_str(i): i for i in range(54)}
CALIBRATIONS = [Path(__file__).resolve().parent / "ttigd_win_calibration.json",
                *sorted((Path(__file__).resolve().parent / "calibration").glob("*.json"))]


def win_mapping(checkpoint_id: str | None) -> dict | None:
    """Logistic map from outcome score to win probability fitted for this checkpoint."""
    for path in CALIBRATIONS:
        data = json.loads(path.read_text()) if path.is_file() else {}
        if checkpoint_id and data.get("checkpoint_id") == checkpoint_id:
            return data
    return None


def card_power(card: int, level: int) -> int:
    rank = 13 if card == 52 else 14 if card == 53 else card // 4
    return gd.power(rank, level)


def play_order(action: gd.Action, level: int) -> list[int]:
    """Display order of a play: sequence order for sequences, else power order."""
    cards = list(action.cards)
    if action.type not in SEQUENCES:
        return sorted(cards, key=lambda c: (card_power(c, level), c))
    ace_low = int(action.key) == 0
    return sorted(cards, key=lambda c: (-1 if ace_low and c // 4 == 12 else c // 4, c))


def describe(action: gd.Action) -> str:
    name = TYPE_ZH[action.type]
    if action.type == "Bomb":
        name = f"{int(action.bomb_size)}炸"
    return name


def reading_label(action: gd.Action, level: int) -> str:
    """How a wild-card reading differs from another reading of the same cards."""
    if action.type in ("Single", "Pair") and all(c == level * 4 + 1 for c in action.cards):
        rank = next(r for r in range(13) if gd.power(r, level) == action.key)
        return f"{describe(action)} {RANKS[rank]}"
    if action.type == "FullHouse":
        rank = next(r for r in range(13) if gd.power(r, level) == action.key)
        return f"三带二（三张 {RANKS[rank]}）"
    if action.type in SEQUENCES:
        # Window w starts at rank index w - 1; window 0 is the ace-low one.
        low = int(action.key) - 1
        span = {"Straight": 5, "StraightFlush": 5, "Tube": 3, "Plate": 2}[action.type]
        first = "A" if low < 0 else RANKS[low]
        return f"{describe(action)} {first}-{RANKS[low + span - 1]}"
    return describe(action)


class Game:
    """One match: engine state, model stream and the event log the browser replays."""

    def __init__(self, server: "PlayServer", seed: int, rival: HistoryPolicy | None = None,
                 record: Record | None = None, *, incremental: bool = False) -> None:
        self.server = server
        self.id = secrets.token_urlsafe(24)
        self.record = record
        self.lock = threading.Lock()
        self.active = 0
        self.rng = random.Random(seed)
        self.engine = server.new_engine()
        self.state = gd.MatchState()
        self.engine.new_match(self.state, seed)
        # Share the loaded weights read-only. Both sides see one public stream
        # for this table. Private cards enter only the acting seat's decision.
        self.model = copy(server.policy)
        self.model.stream = PublicStream()
        self.model.start_match(0)
        self.rival = self.model if rival is None else copy(rival)
        if rival is not None:
            self.rival.stream = self.model.stream
            self.rival.start_match(0)
        self.events: list[dict] = []
        self.round_no = 1
        self.finished: list[int] = []
        self.trick: dict[int, dict] = {}
        self.played: Counter = Counter()      # cards played this round, all seats
        self.insight_cache: tuple[int, dict | None] | None = None
        self.last_result: dict | None = None
        self.touched = time.monotonic()
        self.events.append({"kind": "round_start", "round": self.round_no, **self.level_info()})
        self.incremental = incremental
        self.advance()
        if self.record:
            self.record.save()

    # -- public view ------------------------------------------------------------

    def level_info(self) -> dict:
        st = self.state
        return {"level": RANKS[st.level], "levels": [RANKS[x] for x in st.levels],
                "owner": int(st.owner)}

    def view(self, since: int = 0) -> dict:
        st = self.state
        level = st.level
        phase = int(st.phase)
        pending = None
        if self.waiting_for_human():
            if phase == PLAY:
                acts = self.engine.legal_actions(st)
                pending = {"kind": "play", "can_pass": any(a.is_pass for a in acts),
                           "lead": bool(st.top_is_open)}
            else:
                acts = self.engine.legal_actions(st)
                pending = {"kind": "tribute" if phase == TRIBUTE else "back",
                           "choices": sorted({int(a.cards[0]) for a in acts}),
                           "model_hint": not self.model.heuristic_tribute}
        return {
            "id": self.id,
            "round": self.round_no,
            "phase": phase,
            "to_move": int(st.to_move) if phase in (PLAY, TRIBUTE, BACK) else -1,
            "hand": sorted(st.hand(HUMAN), key=lambda c: (-card_power(c, level), c)),
            "counts": [len(st.hand(s)) for s in range(4)],
            "finished": list(self.finished),
            "trick": {str(s): v for s, v in self.trick.items()},
            "played": [self.played[c] for c in range(54)],
            "pending": pending,
            "more": self.incremental and pending is None and phase != ROUND_END,
            "result": self.last_result,
            "match_over": int(st.winner) >= 0,
            "winner": int(st.winner),
            "events": self.events[since:],
            "event_count": len(self.events),
            "marks": self.record.data["marks"] if self.record else None,
            **self.level_info(),
        }

    # -- flow -------------------------------------------------------------------

    def waiting_for_human(self) -> bool:
        st = self.state
        return int(st.phase) in (PLAY, TRIBUTE, BACK) and int(st.to_move) == HUMAN

    def apply(self, action: gd.Action, forced: bool = False) -> None:
        st = self.state
        phase = int(st.phase)
        seat = int(st.to_move)
        level = st.level
        new_trick = phase == PLAY and bool(st.top_is_open)
        settled = 0 if phase == PLAY else len(st.tribute_moves)
        if self.record:
            self.record.data["actions"].append([len(self.events), seat, move(action)])
        apply_and_observe(self.engine, st, action, (self.model,), forced=forced)
        if phase == PLAY:
            if new_trick:
                self.trick = {}
            cards = play_order(action, level) if not action.is_pass else []
            event = {"kind": "play", "seat": seat, "pass": bool(action.is_pass),
                     "cards": cards, "new_trick": new_trick,
                     "type": None if action.is_pass else reading_label(action, level),
                     "left": len(st.hand(seat))}
            # An opponent cannot tell a voluntary pass from a forced pass.
            if seat == HUMAN and forced:
                event["forced"] = True
            self.trick[seat] = event
            self.played.update(cards)
            if not action.is_pass and len(st.hand(seat)) == 0:
                self.finished.append(seat)
                event["out"] = len(self.finished)
            self.events.append(event)
        else:
            # The engine's settled card movements name payer and receiver; a
            # double exchange's first choice settles with the second one.
            for payer, receiver, card, back in st.tribute_moves[settled:]:
                self.events.append({"kind": "back" if back else "tribute", "from": int(payer),
                                    "to": int(receiver), "card": int(card)})

    def advance(self) -> None:
        """Stop at a human decision, round end or incremental AI play boundary."""
        st = self.state
        guard = 0
        sent_play = False
        while int(st.phase) != ROUND_END:
            guard += 1
            if guard > 5000:
                raise RuntimeError("round did not end")
            phase = int(st.phase)
            # Split at every AI play, including a pass. Grouping forced passes
            # with the preceding play would disclose which seats had a choice.
            if self.incremental and sent_play and int(st.to_move) != HUMAN:
                return
            sent_play = sent_play or (phase == PLAY and int(st.to_move) != HUMAN)
            acts = self.engine.legal_actions(st)
            if phase == PLAY and len(acts) == 1 and acts[0].is_pass:
                self.apply(acts[0], forced=True)
                continue
            if int(st.to_move) == HUMAN:
                if phase != PLAY and len(acts) == 1:
                    self.apply(acts[0])      # a single legal tribute card needs no click
                    continue
                return
            policy = self.rival if st.to_move % 2 else self.model
            with self.server.lock:
                if phase == PLAY and self.server.inference:
                    index = self.server.inference.select(self, policy, acts)
                else:
                    index = policy.select(self.engine, st, acts, self.rng)
            self.apply(acts[index])
        self.finish_round()

    def finish_round(self) -> None:
        st = self.state
        order_before = list(self.finished)
        result = self.engine.end_round(st)
        order = [int(s) for s in result.order]
        self.last_result = {
            "round": self.round_no,
            "order": order,
            "winning_team": int(result.winning_team),
            "gain": int(result.gain),
            "levels": [RANKS[x] for x in result.levels],
            "match_winner": int(result.match_winner),
            "hands": [sorted(st.hand(s), key=lambda c: (-card_power(c, st.level), c))
                      for s in range(4)],
            "went_out": order_before,
        }
        self.events.append({"kind": "round_end", **self.last_result})
        if self.record:
            self.record.data["rounds"].append([result.winning_team, result.gain, result.match_winner])
            self.record.save()

    def next_round(self) -> None:
        st = self.state
        if int(st.phase) != ROUND_END or int(st.winner) >= 0:
            raise ValueError("the round is not over")
        self.engine.begin_round(st)
        self.round_no += 1
        self.finished = []
        self.trick = {}
        self.played = Counter()
        self.last_result = None
        self.events.append({"kind": "round_start", "round": self.round_no, **self.level_info()})
        if int(st.phase) == PLAY and self.round_no > 1:
            # Both jokers are shown at the start of an anti-tribute round (RULES 10).
            holders = [seat for seat in range(4) for c in st.hand(seat) if c == 53]
            self.events.append({"kind": "anti_tribute", "holders": holders})
        self.advance()

    # -- human input ------------------------------------------------------------

    def human_candidates(self, cards: list[int]) -> list[gd.Action]:
        want = Counter(int(c) for c in cards)
        if want - Counter(self.state.hand(HUMAN)):
            raise ValueError("你没有这些牌")
        out = []
        seen = set()
        for action in self.engine.legal_actions(self.state):
            if action.is_pass or Counter(action.cards) != want:
                continue
            key = (action.type, int(action.key), int(action.bomb_size))
            if key not in seen:
                seen.add(key)
                out.append(action)
        return out

    def human_play(self, cards: list[int], reading: int | None) -> dict:
        if not self.waiting_for_human():
            raise ValueError("还没轮到你")
        st = self.state
        phase = int(st.phase)
        if phase == PLAY and not cards:
            passes = [a for a in self.engine.legal_actions(st) if a.is_pass]
            if not passes:
                raise ValueError("你必须出牌")
            self.apply(passes[0])
            self.advance()
            return {"ok": True}
        if phase != PLAY:
            if len(cards) != 1:
                raise ValueError("请选择一张牌")
            match = [a for a in self.engine.legal_actions(st) if int(a.cards[0]) == int(cards[0])]
            if not match:
                raise ValueError("这张牌不能用来进贡/还贡" if phase == TRIBUTE else "请从可还贡的牌中选择一张")
            self.apply(match[0])
            self.advance()
            return {"ok": True}
        options = self.human_candidates(cards)
        if not options:
            raise ValueError("这手牌不能这样出")
        if len(options) > 1 and reading is None:
            return {"ok": False, "choose": [{"index": i, "label": reading_label(a, st.level)}
                                            for i, a in enumerate(options)]}
        if reading is not None and reading not in range(len(options)):
            raise ValueError("请选择有效的报法")
        action = options[reading or 0]
        self.apply(action)
        self.advance()
        return {"ok": True}

    def hints(self) -> list[dict]:
        """All legal plays for the human seat, sorted by model probability.

        Exchange decisions get hints only when the model chooses its own
        exchanges (learned tribute); otherwise the model has no view there."""
        if not self.waiting_for_human():
            return []
        phase = int(self.state.phase)
        if phase == PLAY:
            return [{k: play[k] for k in ("cards", "pass", "type", "prob")}
                    for play in self.insight()["plays"]]
        if self.model.heuristic_tribute:
            return []
        st = self.state
        acts = self.engine.legal_actions(st)
        with self.server.lock:
            import torch

            inputs = self.model.decision_inputs(self.engine, st, acts)
            with torch.inference_mode():
                logp = self.model.actor.candidate_log_probs(inputs).double().cpu().numpy()
        prob = np.exp(logp - logp.max())
        prob /= prob.sum()
        order = np.argsort(-prob, kind="stable")
        label = "进贡" if phase == TRIBUTE else "还贡"
        return [{"cards": [int(acts[i].cards[0])], "pass": False, "type": label,
                 "prob": float(prob[i])} for i in order]

    def insight(self) -> dict | None:
        """The model's view from the human seat at this decision, cached per decision.

        ``plays`` holds every legal play in the model's preference order with
        ``lead``: the probability that each absolute seat leads the next trick
        after that play, then the round ending first. ``hands`` maps each
        other seat to a projected hand as ``[card, confidence]`` pairs.
        """
        if not self.waiting_for_human() or int(self.state.phase) != PLAY:
            return None
        if self.insight_cache and self.insight_cache[0] == len(self.events):
            return self.insight_cache[1]
        import torch

        from play.predictions import projected_hands
        from train.common.segments import segment_log_softmax

        st = self.state
        acts = self.engine.legal_actions(st)
        actor = self.model.actor
        heads = actor.aux_head_names
        with self.server.lock, torch.inference_mode():
            inputs = self.model.decision_inputs(self.engine, st, acts)
            rank_out = actor.rank_out()
            feature = actor.decision_states(None, inputs, rank_out=rank_out)
            lead: list = []
            logits, _ = actor.candidate_outputs(
                feature, inputs.cand, inputs.offsets, obs=inputs.obs, rows=inputs.rows,
                lead_rows=(torch.arange(len(acts), device=feature.device)
                           if "lead" in heads else None),
                lead_out=lead, rank_tokens=actor.rank_tokens(rank_out))
            logp = segment_log_softmax(logits, inputs.rows, inputs.decisions)
            prob = logp.double().exp().cpu().numpy()
            # Lead classes are relative to the observer (seat 0): self, next,
            # partner, previous, round over; for seat 0 that is absolute order.
            leads = lead[0].softmax(-1).double().cpu().numpy() if lead else None
            value = actor.outcome_value(feature).item() if "outcome" in heads else None
            beliefs = actor.belief_logits(feature)[0].cpu().numpy() if "belief" in heads else None
            obs = inputs.obs[0].cpu().numpy()
        prob = prob / prob.sum()
        order = np.argsort(-prob, kind="stable")
        out: dict = {"plays": [
            {"cards": play_order(acts[i], st.level) if not acts[i].is_pass else [],
             "pass": bool(acts[i].is_pass),
             "type": "不出" if acts[i].is_pass else reading_label(acts[i], st.level),
             "prob": float(prob[i]),
             "lead": None if leads is None else [round(float(x), 4) for x in leads[i]]}
            for i in order]}
        if value is not None:
            out["levels"] = value
            mapping = self.server.win_mapping
            if self.finished:
                out["win"] = float(self.finished[0] % 2 == HUMAN % 2)
                out["win_settled"] = True
            elif mapping:
                out["win"] = 1 / (1 + math.exp(-mapping["intercept"] - mapping["slope"] * value))
        if beliefs is not None:
            hands = projected_hands(beliefs, obs)
            out["hands"] = {}
            for rel, hand in enumerate(hands, start=1):
                cards = []
                for face, n in Counter(hand["projected_cards"]).items():
                    conf = min(1.0, hand["expected"].get(face, 0.0) / n)
                    cards += [[FACE_ID[face], round(conf, 3)]] * n
                cards.sort(key=lambda c: (-card_power(c[0], st.level), c[0]))
                out["hands"][str((HUMAN + rel) % 4)] = cards
        self.insight_cache = (len(self.events), out)
        return out


def model_brand(actor: Any) -> str:
    """Display name for a loaded history actor in the Borel family."""
    cfg = getattr(actor, "config", None)
    params = sum(p.numel() for p in actor.parameters())
    rank_layers = getattr(cfg, "private_rank_layers", 0)
    router_rounds = getattr(cfg, "candidate_router_rounds", 0)
    if params >= 55_000_000 or (rank_layers >= 6 and router_rounds >= 6):
        return "Borel 1 Theorem"
    if params >= 20_000_000 or rank_layers > 0:
        return "Borel 1 Lemma"
    if router_rounds == 0:
        return "Borel 1 Sketch"
    return "Borel 1"


class TableFull(ValueError):
    pass


class PlayServer:
    inference = None
    trial = False
    creating = 0
    strict_capacity = False
    idle_seconds = GAME_TTL

    def __init__(self, checkpoint: str, tribute_policy: str | None = None, *,
                 trial: tuple[str, str] | None = None, records: Path = Path(".work/play-trial"),
                 tables: int = 8, share_partner: PlayServer | None = None) -> None:
        import torch

        self.trial = trial is not None
        if trial is not None:
            if tables < 1 or len(trial) != 2 or tribute_policy == "learned":
                raise ValueError("Trials require two opponents, at least one table and fixed tribute")
            if records.resolve().is_relative_to(WEB):
                raise ValueError("Trial records must be outside the web root")
            tribute_policy = "heuristic"
        torch.set_num_threads(1 if self.trial else max(1, min(4, torch.get_num_threads())))
        self.checkpoint = Path(checkpoint).resolve()
        shared = share_partner.policy if share_partner and self.checkpoint == share_partner.checkpoint else None
        if shared and shared.tribute_policy == (tribute_policy or shared.checkpoint_tribute_policy):
            policy = shared
        else:
            policy = load_history_policy(checkpoint, device="cpu", tribute_policy=tribute_policy)
        self.policy = policy
        self.model_name = Path(checkpoint).stem.removesuffix(".slim")
        self.model_brand = model_brand(policy.actor)
        self.win_mapping = None if self.trial else win_mapping(getattr(policy, "checkpoint_id", None))
        if trial is not None:
            # Game copies each policy separately, even when both sides use the same weights.
            opponents = [
                policy if Path(p).resolve() == Path(checkpoint).resolve()
                else load_history_policy(p, tribute_policy="heuristic")
                for p in trial
            ]
            self.models = [p.policy_id for p in (policy, *opponents)]
            if self.models[1] == self.models[2]:
                raise ValueError("Choose two distinct opponent models")
            self.rivals = opponents
            self.records, self.tables = records, tables
            self.strict_capacity = True
            self.idle_seconds = 1800
        # A trial uses one CPU thread per decision across at most four tables.
        self.lock = threading.BoundedSemaphore(4 if self.trial else 1)

        self.games_lock = threading.Lock()  # registry only, never inference or I/O
        self.games: dict[str, Game] = {}

    @staticmethod
    def new_engine() -> gd.Engine:
        engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig.full())
        engine.auto_pass = False
        return engine

    def info(self) -> dict:
        if self.trial:
            return {"trial": True, "model_brand": "Borel"}
        return {"model": self.model_name, "model_brand": self.model_brand}

    def expired(self, game: Game, now: float) -> bool:
        return not game.active and now - game.touched > self.idle_seconds

    def new_game(self, body: dict | None = None) -> Game:
        body = body or {}
        player = player_key(body) if self.trial else None
        replaced = None
        # Reserve capacity before dealing. Never hold the registry lock during inference.
        with self.games_lock:
            now = time.monotonic()
            for old in list(self.games.values()):
                if self.expired(old, now):
                    del self.games[old.id]
            if self.strict_capacity and body.get("replace"):
                replaced = self.games.get(str(body["replace"]))
                if (replaced is None or replaced.active or type(body.get("since")) is not int
                        or body["since"] != len(replaced.events)):
                    raise ValueError("请刷新牌桌后重试")
                del self.games[replaced.id]
            if len(self.games) + self.creating >= (self.tables if self.strict_capacity else MAX_GAMES):
                idle = [g for g in self.games.values() if not g.active]
                if self.strict_capacity or not idle:
                    raise TableFull("牌桌已满，请稍后再试")
                replaced = min(idle, key=lambda g: g.touched)
                del self.games[replaced.id]
            self.creating += 1
        game = None
        try:
            seed = secrets.randbelow(2**63)
            arm = secrets.randbelow(2) if self.trial else 0
            record = Record(self.records, player, self.models, arm, seed) if player else None
            game = Game(self, seed, self.rivals[arm] if self.trial else None, record,
                        incremental=self.trial and body.get("incremental") is True)
            return game
        finally:
            with self.games_lock:
                self.creating -= 1
                if game is not None:
                    game.touched = time.monotonic()
                    self.games[game.id] = game
                elif replaced is not None:
                    self.games[replaced.id] = replaced

    def request(self, path: str, body: dict) -> tuple[dict, int]:
        """Pin one game while waiting for its turn. Return a snapshot before socket I/O."""
        brand = self.info()
        if path == "/api/new":
            return {**self.new_game(body).view(), **brand}, 200
        optional = ("/api/mark", "/api/continue") if self.trial else ("/api/hint", "/api/insight")
        if path not in ("/api/state", "/api/play", "/api/next", *optional):
            return {"error": "Unknown endpoint"}, 404
        with self.games_lock:
            game = self.games.get(str(body.get("id", "")))
            if game is not None and self.expired(game, time.monotonic()):
                del self.games[game.id]
                game = None
            if game is None:
                return {"error": "对局不存在（服务器可能重启过），请开新局", "lost": True}, 404
            if path == "/api/mark" and game.record is None:
                return {"error": "Unknown endpoint"}, 404
            game.active += 1
        try:
            with game.lock:
                return self._respond(game, path, body, brand)
        finally:
            with self.games_lock:
                game.active -= 1
                game.touched = time.monotonic()

    @staticmethod
    def _respond(game: Game, path: str, body: dict, brand: dict) -> tuple[dict, int]:
        since = body.get("since")
        if since is not None and (type(since) is not int or since < 0):
            raise ValueError("Invalid event count")
        current = len(game.events)
        if since != current and (path in ("/api/play", "/api/next", "/api/mark", "/api/continue") or
                                 (path != "/api/state" and since is not None)):
            # A repeated pass can still be legal on the following turn.
            return {**game.view(since or 0), **brand, "stale": True}, 409
        if path == "/api/mark":
            marks = game.record.mark(game.events, body.get("event"), body.get("marked"))
            return {"id": game.id, "event_count": current, "marks": marks}, 200
        if path in ("/api/hint", "/api/insight"):
            out = {"hints": game.hints()} if path == "/api/hint" else {"insight": game.insight()}
            return {**out, "id": game.id, "event_count": current}, 200
        action = {}
        if path == "/api/play":
            cards, reading = body.get("cards"), body.get("reading")
            if not isinstance(cards, list) or any(type(c) is not int for c in cards):
                raise ValueError("Invalid cards")
            if reading is not None and type(reading) is not int:
                raise ValueError("请选择有效的报法")
            action = game.human_play(cards, reading)
        elif path == "/api/continue":
            if not game.incremental or game.waiting_for_human() or game.last_result:
                raise ValueError("No pending model move")
            game.advance()
        elif path == "/api/next":
            game.next_round()
            action = {"ok": True}
        return {**action, **game.view(since or 0), **brand}, 200


class CombinedTable:
    """Keep mode-specific registries with one bounded inference budget."""

    trial = True  # Apply the blind table's HTTP restrictions to both modes.

    def __init__(self, practice: PlayServer, blind: PlayServer, *, workers: int = 1) -> None:
        import torch

        if not 1 <= workers <= 16:
            raise ValueError("Choose between 1 and 16 inference workers")
        if practice.trial or not blind.trial:
            raise ValueError("Expected a practice server and a blind server")
        self.practice = practice
        self.blind = blind
        # Bound CPU work across both registries, including overlapping tabs.
        torch.set_num_threads(1)
        practice.lock = blind.lock = threading.BoundedSemaphore(workers)

    def info(self) -> dict:
        return {"combined": True, "model_brand": "Borel"}

    def request(self, path: str, body: dict) -> tuple[dict, int]:
        if path == "/api/new":
            mode = body.get("mode")
            if mode == "trial":
                target, other = self.blind, self.practice
            elif mode == "practice" and not body.get("save") and not body.get("player"):
                target, other = self.practice, self.blind
            else:
                raise ValueError("Choose a mode and save only in blind matches")
            previous = body.get("replace")
            if not previous:
                return target.request(path, body)
            # Same-mode replacements are atomic in new_game. On a mode change,
            # release the previous seat only once the new deal succeeds.
            with other.games_lock:
                old = other.games.get(str(previous))
            if old is None:
                return target.request(path, body)
            result = target.request(path, {**body, "replace": None})
            with other.games_lock:
                if (other.games.get(old.id) is old and not old.active
                        and type(body.get("since")) is int and body["since"] == len(old.events)):
                    del other.games[old.id]
            return result
        # Never trust a client mode switch on an existing match.
        with self.practice.games_lock:
            practice = str(body.get("id", "")) in self.practice.games
        return (self.practice if practice else self.blind).request(path, body)


class TableHTTPServer(ThreadingHTTPServer):
    # Eight browsers can request their page, styles and scripts at the same time.
    request_queue_size = 32


def make_handler(server: PlayServer | CombinedTable):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 15

        def log_message(self, fmt: str, *args: Any) -> None:
            if not server.trial and not self.path.startswith("/api/state"):
                super().log_message(fmt, *args)

        def end_headers(self) -> None:
            if server.trial:
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                 "frame-ancestors 'none'; base-uri 'none'")
            super().end_headers()

        def send_json(self, body: dict, status: int = 200) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/info":
                self.send_json(server.info())
                return
            if path in ("/", "/index.html"):
                path = "/index.html"
            target = (WEB / path.lstrip("/")).resolve()
            if WEB not in target.parents or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            if server.trial and target.name == "index.html":
                # No third-party font or preconnect requests at the blind table.
                data = b"\n".join(line for line in data.splitlines() if b"https://" not in line)
            kind = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                    ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}.get(
                        target.suffix, "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if server.trial:
                host = self.headers.get("Host", "")
                origin = self.headers.get("Origin")
                if (host.split(":")[0] not in ("127.0.0.1", "localhost")
                        or (origin and origin != f"http://{host}")
                        or self.headers.get_content_type() != "application/json"):
                    self.close_connection = True
                    self.send_json({"error": "Local JSON requests only"}, 403)
                    return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0 or length > 16384:
                    self.close_connection = True
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                response, status = server.request(path, body)
            except TableFull as exc:
                response, status = {"error": str(exc)}, 429
            except ValueError as exc:
                response, status = {"error": str(exc)}, 400
            self.send_json(response, status)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=".work/velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt")
    parser.add_argument("--host", help="defaults to all interfaces, loopback only for a trial")
    parser.add_argument("--port", type=int, default=18688)
    parser.add_argument("--tribute-policy", choices=("heuristic", "learned"), default=None,
                        help="who chooses the model seats' exchanges (default: the checkpoint's)")
    parser.add_argument("--workers", type=int, default=1, help="parallel decisions on the combined table")
    parser.add_argument("--practice", help="also offer ordinary matches with this checkpoint alongside --trial")
    parser.add_argument("--trial", nargs=2, metavar=("A", "B"),
                        help="local blind table with --checkpoint as partner and two possible opponent pairs")
    parser.add_argument("--records", type=Path, default=Path(".work/play-trial"),
                        help="private folder for opt-in trial replays")
    parser.add_argument("--tables", type=int, default=8, help="maximum simultaneous trial matches")
    args = parser.parse_args(argv)
    if args.workers != 1 and not args.practice:
        parser.error("--workers requires --practice and --trial")
    if args.practice and not args.trial:
        parser.error("--practice requires --trial A B")
    if args.trial and args.host not in (None, "127.0.0.1", "localhost"):
        parser.error("The trial prototype listens on loopback only")
    host = args.host or ("127.0.0.1" if args.trial else "0.0.0.0")
    server = PlayServer(args.checkpoint, args.tribute_policy, trial=tuple(args.trial) if args.trial else None,
                        records=args.records, tables=args.tables)
    if args.practice:
        server = CombinedTable(PlayServer(args.practice, share_partner=server), server, workers=args.workers)
    httpd = TableHTTPServer((host, args.port), make_handler(server))
    label = "Borel trial" if args.trial else f"{server.model_brand} ({server.model_name})"
    if args.practice:
        label = "Borel practice + blind trial"
    print(f"{label} at http://localhost:{httpd.server_port}/", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
