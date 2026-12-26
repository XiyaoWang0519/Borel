"""Private, opt-in records for blind table evaluations. Run this module to inspect them."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import secrets
from statistics import fmean
from typing import Iterable

import gd

from eval.duplicate import bootstrap_interval
from infra.history_artifacts import engine_digest


def player_key(body: dict) -> str | None:
    """Keep a random browser key across consenting matches. Never store the key itself."""
    save = body.get("save", False)
    if type(save) is not bool:
        raise ValueError("Invalid consent")
    if not save:
        return None
    key = body.get("player")
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Invalid player key")
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def move(action: gd.Action) -> list:
    return [action.type, action.key, action.bomb_size, action.fh_pair_rank, list(action.cards)]


class Record:
    """One private file per consenting match. The file name cannot open the live table."""

    def __init__(self, folder: Path, player: str, models: list[str], arm: int, seed: int) -> None:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / f"{secrets.token_hex(16)}.json"
        self.data = dict(version=1, engine=engine_digest(), models=models, player=player,
                         arm=arm, seed=seed, actions=[], rounds=[], marks=[])

    def save(self) -> None:
        # A crash between rounds leaves the last completed round in the report.
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, separators=(",", ":")), encoding="utf-8")
        temp.replace(self.path)

    def mark(self, events: list[dict], event: int, marked: bool) -> list[int]:
        if (type(event) is not int or not 0 <= event < len(events) or type(marked) is not bool
                or events[event]["kind"] != "play" or events[event]["seat"] == 0):
            raise ValueError("Choose a model play")
        marks = set(self.data["marks"])
        if marked:
            marks.add(event)
        else:
            marks.discard(event)
        self.data["marks"] = sorted(marks)
        self.save()
        return self.data["marks"]


def replay(record: dict, event: int | None = None) -> dict:
    """Reconstruct a flagged decision from the acting seat or verify the complete saved prefix."""
    return _replay(record, None if event is None else [event])[0]


def _replay(record: dict, events: list[int] | None) -> list[dict]:
    """Read the required prefix once, retaining only the requested views in caller order."""
    if events == []:
        return []
    if events is not None and any(type(i) is not int or i < 0 for i in events):
        raise ValueError("invalid event index")
    from play.server import PlayServer, RANKS

    if record["version"] != 1 or record["engine"] != engine_digest():
        raise ValueError("incompatible record version or engine")
    engine, state = PlayServer.new_engine(), gd.MatchState()
    engine.new_match(state, record["seed"])
    rounds, trick = [], []
    pending = set(events or [])
    views = {}
    for index, seat, saved in record["actions"]:
        if state.phase == gd.Phase.RoundEnd:
            engine.begin_round(state)
            trick.clear()
        if state.to_move != seat:
            raise ValueError(f"wrong seat at event {index}")
        action, = (a for a in engine.legal_actions(state) if move(a) == saved)
        if state.phase == gd.Phase.Play:
            if state.top_is_open:
                trick.clear()
            cards = [gd.card_str(c) for c in action.cards]
            if index in pending:
                model = record["models"][0 if seat == 2 else record["arm"] + 1] if seat else None
                views[index] = dict(event=index, seat=seat, model=model,
                                    round=len(rounds) + 1, level=RANKS[state.level],
                                    counts=[len(state.hand(s)) for s in range(4)], trick=trick.copy(),
                                    hand=[gd.card_str(c) for c in state.hand(seat)],
                                    play=action.type, key=action.key, cards=cards)
                pending.remove(index)
                if not pending:
                    return [views[i] for i in events]
            trick.append(dict(seat=seat, play=action.type, key=action.key, cards=cards))
        engine.apply(state, action)
        if state.phase == gd.Phase.RoundEnd:
            result = engine.end_round(state)
            rounds.append([result.winning_team, result.gain, result.match_winner])
    if pending or rounds != record["rounds"]:
        raise ValueError("missing event or mismatched round results")
    return [dict(rounds=len(rounds), actions=len(record["actions"]), marks=record["marks"])]


def summarize(records: Iterable[dict]) -> dict:
    """Equal weight per browser within each arm. Pair only people who finished both arms."""
    models = engine = None
    started = [0, 0]
    players = set()
    flags = 0
    outcomes = {"first_round": defaultdict(list), "match": defaultdict(list)}
    for r in records:
        if models is None:
            models, engine = r["models"], r["engine"]
        arm, player = r["arm"], r["player"]
        if (r["version"] != 1 or r["models"] != models or r["engine"] != engine
                or arm not in (0, 1)):
            raise ValueError("incompatible assignments, models or engine")
        started[arm] += 1
        players.add(player)
        flags += len(r["marks"])
        if r["rounds"]:
            outcomes["first_round"][player, arm].append(r["rounds"][0][0] == 0)
            winner = r["rounds"][-1][2]
            if winner >= 0:
                outcomes["match"][player, arm].append(winner == 0)

    summary = dict(players=len(players), started=started, marks=flags, models=models, engine=engine)
    for name, results in outcomes.items():
        rates = [{p: fmean(v) for (p, a), v in results.items() if a == arm} for arm in (0, 1)]
        paired = [rates[0][p] - rates[1][p] for p in sorted(rates[0].keys() & rates[1].keys())]
        summary[name] = dict(
            completed=[sum(len(results[p, a]) for p in rates[a]) for a in (0, 1)],
            players=list(map(len, rates)),
            human_win_rate=[fmean(m.values()) if m else None for m in rates],
            paired_players=len(paired), paired_difference=fmean(paired) if paired else None,
            paired_95_ci=bootstrap_interval(paired) if len(paired) >= 2 else None)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="directory for a summary or one match file to replay")
    inspect = parser.add_mutually_exclusive_group()
    inspect.add_argument("--event", type=int, help="inspect this numbered play in a match file")
    inspect.add_argument("--marks", action="store_true", help="one flagged position per line")
    args = parser.parse_args()
    if args.marks:
        paths = sorted(args.path.glob("*.json")) if args.path.is_dir() else [args.path]
        for path in paths:
            record = json.loads(path.read_text())
            marks = record["marks"]
            if not isinstance(marks, list):
                raise ValueError("invalid marks")
            for view in _replay(record, marks):
                print(json.dumps(dict(file=path.name, **view), ensure_ascii=False))
        return
    if args.path.is_dir():
        if args.event is not None:
            parser.error("--event needs one match file")
        report = summarize(json.loads(p.read_text()) for p in sorted(args.path.glob("*.json")))
    else:
        report = replay(json.loads(args.path.read_text()), args.event)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
