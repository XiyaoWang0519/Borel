"""Select reproducible public endgame questions before consulting any test policy."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile

import gd

from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.duplicate import deal_set_sha256, generate_deals
from infra.history_artifacts import engine_digest, source_identity
from train.history_events import apply_and_observe
from train.public_history import PublicStream

GROUPS = ("mate", "bomb", "lead")
POWER = {"Bomb", "StraightFlush", "JokerBomb"}
SEED = 3292600000


def deposit(path: Path, record: dict) -> None:
    raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as dst:
        dst.write(gzip.compress(raw, mtime=0))


def load(path: Path, folder: str, part: int) -> tuple[dict, str]:
    name = f"{folder}/part-{part:02}.json.gz"
    if path.is_dir():
        raw = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(name)
    return json.loads(gzip.decompress(raw)), hashlib.sha256(raw).hexdigest()


def engine() -> gd.Engine:
    gd_engine = gd.Engine(gd.RuleConfig.house())
    gd_engine.auto_pass = False
    return gd_engine


def signature(a: gd.Action) -> list:
    return [a.type, int(a.key), int(a.wilds), int(a.fh_pair_rank), int(a.bomb_size), list(a.cards)]


def ranks(a: gd.Action) -> tuple:
    return a.type, tuple(sorted(c // 4 if c < 52 else c - 39 for c in a.cards))


def category(state: gd.MatchState, holder: int, legal: list) -> tuple[str, list[int]] | None:
    seat = state.to_move
    if len(legal) < 2:
        return None
    # Only public hand sizes, the top and this actor's options enter selection.
    sizes = [len(state.hand(k)) for k in range(4)]
    n = sizes[seat]
    if not 2 <= n <= 9 or sum(sizes) > 32 or sizes.count(0) > 1 or any(len(a.cards) == n for a in legal):
        return None
    mate = (seat + 2) % 4
    if state.top_is_open:
        if 1 <= sizes[mate] <= 5 and len(set(map(ranks, legal))) >= 2:
            return "lead", sizes
        return None
    assert holder >= 0 and holder != seat and any(a.is_pass for a in legal)
    if holder == mate:
        return ("mate", sizes) if sizes[mate] else None
    if any(a.type in POWER for a in legal):
        return "bomb", sizes
    return None


def scan(ref: gd.Engine, deal: gd.DealSpec, game: dict) -> list[dict]:
    state = gd.MatchState()
    ref.set_deal(state, deal)
    index = game["i"]
    choices = {g: [] for g in GROUPS}
    picks = iter(game["picks"])
    holder, top, path = -1, None, []
    while state.phase == gd.Phase.Play:
        seat = state.to_move
        actions = ref.legal_actions(state)
        k = 0 if len(actions) == 1 and actions[0].is_pass else next(picks)
        assert 0 <= k < len(actions)
        group = category(state, holder, actions)
        if group:
            name, sizes = group
            choices[name].append(
                dict(
                    i=index,
                    t=len(path),
                    group=name,
                    seat=seat,
                    sizes=sizes,
                    level=state.level,
                    hand=list(state.hand(seat)),
                    options=len(actions),
                    holder=-1 if state.top_is_open else holder,
                    top=None if state.top_is_open else top,
                    sketch=k,
                )
            )
        action = actions[k]
        if not action.is_pass:
            holder, top = seat, signature(action)
        path.append(k)
        ref.apply(state, action)
    assert next(picks, None) is None and state.phase == gd.Phase.RoundEnd
    result = ref.end_round(state)
    assert list(result.order) == game["order"] and result.seat_return[0] == game["net"]
    chosen = []
    for slot, name in enumerate(GROUPS):
        if options := choices[name]:
            key = SEED + 3 * index + slot
            row = random.Random(key).choice(options)
            chosen.append(dict(row, eligible=len(options), prefix=path[: row["t"]]))
    return chosen


def select(games: Path, part: int) -> dict:
    draw, sha = load(games, "draw", part)
    assert draw["policy"] == SKETCH and draw["source"] == SOURCE and draw["engine"] == ENGINE
    assert draw["part"] == part and draw["deals"] == N and draw["seed"] == seed_for(part)
    assert draw["batch_size"] == N and draw["kv_cache"] and draw["threads"] == 1
    deals = generate_deals(N, seed_for(part))
    assert deal_set_sha256(deals) == draw["hash"]
    ref, rows = engine(), []
    for i, (deal, game) in enumerate(zip(deals, draw["rows"], strict=True)):
        assert game["i"] == part * N + i
        rows.extend(scan(ref, deal, game))
    return dict(part=part, source=SOURCE, engine=ENGINE, draw=sha, deal_hash=draw["hash"], rows=rows)


class Position:
    """Replay the public prefix through the referee. Keep the state out of policy arguments."""

    def __init__(self, ref: gd.Engine, deal: gd.DealSpec, row: dict) -> None:
        self.state = gd.MatchState()
        self.stream = PublicStream(0)
        ref.set_deal(self.state, deal)
        holder, top = -1, None
        for k in row["prefix"]:
            assert self.state.phase == gd.Phase.Play
            legal = ref.legal_actions(self.state)
            assert 0 <= k < len(legal)
            if not legal[k].is_pass:
                holder, top = self.state.to_move, signature(legal[k])
            apply_and_observe(
                ref, self.state, legal[k], [self], forced=len(legal) == 1 and legal[k].is_pass
            )
        self.legal = ref.legal_actions(self.state)
        self.seat = int(self.state.to_move)
        assert (
            self.state.phase == gd.Phase.Play
            and self.state.level == row["level"]
            and self.seat == row["seat"]
            and self.stream.prefix == row["t"] == len(row["prefix"])
        )
        assert row["options"] == len(self.legal) and list(self.state.hand(self.seat)) == row["hand"]
        assert category(self.state, holder, self.legal) == (row["group"], row["sizes"])
        assert row["top"] == (None if self.state.top_is_open else top)
        assert row["holder"] == (-1 if self.state.top_is_open else holder)

    def observe(self, event) -> None:
        self.stream.append(event)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path, help="the public-history evidence ZIP or its source directory")
    p.add_argument("directory", type=Path)
    p.add_argument("--parts", type=int, default=PARTS)
    p.add_argument("--verify", action="store_true", help="reconstruct all selected public prefixes")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    assert 1 <= args.parts <= PARTS and engine_digest() == ENGINE
    if not args.verify:
        assert source_identity()["source_sha256"] == SOURCE
        (args.directory / "questions").mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        path = args.directory / f"questions/part-{part:02}.json.gz"
        if not args.verify and path.is_file():
            continue
        start = time.monotonic()
        data = select(args.games, part)
        if args.verify:
            assert load(args.directory, "questions", part)[0] == data
            ref = engine()
            deals = generate_deals(N, seed_for(part))
            for row in data["rows"]:
                Position(ref, deals[row["i"] % N], row)
        else:
            deposit(path, data)
        print(
            part,
            dict(Counter(row["group"] for row in data["rows"])),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
