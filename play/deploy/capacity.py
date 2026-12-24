"""Short, offline capacity probe. Run in a separate process, never on a live registry."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import heapq
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch

from play.public import build_table
from play.server import CombinedTable


def measure(table: CombinedTable, seats: int, workers: int) -> dict:
    """Queue simultaneous deals then four paced human moves per seat, without recording."""
    local = threading.local()
    blind = table.blind

    def draw(upper: int) -> int:
        if upper == 2:
            return local.seat % 2
        if upper == 2**63:
            return 72000 + local.seat
        raise ValueError("Unexpected random draw")

    def act(seat: int, view: dict | None, at: float) -> tuple[dict, float]:
        local.seat = seat
        if view is None:
            result, status = table.request("/api/new", dict(mode="trial", save=False))
        else:
            game = blind.games[view["id"]]
            actions = game.engine.legal_actions(game.state)
            move = actions[game.engine.greedy(game.state)]
            result, status = table.request("/api/play", dict(
                id=game.id, since=len(game.events), cards=list(move.cards), reading=0))
        if status != 200 or not result["trial"] or result["result"] or not result.get("ok", True):
            raise RuntimeError(f"Unexpected reply at seat {seat}, status {status}")
        return result, time.monotonic() - at

    with patch("play.server.secrets.randbelow", draw), ThreadPoolExecutor(workers) as pool:
        if blind.games:
            raise ValueError("Expected an empty test registry")
        start = time.monotonic()
        deals = [pool.submit(act, seat, None, start) for seat in range(seats)]
        initial = [f.result() for f in deals]
        rng = random.Random(2)
        queue = [(time.monotonic() + rng.uniform(0, 3), seat, 0, view)
                 for seat, (view, _) in enumerate(initial)]
        heapq.heapify(queue)
        turns = []
        while queue:
            at, seat, move, item = heapq.heappop(queue)
            if isinstance(item, Future):
                view, duration = item.result()
                turns.append(duration)
                if move < 4:
                    heapq.heappush(queue, (time.monotonic() + rng.uniform(2, 4), seat, move, view))
            else:
                time.sleep(max(0, at - time.monotonic()))
                pending = pool.submit(act, seat, item, at)
                heapq.heappush(queue, (at + .02, seat, move + 1, pending))
    return dict(tables=seats, workers=workers, open=[duration for _, duration in initial], play=turns,
                p95=sorted(turns)[math.ceil(len(turns) * .95) - 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--tables", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        table = build_table(args.models, Path(temp), args.workers, args.tables)
        try:
            print(json.dumps(measure(table, args.tables, args.workers)))
        finally:
            table.blind.inference.close()


if __name__ == "__main__":
    main()
