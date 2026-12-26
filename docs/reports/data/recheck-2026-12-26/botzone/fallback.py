"""Run from the repository root with PYTHONPATH=python:oracle:. and --root .work.

Reuse the fault injection and the pinned original judge. Saved games are
tested one reply at a time, always retaining the actual preceding trajectory.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import runpy

import pytest

from eval.botzone.bot import Bot, answer
from tests import test_botzone_fallback as checks

MODES = ("none", "single", "double", "double-tie", "anti-single",
         "anti-double-split", "anti-double-both")


def saved_turns(root: Path, judge: dict) -> dict:
    totals = Counter()
    seen = set()
    bot = Bot(None)
    for sub in ("platform_logs", "v5_logs", "v5_logs_oct6"):
        for path in sorted((root / "botzone" / sub).glob("*.html")):
            assert path.name not in seen
            seen.add(path.name)
            page = path.read_text()
            log = json.loads(json.loads(re.search(r'var _rawLogJSON = (".*?");\n', page)[1]))
            players = json.loads(re.search(r'playerNames = (\[.*?\]);', page)[1])
            seat, = [str(i) for i, p in enumerate(players) if "GuanZero" in p["name"]]
            first = log[0]["output"]
            info = first["content"]["0"]["global"]
            assert info["tribute"] == 0 and info["level"] == "2"
            init = dict(allocation=first["display"]["allocation"], tribute=0,
                        level=["2", "2"], first=None, last=None)
            requests, replies = [], []
            for i, entry in enumerate(log):
                if seat not in entry:
                    continue
                req = log[i-1]["output"]["content"][seat]
                requests.append(req)
                forced = answer(bot, requests, replies)
                if req["stage"] != "deal":
                    assert "injected mirror/inference failure" in forced["debug"]
                branch = log[:i] + [{seat: {"response": forced["response"]}}]
                checks.run_judge(judge, dict(initdata=init, log=branch))
                replies.append(entry[seat]["response"])
                totals[req["stage"]] += 1
    assert len(seen) == totals["deal"] == 60 and totals["play"] == 1281
    return dict(games=len(seen), **totals, errors=0)


def historical_resistance(mode: str) -> list[str]:
    """Original shuffle without the constraints for ordinary exchanges."""
    levels = []
    for level in range(13):
        deck = list(range(108))
        random.Random(20261022 + level * 17 + len(mode)).shuffle(deck)
        last = (level + 3) % 4
        payers = [last] if mode == "single" else [last, (last + 2) % 4]
        if all(deck.index(card) // 27 in payers for card in (53, 107)):
            levels.append("23456789TJQKA"[level])
    return levels


def main(root: Path) -> dict:
    checks.test_original_judge_fixture()
    judge = runpy.run_path(str(checks.JUDGE))
    games = Counter()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Bot, "_respond", checks.fail_respond)
        for level in range(13):
            for mode in MODES:
                checks.test_forced_fallback_full_game(level, mode, judge, patch)
                games[mode] += 1
            checks.test_random_exchange_choices_under_original_judge(level, judge, patch)
        turns = saved_turns(root, judge)
    return dict(judge_sha256=hashlib.sha256(checks.JUDGE.read_bytes()).hexdigest(),
                old_unintended_resistance={k: historical_resistance(k) for k in ("single", "double")},
                matrix_seed="20261022 + 17 * level_index + len(mode), then constrain cards",
                levels="23456789TJQKA", full_games=sum(games.values()), by_mode=games,
                full_game_errors=0, independent_hand_seed="81000 + level_index",
                hands=1300, tribute_and_return_checks=2600, exchange_errors=0,
                saved_single_reply_substitutions=turns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    print(json.dumps(main(parser.parse_args().root), indent=2))
