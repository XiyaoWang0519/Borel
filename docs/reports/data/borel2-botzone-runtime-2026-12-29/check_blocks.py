"""Rank measured projection shapes by paired CPU savings. Diagnostic stage only."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def main(path: Path) -> None:
    records = [json.loads(s) for s in path.read_text().splitlines()]
    assert len(records) == 240
    table = defaultdict(dict)
    control = {x["group"]: x["sha"] for x in records if x["block"] == 256 and not x["joined"]}
    assert set(control) == {"kv", "ff0", "ff2"} and __debug__
    for x in records:
        assert len(x["sha"]) == 64 and x["cpu"] > 0
        assert x["equal"] == (x["sha"] == control[x["group"]])
        assert x["equal"] == (x["block"] == 256 and not x["joined"])
        if x["rep"] < 0:
            continue
        key = x["group"], x["joined"], x["block"]
        assert x["rep"] not in table[key]
        table[key][x["rep"]] = x

    def values(key):
        assert len(table[key]) == 9
        return np.array([table[key][r]["cpu"] for r in range(9)])

    print(path.name)
    assert len(table) == 24
    for key in sorted(table):
        t = values(key)
        base = values((key[0], False, 256))
        same = all(x["equal"] for x in table[key].values())
        saved = 1 - t.sum() / base.sum()
        print(
            key[0],
            int(key[1]),
            key[2],
            "ok" if same else "DIFF",
            round(1000 * t.mean(), 2),
            "saved",
            round(100 * saved, 2),
            "faster",
            int((t < base).sum()),
        )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
