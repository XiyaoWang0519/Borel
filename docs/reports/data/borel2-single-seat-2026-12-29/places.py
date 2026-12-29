"""Split partner and focal-seat results using the already normalized finish orders."""

import argparse
import json
from pathlib import Path

import numpy as np

from eval.pair_stats import bootstrap_interval
from plan import PLAYERS
from recheck import SEED, analyze, read

FIELDS = ("me_first", "partner_first", "me_last", "partner_last", "two_wins", "split", "two_losses")


def places(report):
    values = []
    assert report["pairing"] == "reverse_redeal" and report["seed"] % 4 == 0
    for item in report["duplicates"]["results"]:
        row = np.zeros(4, float)
        wins = 0
        for focal, k in enumerate(("first", "swapped")):
            r = item[k]
            partner = focal ^ 2
            top, _, _, bottom = r["order"]
            me, other = (top == focal, top == partner)
            assert int(me) + int(other) == int(r["seat_return"][focal] > 0)
            wins += me + other
            row += np.array([me, other, bottom == focal, bottom == partner], float) / 2
        values.append([*row, wins == 2, wins == 1, wins == 0])
    return np.array(values, dtype=float)


def analyze_places(reports):
    verified = analyze(reports, True)
    assert not verified["incomplete"] and verified["complete"] == list(range(8))
    metrics = np.empty((3, 2048, len(FIELDS)))
    for i in range(3):
        raw = np.stack(
            [np.concatenate([places(reports[f"{i}{j}-{p}"]) for p in range(8)]) for j in range(3)]
        )
        metrics[i] = raw.mean(axis=0)
        own, mate, _, _, win, half, loss = metrics[i].T
        np.testing.assert_allclose(own + mate, win + half / 2, atol=1e-15)
        np.testing.assert_allclose(win + half + loss, 1, atol=1e-15)
    out = {}
    for i, base in ((0, None), (1, None), (2, None), (1, 0), (2, 0), (2, 1)):
        key = PLAYERS[i]
        data = metrics[i]
        if base is not None:
            key += "_minus_" + PLAYERS[base]
            data = data - metrics[base]
        out[key] = {
            name: [float(row.mean()), *bootstrap_interval(row, SEED, 10000, by_seat=True)]
            for name, row in zip(FIELDS, data.T, strict=True)
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    assert __debug__
    print(json.dumps(analyze_places(read(a.archive)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
