"""Post hoc calibration by next player's legal answers, using saved labels only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recheck import PARTS, read


def estimate(rows: list[dict]) -> dict:
    observations = []
    for row in rows:
        result = row["lines"][str(row["target"])]
        actual = float(result["next_pass"])
        approach = row["answers"]["u16824"]
        a, b = (approach[k]["next_pass"] for k in ("a", "b"))
        if row["replies"][0] == 0:
            assert actual
        log_gain = np.log(a / b) if actual else np.log((1 - a) / (1 - b))
        observations.append((actual, a, b, a - b, log_gain, (b - actual) ** 2 - (a - actual) ** 2))
    data = np.asarray(observations)
    n = len(data)
    assert n and np.isfinite(data).all()
    draws = np.empty((10000, data.shape[1]))
    rng = np.random.default_rng(2026122937)
    for chunk in np.split(draws, 100):
        chunk[:] = data[rng.integers(n, size=(len(chunk), n))].mean(1)
    cols = ("observed", "real", "split", "delta", "log_gain", "squared_error_saved")
    return dict(
        n=n,
        passed=int(data[:, 0].sum()),
        **dict(
            zip(
                cols,
                np.vstack((data.mean(0), np.quantile(draws, (0.025, 0.975), axis=0))).T.tolist(),
                strict=True,
            )
        ),
    )


def grouped(data: Path) -> dict:
    rows, _ = read(data, PARTS)
    report = {}
    for group in ("low", "high"):
        cases = [r for r in rows if r["group"] == group and r["target"] is not None]
        assert len(cases) == len({r["i"] for r in cases})
        strata = dict(all=cases, any_reply=[r for r in cases if r["replies"][0]])
        for k, name in enumerate(("forced_pass", "bomb_only", "pair_available")):
            strata[name] = [r for r in cases if r["replies"][0] == k]
        assert sum(len(strata[k]) for k in ("forced_pass", "bomb_only", "pair_available")) == len(cases)
        report[group] = {k: estimate(part) for k, part in strata.items() if part}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(grouped(args.data), indent=2, allow_nan=False))
