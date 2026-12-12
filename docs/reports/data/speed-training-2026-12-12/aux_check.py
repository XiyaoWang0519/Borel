"""Recompute differences on common frozen positions. Requires only NumPy and the adjacent CSV."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ("original", "same_decisions", "same_time")
NAMES = ("outcome_loss", "belief_loss", "next_loss", "next_type_accuracy", "next_seat_accuracy",
         "next_cards_exact", "response_loss", "response_accuracy", "lead_accuracy", "entropy")


def compare(rows):
    grouped = defaultdict(dict)
    for x in rows:
        key = int(x["rank"]), int(x["batch"])
        assert x["label"] not in grouped[key]
        grouped[key][x["label"]] = x
    for group in grouped.values():
        assert set(group) == set(LABELS)
        for field in ("decisions", "moves", "outcome_baseline", "belief_baseline",
                      "lead_baseline", "response_event_fraction"):
            values = np.array([float(row[field]) for row in group.values()])
            np.testing.assert_allclose(values, values[0], atol=0.00001, rtol=0)
    assert {x[0] for x in grouped} == set(range(8))
    updates = {tag: {int(r["update"]) for r in rows if r["label"] == tag} for tag in LABELS}
    assert all(len(x) == 1 for x in updates.values())
    assert updates["same_decisions"] == updates["original"]
    updates = {k: v.pop() for k, v in updates.items()}
    assert updates["same_time"] > updates["original"]
    x = {}
    for rank in range(8):
        local = [v for k, v in grouped.items() if k[0] == rank]
        x[rank] = [[np.mean([float(v[t][f]) for v in local]) for f in NAMES] for t in LABELS]
    y = np.asarray(list(x.values()))
    assert np.isfinite(y).all()
    summary = dict(updates=updates, groups=len(grouped), seed=20061211,
                   decisions=sum(int(row["original"]["decisions"]) for row in grouped.values()),
                   legal_moves=sum(int(row["original"]["moves"]) for row in grouped.values()))
    rng = np.random.default_rng(summary["seed"])
    ix = rng.integers(8, size=(10000, 8))
    for j, tag in enumerate(LABELS[1:], start=1):
        difference = y[:, j] - y[:, 0]
        low, high = np.quantile(difference[ix].mean(axis=1), [.025, .975], axis=0)
        stats = np.stack([y[:, 0].mean(axis=0), y[:, j].mean(axis=0),
                          difference.mean(axis=0), low, high])
        summary[tag] = {name: stats[:, i].round(8).tolist() for i, name in enumerate(NAMES)}
    return summary


def results():
    data = defaultdict(list)
    with (ROOT / "fixed-inputs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            data[row["slot"]].append(row)
    return {k: compare(v) for k, v in data.items()}


if __name__ == "__main__":
    print(json.dumps(results(), indent=2, allow_nan=False))
