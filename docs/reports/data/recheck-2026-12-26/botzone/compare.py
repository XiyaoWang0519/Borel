"""From repository root, run with PYTHONPATH=python:oracle:. and --root .work.

The old result is an archived score plus a reconstruction of its deal schedule.
Only the balanced schedule is played here, using the current protocol adapter.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from eval.botzone import judge
from eval.botzone.export import policy_weights
from eval.history_policy import load_history_policy
from infra.history_artifacts import engine_digest

SEED = 20261004
N = 600
SEATS = ["bot", "greedy"] * 2
KINDS = ("none", "single", "double")


def schedule(legacy: bool) -> dict:
    """Independent count from shuffled IDs, without using the engine."""
    rows = {"0/2": Counter(), "1/3": Counter()}
    rng = random.Random(SEED)
    for i in range(N):
        kind = KINDS[(i // 2) % 3 if legacy and i % 6 >= 3 else i % 3]
        row = rows["1/3" if i % 2 else "0/2"]
        row[kind] += 1
        deal = random.Random(rng.getrandbits(63))
        deck = list(range(108))
        deal.shuffle(deck)
        deal.randrange(13)
        if kind != "none":
            first = deal.randrange(4)
            last = deal.choice([(first + 1) % 4, (first + 3) % 4])
            payers = [last] if kind == "single" else [last, (last + 2) % 4]
            if all(deck.index(card) // 27 in payers for card in (53, 107)):
                row[kind + "_resisted"] += 1
    return rows


def intervals(scores: np.ndarray) -> dict:
    """Resample fresh deals within each of the six opening/side cells."""
    rng = np.random.default_rng(20261226)
    draws = 10000
    sums = np.zeros((draws, 2))
    for k in range(6):
        cell = scores[k::6]
        sample = rng.choice(cell, size=(draws, len(cell)))
        sums[:, 0] += sample.sum(axis=1)
        sums[:, 1] += (sample > 0).sum(axis=1)
    levels, wins = np.quantile(sums / N, [0.025, 0.975], axis=0).T
    return dict(method="percentile, resample deals within opening x seats",
                draws=draws, seed=20261226, mean_levels=levels.tolist(), win_rate=wins.tolist())


def summarize(root: Path, report: dict) -> dict:
    archive = root / "botzone/u15094.npz"
    model = root / "lineage/main/u15094-989M.pt"
    policy = load_history_policy(model)
    weights = policy_weights(policy.actor.state_dict())
    with np.load(archive) as data:
        config = json.loads(str(data["__config__"]))
        assert config["checkpoint_id"] == policy.checkpoint_id
        assert config["heuristic_tribute"] == policy.heuristic_tribute
        assert set(data.files) == set(weights) | {"__config__"}
        for name, tensor in weights.items():
            np.testing.assert_array_equal(tensor, data[name], strict=True)
    old = json.loads((root / "botzone/judge-u15094-greedy-600.json").read_text())
    for run in (old, report):
        assert run["seed"] == SEED and run["games"] == N and run["seats"] == SEATS
    old_schedule = schedule(True)
    assert sum(row[k + "_resisted"] for row in old_schedule.values()
               for k in KINDS) == old["counts"]["resist"]
    assert report["openings_by_team_a_seats"] == schedule(False)
    scores = np.asarray(report["team_a_returns"])
    assert len(scores) == N and report["team_a_round_wins"] == int((scores > 0).sum())
    assert report["team_a_levels_per_round"] == float(scores.mean())
    counts = report["counts"]
    # The old cycle was none/single/double/single/double/double. Only
    # positions 3 and 4 changed. Give every changed game a +3 win as an
    # upper bound on what the schedule alone could recover at fixed code.
    fixed = scores[~np.isin(np.arange(N) % 6, (3, 4))]
    changed = N - len(fixed)
    max_wins = int((fixed > 0).sum()) + changed
    max_net = int(fixed.sum()) + 3 * changed
    return dict(seed=SEED, deals=N, seats=SEATS, checkpoint_id=policy.checkpoint_id,
                judge_sha256=hashlib.sha256(Path(judge.__file__).read_bytes()).hexdigest(),
                engine_source_digest=engine_digest(),
                npz_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                exact_actor_tensor_matches=len(weights),
                old_schedule_reconstructed=old_schedule,
                old_archived_counts={k: v for k, v in old["counts"].items() if k != "max_ms"},
                old_archived_wins=old["team_a_round_wins"],
                old_archived_net_levels=round(N * old["team_a_levels_per_round"]),
                schedule_only_bound=dict(changed=changed, fixed=len(fixed),
                                         fixed_wins=int((fixed > 0).sum()),
                                         fixed_net_levels=int(fixed.sum()),
                                         max_wins=max_wins, max_net_levels=max_net),
                balanced=dict(history="botzone", deal="fresh each game, same shuffle seeds",
                              openings=report["openings_by_team_a_seats"],
                              resisted_counts_are_subsets=True,
                              decisions=counts["decisions"], resistance=counts["resist"],
                              multi_candidate_play_same=counts["agree_same"],
                              multi_candidate_play_different=counts.get("agree_different", 0),
                              illegal=len(report["illegal"]),
                              notes={k: v for k, v in counts.items() if k.startswith("note_")},
                              wins=report["team_a_round_wins"], win_rate=float((scores > 0).mean()),
                              mean_levels=float(scores.mean()), ci95=intervals(scores),
                              level_counts={f"{KINDS[k % 3]}_{k % 2}/{k % 2 + 2}":
                                            dict(sorted(Counter(map(int, scores[k::6])).items()))
                                            for k in range(6)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    root = parser.parse_args().root
    result = judge.run(SEATS, N, SEED, str(root / "botzone/u15094.npz"),
                       str(root / "lineage/main/u15094-989M.pt"))
    print(json.dumps(summarize(root, result), indent=2))
