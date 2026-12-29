"""Compare legal pair availability and actual replies to the same next move.

Run with the passes and belief attachment directories, python, oracle, and
the project root on PYTHONPATH. All actor outputs have already been saved.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import gd
import numpy as np

from check_pairs import GROUPS, read
from draw import ENGINE, N, PARTS, seed_for
from eval.duplicate import generate_deals
from infra.history_artifacts import engine_digest
from pair_chance import holds_pair, probability
from pairs import Position
from probability import adjust
from recheck import read as decisions
from score import Visible
from train.rollout_targets import hidden_counts


def blocks(games: Path, predictions: Path):
    assert engine_digest() == ENGINE
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    records, meta = decisions(games, PARTS)
    cases = {r["i"]: r for r in records if r["group"] == "low" and r["target"] is not None}
    with zipfile.ZipFile(games) as archive:
        for part in range(PARTS):
            raw = archive.read(f"questions/part-{part:02}.json.gz")
            questions = json.loads(gzip.decompress(raw))
            deals = generate_deals(N, seed_for(part))
            with np.load(
                io.BytesIO(read(predictions, f"pair-{part:02}.npz")), allow_pickle=False
            ) as data:
                info = json.loads(str(data["metadata"]))
                assert info["part"] == part and info["questions"] == hashlib.sha256(raw).hexdigest()
                assert (info["source"], info["engine"]) == tuple(meta["versions"][2:])
                truth = data["truth"]
                unseen = truth.sum(1).astype(int)
                sizes = truth.sum(2).astype(int)
                chosen, target, answers = [], [], []
                for j, (q, row) in enumerate(zip(questions, data["rows"], strict=True)):
                    if q["group"] != "low" or q["i"] not in cases:
                        continue
                    deal = deals[q["i"] % N]
                    assert row.tolist() == [
                        q["i"],
                        GROUPS.index("low"),
                        len(q["a"]),
                        q["seat"],
                        deal.level,
                        q["key"],
                    ]
                    source = Position(engine, deal, q["a"])
                    face = Visible.from_position(source)
                    example = cases.pop(q["i"])
                    assert face.target == example["target"]
                    assert np.array_equal(hidden_counts(source.state, source.seat), truth[j])
                    power = source.legal[face.target].key
                    kind = example["replies"][0]
                    assert holds_pair(truth[j, 0], deal.level, power) == (kind == 2)
                    line = example["lines"][str(face.target)]
                    policy = example["answers"]["u16824"]
                    chosen.append(j)
                    target.append(power)
                    answers.append(
                        (
                            q["i"],
                            power - q["key"],
                            kind,
                            int(line["next_pass"]),
                            policy["a"]["next_pass"],
                            policy["b"]["next_pass"],
                        )
                    )
                if not chosen:
                    continue
                keep = np.array(chosen)
                forecasts = []
                for name in ("u16824_A", "u16824_B"):
                    logits = np.zeros((len(questions), 54, 3))
                    logits[unseen > 0] = data[name]
                    u, s = unseen[keep], sizes[keep]
                    weights = adjust(logits[keep], u, s)
                    forecasts.append(
                        probability(weights, u, s, data["rows"][keep, 4], np.asarray(target))[:, 0]
                    )
                yield np.column_stack((np.asarray(answers), *forecasts))
    assert not cases


def summarize(inputs: np.ndarray) -> dict:
    i, gap, reply, passed, a, b, h, j = inputs.T
    n = len(i)
    assert len(set(i)) == n and np.isfinite(inputs).all()
    assert np.all(passed[reply == 0] == 1)
    columns = dict(
        ordinary=reply == 2,
        actual_pass=passed,
        real_follow=h,
        split_follow=j,
        delta_follow=h - j,
        follow_error_saved=(j - (reply == 2)) ** 2 - (h - (reply == 2)) ** 2,
        delta_pass=a - b,
        pass_error_saved=(b - passed) ** 2 - (a - passed) ** 2,
        abs_delta_follow=abs(h - j),
        abs_delta_pass=abs(a - b),
    )
    values = np.column_stack(list(columns.values()))
    rng = np.random.default_rng(2026122943)
    draws = np.empty((10000, len(columns)))
    for block in np.split(draws, 100):
        block[:] = values[rng.integers(n, size=(len(block), n))].mean(1)
    intervals = np.vstack((values.mean(0), np.quantile(draws, (0.025, 0.975), axis=0))).T
    return dict(
        n=n,
        below=int((gap < 0).sum()),
        equal=int((gap == 0).sum()),
        above=int((gap > 0).sum()),
        estimates=dict(zip(columns, intervals.tolist(), strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("predictions", type=Path)
    args = p.parse_args()
    x = np.vstack(list(blocks(args.games, args.predictions)))
    print(
        json.dumps(
            dict(all=summarize(x), pair_available=summarize(x[x[:, 2] == 2])), indent=2, allow_nan=False
        )
    )
