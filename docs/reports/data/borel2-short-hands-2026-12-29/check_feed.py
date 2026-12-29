"""Recompute the probability of letting a short partner finish. NumPy only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from probability import adjust, coefficient
from recheck import ENGINE, N, PARTS, SOURCE, intervals, read_one, reader
from short_hands import finish, strength, test_joint

PROBES = ("u16824", "theorem", "u16120", "blank")
NAMES = (*PROBES, "uniform")
SEED = 2026122961


def get(container, member):
    return (container / member).read_bytes() if isinstance(container, Path) else container.read(member)


def read(path, rounds, choices, parts):
    seen = set()
    data = []
    ids = None
    errors = defaultdict(float)
    with (
        zipfile.ZipFile(path) if path.is_file() else nullcontext(path) as src,
        reader(rounds) as games,
        reader(choices) as picks,
    ):
        for part in range(parts):
            with np.load(io.BytesIO(get(src, f"feed-{part:02}.npz")), allow_pickle=False) as archive:
                info = json.loads(str(archive["meta"]))
                v = {
                    k: archive[k]
                    for k in ("scores", "rows", "unseen", "mate", "sizes", "keys", "legal", "identity")
                }
            q, qs = read_one(picks, "questions", part)
            r, rs = read_one(picks, "answers", part)
            _, ds = read_one(games, "draw", part)
            assert info["part"] == part and info["rounds"] == q["draw"] == ds
            assert info["questions"] == r["questions"] == qs and info["answers"] == rs
            assert (
                info["source"] == q["source"] == r["source"] == SOURCE
                and info["engine"] == q["engine"] == r["engine"] == ENGINE
            )
            assert (
                info["threads"] == 1
                and info["batch"] == 32
                and info["numpy"] == "2.5.5"
                and info["torch"] == "2.16.0+cpu"
            )
            assert tuple(info["probes"]) == PROBES and set(info["checks"]) == set(PROBES)
            assert info["control"] in v["rows"][:, 0]
            for key, check in info["checks"].items():
                assert 0 <= check["scalar_error"] < 5e-4 and len(bytes.fromhex(check["digest"])) == 32
                errors[key] = max(errors[key], check["scalar_error"])
            assert info["ids"] == {k: r["policies"][k]["policy"] for k in PROBES[:3]}
            assert info["files"] == {k: r["policies"][k]["file"] for k in PROBES[:3]}
            if ids is None:
                ids = (info["ids"], info["files"])
            assert ids == (info["ids"], info["files"])
            filtered = [
                (j, row)
                for j, row in enumerate(q["rows"])
                if row["group"] == "lead" and row["sizes"][row["seat"] ^ 2] <= 2
            ]
            n = len(filtered)
            assert v["scores"].shape == (len(PROBES), n, 54, 3) and np.isfinite(v["scores"]).all()
            assert v["scores"].dtype == np.float32 and v["legal"].dtype == bool
            assert v["sizes"].shape == (n, 3) and v["legal"].shape == (n, 15)
            assert v["identity"].shape == (n, 32) and v["identity"].dtype == np.uint8
            assert v["unseen"].shape == v["mate"].shape == (n, 54)
            assert (v["mate"] <= v["unseen"]).all() and (v["unseen"] <= 2).all()
            assert np.array_equal(v["sizes"].sum(1), v["unseen"].sum(1))
            assert np.array_equal(v["sizes"][:, 1], v["mate"].sum(1))
            for index, (j, row) in enumerate(filtered):
                i, t, level, seat = v["rows"][index].tolist()
                assert (i, t, level, seat) == tuple(
                    row[k] for k in ("i", "t", "level", "seat")
                ) and i // N == part
                assert i not in seen
                seen.add(i)
                sizes = v["sizes"][index].tolist()
                assert sizes == [row["sizes"][(seat + p) % 4] for p in (1, 2, 3)]
                assert sizes[1] in (1, 2)
                kind = "Single" if sizes[1] == 1 else "Pair"
                if sizes[1] == 1:
                    assert v["legal"][index].any()
                for pos, name in enumerate(PROBES[:3]):
                    m = r["answers"][name][j]["move"]
                    key = m[1] if m[0] == kind else -1
                    assert v["keys"][index, pos] == key
                    assert key == -1 or v["legal"][index, key]
            data.append(v)
    summary = dict(players=ids, controls=parts, max_errors=dict(errors))
    return {k: np.concatenate([d[k] for d in data], axis=int(k == "scores")) for k in data[0]}, summary


def stats(dataset):
    scores, unseen, sizes = [dataset[k] for k in ("scores", "unseen", "sizes")]
    n = len(sizes)
    probability = np.empty((len(PROBES), n, 54, 3), np.float64)
    target = np.empty((n, len(PROBES)))
    for i, z in enumerate(scores):
        probability[i] = adjust(z, unseen, sizes)
        target[:, i] = coefficient(probability[i], unseen, sizes)
    groups = defaultdict(list)
    discrepancies = []
    for j, (_, _, level, _) in enumerate(dataset["rows"]):
        label = int(sizes[j, 1])
        name = "single" if label == 1 else "pair"
        p, z = finish(probability[:, j], unseen[j], sizes[j], int(level))
        discrepancies.append(float(np.max(abs(z / target[j] - 1))))
        cards = np.repeat(np.arange(54), dataset["mate"][j])
        assert len(cards) == label and p.shape == (len(NAMES), 15)
        actual = strength(cards[None, :], int(level))[0] > np.arange(15)
        observed = dataset["legal"][j]
        if observed.any():
            loss = ((p[:, observed] - actual[observed]) ** 2).mean(1)
            metrics = dict(keys=int(observed.sum()), success=float(actual[observed].mean()))
            for i, model in enumerate(NAMES):
                metrics[model] = loss[i]
                if i:
                    metrics["vs_" + model] = loss[0] - loss[i]
            groups[name + "_fixed"].append(metrics)
        # Inability to finish on a different type of lead is known from the public hand size.
        b, t, l = dataset["keys"][j]
        metrics = dict(
            instant=int(b >= 0) - int(t >= 0),
            y_borel=int(b >= 0 and actual[b]),
            y_theorem=int(t >= 0 and actual[t]),
            y_late=int(l >= 0 and actual[l]),
        )
        metrics["y_delta"] = metrics["y_borel"] - metrics["y_theorem"]
        for i, model in enumerate(NAMES):
            values = [p[i, k] if k >= 0 else 0.0 for k in (b, t, l)]
            pred = values[0] - values[1]
            metrics.update(
                {
                    model + "_on_" + tag: value
                    for tag, value in zip(("u16824", "theorem", "u16120"), values, strict=True)
                }
            )
            metrics[model + "_delta"] = pred
            metrics[model + "_error"] = pred - metrics["y_delta"]
        groups[name + "_chosen"].append(metrics)
        if b != t:
            groups[name + "_different_key"].append(metrics)
    assert max(discrepancies) < 1e-10
    return groups, max(discrepancies)


def summarize(groups):
    summary = {}
    for name, rows in groups.items():
        cols = tuple(rows[0])
        assert all(tuple(row) == cols for row in rows)
        x = np.array([list(row.values()) for row in rows], dtype=np.float64)
        result = intervals(x, seed=SEED)
        summary[name] = dict(n=len(rows), metrics=dict(zip(cols, result, strict=True)))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rounds", type=Path)
    p.add_argument("choices", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--check", type=int, help="Integrity checks only on a prefix")
    args = p.parse_args()
    assert __debug__ and (args.check is None or (0 < args.check <= PARTS and not args.pack))
    parts = args.check or PARTS
    data, metadata = read(args.pack or args.archive, args.rounds, args.choices, parts)
    metadata["assignment_tests"] = test_joint()
    groups, metadata["max_relative_partition_error"] = stats(data)
    metadata["sizes"] = {k: len(v) for k, v in groups.items()}
    if args.check is None:
        assert (
            len(groups["single_fixed"]) == len(groups["single_chosen"]) == 2195
            and len(groups["pair_chosen"]) == 1422
        )
        metadata["groups"] = summarize(groups)
    if args.pack:
        with zipfile.ZipFile(args.archive, "x") as z:
            for part in range(parts):
                name = f"feed-{part:02}.npz"
                # A face with no unseen copies cannot enter an allocation. Its
                # raw scores do not enter any statistic. Keep the dense shape.
                with np.load(args.pack / name, allow_pickle=False) as values:
                    arrays = dict(values)
                arrays["scores"][:, arrays["unseen"] == 0, :] = 0.0
                smaller = io.BytesIO()
                np.savez_compressed(smaller, **arrays)
                z.writestr(zipfile.ZipInfo(name), smaller.getvalue())
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
