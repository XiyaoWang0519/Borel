"""Validate recorded predictions and score each complete assignment offline."""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from probability import adjust, joint, shuffle, softmax, test_small, weighted_log

PARTS, N = 64, 256
NAMES = ("u16824", "u10912", "u16120", "theorem", "blank")
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
SEED = 2026122916


def load(path: Path, part: int):
    filename = f"part-{part:02}.npz"
    if path.is_dir():
        value = (path / filename).read_bytes()
    else:
        with zipfile.ZipFile(path) as f:
            value = f.read(filename)
    with np.load(io.BytesIO(value), allow_pickle=False) as inputs:
        data = {k: inputs[k] for k in inputs.files}
    return data, json.loads(str(data.pop("metadata")))


def verify(data: dict, info: dict, part: int, n: int) -> dict:
    assert part == info["part"] and info["seed"] == 3292100000 + 1000 * part
    assert info["threads"] == 1 and info["batch"] == 32
    assert tuple(info["names"]) == NAMES
    assert set(info["actors"]) == set(NAMES[:-1])
    assert set(info["checks"]) == set(NAMES)
    assert all(len(info[k]) == 64 for k in ("engine", "source", "sha256", "deals"))
    i, t, seat, level, choices = data["rows"].T
    assert len(i) == len(set(i)) and info["changed"] in i
    ids = list(i) + [j for j, _ in info["excluded"]]
    assert sorted(ids) == list(range(part * N, part * N + n))
    assert np.all(t >= np.array([12, 36, 60])[i % 3])
    assert np.all((0 <= seat) & (seat < 4) & (0 <= level) & (level < 13) & (choices > 1))
    truth = data["labels"]
    sizes, unseen = data["sizes"], data["unseen"]
    assert truth.shape == (len(i), 54, 3) and truth.dtype == np.uint8
    assert data["inputs"].shape == (len(i), 32)
    assert np.array_equal(truth.sum(1), sizes) and np.array_equal(truth.sum(2), unseen)
    assert np.all(unseen <= 2) and np.all((sizes > 0).sum(1) >= 2) and sizes.max() <= 27
    mask = unseen > 0
    assert data["logits"].shape == (len(NAMES), mask.sum(), 3) and data["logits"].dtype == np.float32
    assert np.isfinite(data["logits"]).all()
    decoded = {}
    for name, logits in zip(NAMES, data["logits"], strict=True):
        values = np.zeros(truth.shape, dtype=np.float64)
        values[mask] = logits
        decoded[name] = values
        stats = info["checks"][name]
        assert 0 <= stats["scalar_error"] < 5e-4 and len(stats["swap_sha256"]) == 64
        baseline = sizes[:, None, :] / sizes.sum(1)[:, None, None]
        lp = weighted_log(softmax(values), truth)
        np.testing.assert_allclose(-lp.sum() / truth.sum(), stats["belief_loss"], atol=1e-6)
        np.testing.assert_allclose(
            -weighted_log(baseline, truth).sum() / truth.sum(), stats["belief_baseline"], atol=1e-6
        )
    return decoded


def per_face(prob, truth):
    """Summed log and quadratic scores, using counts as per-copy weights."""
    logs = (truth * np.log(np.where(prob > 0, prob, 1))).sum(-1)
    brier = truth.sum(-1) * (1 + (prob**2).sum(-1)) - 2 * (truth * prob).sum(-1)
    return logs, brier


def measure(logits: dict, data: dict, selected: np.ndarray, scale: float):
    truth = data["labels"][selected]
    hands = data["sizes"][selected]
    unseen = data["unseen"][selected]
    ids, _, _, level, _ = data["rows"][selected].T
    base = hands[:, None, :] / hands.sum(1)[:, None, None]
    log0, brier0 = per_face(base, truth)
    face = np.arange(54)
    power = (face >= 52) | (face // 4 == level[:, None])
    result = dict(copies=unseen.sum(1), power=(unseen * power).sum(1), base_nll=-log0.sum(1))
    for key in NAMES + ("calibrated",):
        values = logits[key][selected] if key in logits else logits["u16824"][selected] * scale
        raw = softmax(values)
        result[key + "_raw_gain"] = (per_face(raw, truth)[0] - log0).sum(1)
        result[key + "_size_error"] = np.abs((raw * unseen[:, :, None]).sum(1) - hands).mean(1)
        p = adjust(values, unseen, hands)
        result[key + "_joint"] = joint(p, unseen, hands, truth)
        lp, bs = per_face(p, truth)
        result[key + "_adjusted_gain"] = (lp - log0).sum(1)
        result[key + "_power_gain"] = ((lp - log0) * power).sum(1)
        result[key + "_brier_gain"] = (brier0 - bs).sum(1)
        if key == "u16824":
            result["control_joint"] = joint(p, unseen, hands, shuffle(unseen, hands, ids))
            np.testing.assert_allclose(
                result["u16824_joint"], joint(raw, unseen, hands, truth), atol=1e-9, rtol=1e-10
            )
    for name in ("blank", "u10912", "u16120", "theorem"):
        result["full_minus_" + name] = result["u16824_joint"] - result[name + "_joint"]
    result["calibrated_minus_full"] = result["calibrated_joint"] - result["u16824_joint"]
    return ids, result


def tune(sizes, unseen, truth, logits):
    return np.array([joint(adjust(a * logits, unseen, sizes), unseen, sizes, truth) for a in SCALES])


def paired_sums(ids: np.ndarray, data: np.ndarray, seed: int, draws: int = 10000) -> np.ndarray:
    """Original sum and paired bootstrap sums, stratified by scheduled observation time."""
    rng = np.random.default_rng(seed)
    groups = [data[ids % 3 == j] for j in range(3)]
    totals = np.zeros((draws + 1, data.shape[1]))
    totals[0] = data.sum(axis=0)
    for group in groups:
        n = len(group)
        if not n:
            continue
        for offset in range(1, draws + 1, 100):
            m = min(draws + 1 - offset, 100)
            take = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
            counts = np.bincount(take.ravel(), minlength=m * n).reshape(m, n)
            totals[offset : offset + m] += counts @ group
    return totals


def intervals(ids: np.ndarray, stats: dict, seed: int, draws: int = 10000):
    keys = list(stats)
    data = np.column_stack(list(stats.values())).astype(np.float64)
    totals = paired_sums(ids, data, seed, draws)
    answer = dict(deals=len(ids), copies=int(data[:, 0].sum()), power_copies=int(data[:, 1].sum()))
    for j, key in enumerate(keys):
        if key in ("copies", "power"):
            continue
        den = (
            totals[:, 1]
            if key.endswith("_power_gain")
            else totals[:, 0]
            if key.endswith("_gain") or key == "base_nll"
            else len(ids)
        )
        a = totals[:, j] / den
        assert np.isfinite(a).all()
        answer[key] = [float(a[0]), *np.quantile(a[1:], [0.025, 0.975]).tolist()]
    return answer


def check(path: Path, parts: int, n: int, *, verify_only: bool = False, smoke: bool = False):
    seen = set()
    excluded = Counter()
    rows = 0
    subjects = {}
    reference = None
    calibration = []
    error = 0.0
    splits = np.zeros((3, 2), dtype=np.int64)
    for i in range(parts):
        data, meta = load(path, i)
        logits = verify(data, meta, i, n)
        actor_meta = {k: meta[k] for k in ("actors", "engine", "source", "torch", "numpy")}
        if reference is None:
            reference = actor_meta
        assert reference == actor_meta and meta["deals"] not in seen
        seen.add(meta["deals"])
        for j, why in meta["excluded"]:
            excluded[(j % 3, why)] += 1
        rows += len(data["rows"])
        error = max(error, max(x["scalar_error"] for x in meta["checks"].values()))
        ids = data["rows"][:, 0]
        valid = ids % 4 == 0
        np.add.at(splits, (ids % 3, valid.astype(int)), 1)
        if not verify_only:
            calibration.append(
                tune(
                    data["sizes"][valid],
                    data["unseen"][valid],
                    data["labels"][valid],
                    logits["u16824"][valid],
                )
            )
    header = dict(
        enumeration=test_small(),
        versions=reference,
        parts=parts,
        positions=rows,
        split_test_calibration=splits.tolist(),
        scalar_max_error=error,
        swap_checks=parts * len(NAMES),
        exclusions={f"{(12, 36, 60)[idx]}_{name}": cnt for (idx, name), cnt in sorted(excluded.items())},
    )
    if verify_only:
        return header
    assert smoke or (parts == PARTS and n == N)
    calibration = np.concatenate(calibration, axis=1).mean(1)
    scale = SCALES[int(calibration.argmax())]
    header.update(calibration=dict(zip(SCALES, calibration.tolist(), strict=True)), scale=scale)
    indexes = []
    for i in range(parts):
        data, meta = load(path, i)
        logits = verify(data, meta, i, n)
        test = data["rows"][:, 0] % 4 != 0
        ids, report = measure(logits, data, test, scale)
        indexes.append(ids)
        for key, arr in report.items():
            subjects.setdefault(key, []).append(arr)
    ids = np.concatenate(indexes)
    stats = {k: np.concatenate(v) for k, v in subjects.items()}
    return report(header, ids, stats, smoke)


def report(header: dict, ids: np.ndarray, stats: dict, smoke: bool = False) -> dict:
    splits = np.asarray(header["split_test_calibration"])
    assert len(set(ids)) == len(ids) == splits[:, 0].sum()
    reps = 100 if smoke else 10000
    header["total"] = intervals(ids, stats, SEED, draws=reps)
    if not smoke:
        header["by_start"] = {}
        for index, start in enumerate((12, 36, 60)):
            subset = ids % 3 == index
            header["by_start"][start] = intervals(
                ids[subset], {k: v[subset] for k, v in stats.items()}, SEED + index + 1, draws=reps
            )
    return header


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--verify-parts", type=int)
    args = parser.parse_args()
    if args.verify_parts:
        result = check(args.path, args.verify_parts, N, verify_only=True)
    else:
        if args.pack:
            with zipfile.ZipFile(args.pack, "x") as dest:
                for i in range(PARTS):
                    name = f"part-{i:02}.npz"
                    dest.writestr(zipfile.ZipInfo(name), (args.path / name).read_bytes())
            args.path = args.pack
        result = check(args.path, PARTS, N)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
