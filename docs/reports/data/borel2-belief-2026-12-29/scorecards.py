"""Save and validate per-deal scores and an unabridged first block.

Pass --pack BELIEFS WORLDS to regenerate from the two raw archives. Without
it, recompute scores on the included block and bootstrap all recorded rows.
No model weights are needed for either operation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

import check_belief as b
import check_worlds as w


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def calibrate(data, values):
    mask = data["rows"][:, 0] % 4 == 0
    return b.tune(
        data["sizes"][mask], data["unseen"][mask], data["labels"][mask], values["u16824"][mask]
    )


def evaluate(beliefs: Path, worlds: Path, i: int, scale: float):
    data, info = b.load(beliefs, i)
    values = b.verify(data, info, i, b.N)
    simulated = w.check_block(worlds, beliefs, i)
    test = data["rows"][:, 0] % 4 != 0
    _, scores = b.measure(values, data, test, scale)
    return info, dict(
        rows=data["rows"],
        labels=data["labels"],
        observations=data["inputs"],
        worlds=simulated["rows"],
        seconds=simulated["seconds"],
        **{"belief_" + k: v for k, v in scores.items()},
        **{"world_" + k: v for k, v in w.measure(simulated).items()},
    )


def pack(target: Path, beliefs: Path, worlds: Path, parts: int) -> None:
    tuned = []
    for i in range(parts):
        data, meta = b.load(beliefs, i)
        tuned.append(calibrate(data, b.verify(data, meta, i, b.N)))
    totals = np.concatenate(tuned, axis=1).mean(1)
    scale = b.SCALES[int(totals.argmax())] if parts == b.PARTS else 1.0
    manifest = dict(parts=parts, scale=scale, records=[])
    with zipfile.ZipFile(beliefs) as q, zipfile.ZipFile(worlds) as s, zipfile.ZipFile(target, "x") as z:
        for part in range(parts):
            info, scores = evaluate(beliefs, worlds, part, scale)
            hashes = {}
            for source, name in ((q, f"part-{part:02}.npz"), (s, f"worlds-{part:02}.npz")):
                raw = source.read(name)
                hashes[name] = digest(raw)
                if part == 0:
                    z.writestr(zipfile.ZipInfo(name), raw)
            payload = io.BytesIO()
            np.savez_compressed(payload, calibration=tuned[part], **scores)
            blob = payload.getvalue()
            manifest["records"].append(dict(raw=hashes, scores=digest(blob), capture=info))
            z.writestr(zipfile.ZipInfo(f"scores-{part:02}.npz"), blob)
        z.writestr(
            zipfile.ZipInfo("manifest.json"),
            json.dumps(manifest, allow_nan=False, separators=(",", ":")),
            compress_type=zipfile.ZIP_DEFLATED,
        )


def verify_block(i, record, data, versions, split):
    info = record["capture"]
    assert info["part"] == i and info["seed"] == 3292100000 + i * 1000
    assert info["batch"] == 32 and info["threads"] == 1 and tuple(info["names"]) == b.NAMES
    assert versions == {key: info[key] for key in versions}
    ids, t, seat, level, options = data["rows"].T
    assert sorted([*ids, *(n for n, _ in info["excluded"])]) == list(range(i * b.N, (i + 1) * b.N))
    assert np.all(t >= np.array([12, 36, 60])[ids % 3]) and np.all(options > 1)
    assert np.all((0 <= seat) & (seat < 4) & (0 <= level) & (level < 13))
    assert info["changed"] in ids and set(info["checks"]) == set(b.NAMES)
    assert data["observations"].shape == (len(ids), 32)
    assert data["labels"].shape == (len(ids), 54, 3)
    unseen = data["labels"].sum(2)
    counts = data["labels"].sum(1)
    assert np.all(unseen <= 2) and np.all(counts <= 27) and np.all((counts > 0).sum(1) >= 2)
    valid = ids % 4 == 0
    assert data["calibration"].shape == (len(b.SCALES), int(valid.sum()))
    assert np.isfinite(data["calibration"]).all()
    assert np.allclose(data["calibration"][0], 0, rtol=0, atol=1e-9)
    np.add.at(split, (ids % 3, valid.astype(int)), 1)
    np.testing.assert_array_equal(unseen[~valid].sum(1), data["belief_copies"])
    face = np.arange(54)
    strong = (face >= 52) | (face // 4 == level[:, None])
    np.testing.assert_array_equal((unseen * strong)[~valid].sum(1), data["belief_power"])
    for name in ("u10912", "u16120", "theorem", "blank"):
        np.testing.assert_array_equal(
            data["belief_full_minus_" + name],
            data["belief_u16824_joint"] - data["belief_" + name + "_joint"],
        )
    np.testing.assert_array_equal(
        data["belief_calibrated_minus_full"],
        data["belief_calibrated_joint"] - data["belief_u16824_joint"],
    )
    worlds = data["worlds"]
    np.testing.assert_array_equal(worlds[:, :5], data["rows"][ids % 4 == 1])
    assert np.all((0 <= worlds[:, 5]) & (worlds[:, 5] < worlds[:, 4]))
    assert np.all((-2 <= worlds[:, 6]) & (worlds[:, 6] <= 2))
    assert data["seconds"].shape == (len(worlds), 3) and np.all(data["seconds"] > 0)
    for label, cols in (("rank", 4), ("power", 4), ("any", 3), ("ordinary", 3)):
        assert data["world_" + label].shape == (len(worlds), cols)
    assert all(np.isfinite(v).all() for v in data.values())


def check(path: Path, parts: int) -> dict:
    rows = []
    deals = set()
    split = np.zeros((3, 2), dtype=np.int64)
    excluded = Counter()
    error = 0.0
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["parts"] == parts == len(manifest["records"])
        original = manifest["records"][0]["capture"]
        versions = {k: original[k] for k in ("actors", "engine", "source", "torch", "numpy")}
        for i, record in enumerate(manifest["records"]):
            blob = z.read(f"scores-{i:02}.npz")
            assert digest(blob) == record["scores"]
            with np.load(io.BytesIO(blob), allow_pickle=False) as f:
                data = {key: f[key] for key in f}
            verify_block(i, record, data, versions, split)
            info = record["capture"]
            assert info["deals"] not in deals
            deals.add(info["deals"])
            for n, reason in info["excluded"]:
                excluded[f"{(12, 36, 60)[n % 3]}_{reason}"] += 1
            error = max(error, max(x["scalar_error"] for x in info["checks"].values()))
            assert 0 <= error < 5e-4
            if i == 0:
                for member, sha in record["raw"].items():
                    assert digest(z.read(member)) == sha
                ref, sample = evaluate(path, path, 0, manifest["scale"])
                assert ref == original
                q, _ = b.load(path, 0)
                sample["calibration"] = calibrate(q, b.verify(q, ref, 0, b.N))
                assert data.keys() == sample.keys()
                for key, value in sample.items():
                    np.testing.assert_allclose(data[key], value, atol=1e-9, rtol=1e-10)
            rows.append(data)
    if parts != b.PARTS:
        return dict(smoke=True, parts=parts, questions=int(split.sum()))
    calibration = np.concatenate([d["calibration"] for d in rows], axis=1).mean(1)
    scale = b.SCALES[int(calibration.argmax())]
    assert scale == manifest["scale"]
    header = dict(
        enumeration=b.test_small(),
        versions=versions,
        parts=parts,
        positions=int(split.sum()),
        split_test_calibration=split.tolist(),
        scalar_max_error=error,
        swap_checks=parts * len(b.NAMES),
        exclusions=dict(excluded),
        calibration=dict(zip(b.SCALES, calibration.tolist(), strict=True)),
        scale=scale,
    )

    def collect(key):
        return np.concatenate([r[key] for r in rows])

    ids = collect("rows")[:, 0]
    metrics = {k[7:]: collect(k) for k in rows[0] if k.startswith("belief_")}
    scores = {k[6:]: [r[k] for r in rows] for k in rows[0] if k.startswith("world_")}
    assert all(r.keys() == rows[0].keys() for r in rows)
    return dict(
        belief=b.report(header, ids[ids % 4 != 0], metrics),
        worlds=w.report(collect("worlds"), collect("seconds"), scores),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--pack", type=Path, nargs=2, metavar=("BELIEFS", "WORLDS"))
    p.add_argument("--smoke", type=int)
    args = p.parse_args()
    assert __debug__ and (args.smoke is None or 0 < args.smoke < b.PARTS)
    parts = args.smoke or b.PARTS
    if args.pack:
        pack(args.file, *args.pack, parts)
    print(json.dumps(check(args.file, parts), indent=2, allow_nan=False))
