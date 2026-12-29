"""Recheck shared-root search records and resample whole timing pairs. NumPy only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def check(item, i):
    assert i == item["i"]
    fixture = item["fixture"]
    assert fixture["round"] == 4 * (i % 4)
    assert fixture["seed"] == 3510300000 + i + 32 * fixture["retries"]
    assert fixture["prefix"] > 0
    a, b = (item["trace"][tag] for tag in ("before", "after"))
    assert a["version"] == "before" and b["version"] == "after"
    assert a["details"] == b["details"]
    detail = a["details"]
    assert len(detail["worlds"]) == 4 and detail["moved"] >= 12
    assert all(len(x) == 64 for x in [*detail["worlds"], detail["trajectory"], a["belief"]])
    assert detail["root"][0] == a["result"]["legal_actions"]
    assert detail["keys"] >= 0
    for n, digest in [detail["root"], *detail["scores"]]:
        assert n > 0 and len(digest) == 64
    assert a["bytes"] - b["bytes"] == (186 + 8 + 8) * detail["keys"] * fixture["prefix"]
    assert a["result"]["sampler"] == "conditional" and a["result"]["worlds"] == 4
    assert a["result"]["candidates"] == len(a["result"]["means"]) == 3
    assert a["result"]["legal_actions"] >= 3
    assert (a["result"]["choice"] == a["result"]["baseline"]) == (
        a["result"]["means"][0] == max(a["result"]["means"])
    )
    order = ["before", "after"] if i % 2 == 0 else ["after", "before"]
    assert [r["version"] for r in item["timed"]] == order + order[::-1]
    for r in [b, *item["timed"]]:
        for k in ("result", "rng", "belief"):
            assert a[k] == r[k]
    times = [
        sum(r[k] for r in item["timed"] if r["version"] == tag)
        for k in ("cpu", "wall")
        for tag in ("before", "after")
    ]
    assert min(times) > 0 and np.isfinite(times).all()
    return dict(
        prefix=fixture["prefix"],
        skipped=fixture["retries"],
        keys=detail["keys"],
        moves=detail["moved"],
        overrides=int(a["result"]["choice"] != a["result"]["baseline"]),
        scored=sum(n for n, _ in [detail["root"], *detail["scores"]]),
        times=times,
        bytes=[a["bytes"], b["bytes"]],
    )


def estimate(rows, seed):
    n = len(rows)
    data = np.asarray([r["times"] + r["bytes"] for r in rows]).reshape(n, 3, 2)
    totals = data.sum(0)
    rng = np.random.default_rng(seed)
    samples = np.zeros((10000, 3, 2))
    for part in range(4 if n == 32 else 1):
        x = data[part::4] if n == 32 else data
        samples += x[rng.integers(0, len(x), size=(10000, len(x)))].sum(1)
    savings = 1 - totals[:, 1] / totals[:, 0]
    ci = np.quantile(1 - samples[:, :, 1] / samples[:, :, 0], [0.025, 0.975], axis=0)
    return dict(
        n=n,
        positions=sum(x["moves"] for x in rows),
        scored=sum(x["scored"] for x in rows),
        keys=sum(x["keys"] for x in rows),
        skipped=sum(x["skipped"] for x in rows),
        overrides=sum(x["overrides"] for x in rows),
        prefix=[min(x["prefix"] for x in rows), max(x["prefix"] for x in rows)],
        cpu=totals[0].tolist(),
        wall=totals[1].tolist(),
        bytes=totals[2].tolist(),
        max_key_bytes=np.max(data[:, 2], axis=0).tolist(),
        saving=dict(zip(["cpu", "wall", "bytes"], np.vstack([savings, ci]).T.tolist(), strict=True)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--pack", type=Path)
    args = ap.parse_args()
    assert __debug__
    names = [f"position-{i:02}.json.gz" for i in range(32)]
    if args.pack:
        blobs = [(args.pack / k).read_bytes() for k in names]
    else:
        with zipfile.ZipFile(args.archive) as z:
            assert z.namelist() == names
            blobs = [z.read(k) for k in names]
    rows = []
    meta = None
    for i, blob in enumerate(blobs):
        item = json.loads(gzip.decompress(blob))
        if meta is None:
            meta = item["meta"]
            assert meta["threads"] == 1 and meta["device"] == "cpu"
            cfg = meta["config"]
            assert cfg["sampler"] == "conditional" and cfg["top_actions"] == 3
            assert cfg["min_worlds"] == cfg["max_worlds"] == 4 and cfg["rollout_kv_cache"]
            assert cfg["rollout_batch_size"] == 12 and cfg["max_rollout_steps"] == 0
            assert cfg["selection"] == "mean" and cfg["value_margin"] == 0
        assert meta == item["meta"]
        rows.append(check(item, i))
    if args.pack:
        with zipfile.ZipFile(args.archive, "x") as z:
            for name, blob in zip(names, blobs, strict=True):
                z.writestr(zipfile.ZipInfo(name), blob)
    report = dict(
        meta=meta,
        all=estimate(rows, 2026122999),
        rounds={4 * j: estimate(rows[j::4], 2026123000 + j) for j in range(4)},
        sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
