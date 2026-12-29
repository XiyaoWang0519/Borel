"""Validate widths, choices and deals, then bootstrap pairs within each cache setting."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from runs import AFTER, PARENT, SEED, order

ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
PLAYER = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"


def fingerprint(seed, n):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        deck = [card for card in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[j : j + 27]) for j in range(0, 108, 27)]
        level = rng.randrange(13)
        rows.append([hands, level, [level] * 2, -1, rng.randrange(4), [-1] * 4])
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def check(item, spec):
    seed, cache, after, n = spec
    assert (item["seed"], item["cache"], item["n"]) == (seed, cache, n)
    assert item["policy"] == PLAYER and item["engine"] == ENGINE
    assert item["source"] in (AFTER if after else (PARENT,))
    assert item["torch"] == "2.16.0+cpu" and item["numpy"] == "2.5.5" and item["threads"] == 1
    assert item["deal_hash"] == fingerprint(seed, n)
    assert all(np.isfinite(item[k]) and item[k] > 0 for k in ("seconds", "wall", "peak_kib"))
    assert len(item["widths"]) == len(item["picks"]) == n
    for p, w in zip(item["picks"], item["widths"], strict=True):
        assert type(p) is type(w) is int and 0 <= p < w and w > 1
    assert (
        hashlib.sha256(np.array(item["picks"], dtype="<i8").tobytes()).hexdigest() == item["fingerprint"]
    )


def compare(a, b):
    for k in ("seed", "deal_hash", "cache", "widths"):
        assert a[k] == b[k]
    return [i for i, (x, y) in enumerate(zip(a["picks"], b["picks"], strict=True)) if x != y]


def estimate(records, column):
    x = np.array([[a[column], b[column]] for a, b in records], np.float64)
    assert x.shape == (12, 2)
    rng = np.random.default_rng(SEED)
    picks = rng.integers(6, size=(10000, 2, 6)) + np.arange(2)[None, :, None] * 6
    totals = x[picks].sum((1, 2))
    frac = 1 - totals[:, 1] / totals[:, 0]
    a, b = x.sum(0)
    return dict(
        before=a,
        after=b,
        relative_saved=[1 - b / a, *np.quantile(frac, [0.025, 0.975])],
        paired_range=[min(1 - x[:, 1] / x[:, 0]), max(1 - x[:, 1] / x[:, 0])],
        per_cache_mean=x.reshape(2, 6, 2).mean(1).tolist(),
        peak=x.max(0).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--pack", type=Path, help="Path to the individual benchmark outputs")
    p.add_argument(
        "--control",
        type=Path,
        help="Earlier part-20000.json.gz to check the control, required when packing",
    )
    p.add_argument("--prefix", type=int, help="Check a partial run only")
    args = p.parse_args()
    assert __debug__
    sequence = list(order())
    if args.pack:
        items = [
            json.loads((args.pack / f"wave-{i:02}.json").read_text())
            for i in range(args.prefix or len(sequence))
        ]
    else:
        stored = json.loads(gzip.decompress(args.archive.read_bytes()))
        items = stored["records"]
    for item, spec in zip(items, sequence[: len(items)], strict=True):
        check(item, spec)
    if args.prefix:
        assert len(items) == args.prefix
        print("prefix", len(items))
        return
    assert len(items) == len(sequence) == 25
    pairs = []
    different = {}
    for i in range(12):
        a, b = sorted(items[i * 2 : i * 2 + 2], key=lambda row: row["source"] != PARENT)
        assert a["source"] == PARENT and b["source"] == items[-1]["source"]
        changed = compare(a, b)
        if changed:
            different[a["seed"]] = changed
        pairs.append((a, b))
    big = items[-1]
    if args.pack or args.control:
        if args.control is None:
            p.error("--pack needs --control for the full experiment")
        payload = args.control.read_bytes()
        original = json.loads(gzip.decompress(payload))
        assert original["hash"] == big["deal_hash"] and original["policy"] == big["policy"]
        assert original["engine"] == ENGINE and original["seed"] == big["seed"]
        reference = dict(
            sha256=hashlib.sha256(payload).hexdigest(),
            source=original["source"],
            picks=[row["picks"][0] for row in original["rows"]],
        )
        if not args.pack:
            assert stored["reference"] == reference
    else:
        reference = stored["reference"]
    assert len(bytes.fromhex(reference["sha256"])) == 32
    assert len(reference["picks"]) == big["n"] and all(
        type(pick) is int and 0 <= pick < count
        for pick, count in zip(reference["picks"], big["widths"], strict=True)
    )
    assert reference["source"] == "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
    changes = [
        i for i, (a, b) in enumerate(zip(reference["picks"], big["picks"], strict=True)) if a != b
    ]
    out = dict(
        changes=different,
        questions=sum(a["n"] for a, _ in pairs),
        candidates=sum(sum(a["widths"]) for a, _ in pairs),
        measured={k: estimate(pairs, k) for k in ("peak_kib", "seconds", "wall")},
        large=dict(
            questions=big["n"],
            total=sum(big["widths"]),
            largest=max(big["widths"]),
            peak_kib=big["peak_kib"],
            changes=changes,
        ),
    )
    print(json.dumps(out, allow_nan=False, indent=2))
    if args.pack:
        encoded = json.dumps(
            dict(records=items, reference=reference), allow_nan=False, separators=(",", ":")
        ).encode()
        with args.archive.open("xb") as f:
            f.write(gzip.compress(encoded, mtime=0))


if __name__ == "__main__":
    main()
