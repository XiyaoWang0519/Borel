"""Repeat the opening benchmark with 128 deals after moving VecEnv copies inside each block."""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import check_waves
from check_waves import ENGINE, PLAYER, compare, estimate, fingerprint
from runs import order

SOURCES = (
    "95dc8867db9fb25fec783c6cbfdf979ac30fe3f6200393effe03dd7c04787694",
    "9cb4e32c14c9b1bf841821b0f8848e23e9997c0939ba17121633f478004786eb",
)


def plan():
    for seed, cache, after, n in order():
        if n == 32:
            yield seed - 3314200000 + 3318400000, cache, after, 128
    for after in (False, True):
        yield 3312100000, True, after, 256


def verify(row, spec):
    seed, cache, after, n = spec
    assert row["source"] == SOURCES[after] and row["policy"] == PLAYER and row["engine"] == ENGINE
    assert (row["seed"], row["cache"], row["n"]) == (seed, cache, n)
    assert row["torch"] == "2.16.0+cpu" and row["numpy"] == "2.5.5" and row["threads"] == 1
    assert row["deal_hash"] == fingerprint(seed, n)
    assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("peak_kib", "seconds", "wall"))
    assert len(row["widths"]) == n == len(row["picks"])
    digest = hashlib.sha256()
    for k, w in zip(row["picks"], row["widths"], strict=True):
        assert type(k) is type(w) is int and 0 <= k < w and w > 1
        digest.update(k.to_bytes(8, "little"))
    assert digest.hexdigest() == row["fingerprint"]


def run(roots, actor, output):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2600000 * 1024, 2600000 * 1024))
    output.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(check_waves.__file__).with_name("opening.py")
    for i, spec in enumerate(plan()):
        seed, cache, after, n = spec
        dest = output / f"item-{i:02}.json"
        if not dest.exists():
            cmd = [
                sys.executable,
                str(script.resolve()),
                str(actor.resolve()),
                str(dest.resolve()),
                "--size",
                str(n),
                "--seed",
                str(seed),
            ]
            if not cache:
                cmd.append("--no-cache")
            subprocess.run(cmd, env=env, cwd=roots[after], check=True)
        verify(json.loads(dest.read_text()), spec)
        print(i, seed, cache, after, n, flush=True)


def analyze(data):
    assert len(data) == 26
    for item, spec in zip(data, plan(), strict=True):
        verify(item, spec)
    pairs = [sorted(data[k : k + 2], key=lambda r: SOURCES.index(r["source"])) for k in range(0, 26, 2)]
    different = {}
    for a, b in pairs:
        changed = compare(a, b)
        if changed:
            different[str(a["seed"])] = changed
    a, b = pairs.pop()
    fields = ["peak_kib", "seconds", "wall"]
    return dict(
        changed=different,
        development={k: [a[k], b[k]] for k in fields},
        decisions=sum(x["n"] for x, _ in pairs),
        candidates=sum(sum(x["widths"]) for x, _ in pairs),
        widest=max(max(x["widths"]) for x, _ in pairs),
        estimates={k: estimate(pairs, k) for k in fields},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--run", nargs=3, type=Path, metavar=("BEFORE", "AFTER", "PLAYER"))
    args = parser.parse_args()
    assert __debug__
    if args.run:
        if not args.pack:
            parser.error("--run needs --pack")
        run(args.run[:2], args.run[2], args.pack)
    if args.pack:
        data = [json.loads((args.pack / f"item-{i:02}.json").read_text()) for i, _ in enumerate(plan())]
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    result = analyze(data)
    if args.pack:
        with args.archive.open("xb") as dst:
            dst.write(
                gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
            )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
