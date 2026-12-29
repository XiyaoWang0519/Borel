"""Paired opening benchmark. Run with two source packs and the same verified Python extension."""

import argparse
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys

SEED = 2026122964
PARENT = "54924d7abae4527e56006c8c4ebffc9acd093fa630fa1bc8f9e9a994a4d6e9d2"
AFTER = (
    "4ce876685f8424cb014b98212c5738eb9386d903157ef87ab818bc8863b806c9",
    "29eb8faa9239276ddb537f17f825641fe54116817dfbb351dc175b1c02437dad",
)


def order():
    rng = random.Random(SEED)
    for j in range(2):
        schedule = [False, True] * 3
        rng.shuffle(schedule)
        for i, reverse in enumerate(schedule):
            seed = 3314200000 + 1000 * (j * 6 + i)
            for after in (reverse, not reverse):
                yield seed, not bool(j), after, 32
    yield 3312100000, True, True, 256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "before", "after", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assert __debug__
    resource.setrlimit(resource.RLIMIT_AS, (3000000 * 1024, 3000000 * 1024))
    sources = [args.before.resolve(), args.after.resolve()]
    args.output.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for i, (seed, cache, after, n) in enumerate(order()):
        out = (args.output / f"wave-{i:02}.json").resolve()
        if not out.exists():
            command = [
                sys.executable,
                str(Path(__file__).with_name("opening.py").resolve()),
                str(args.weights.resolve()),
                str(out),
                "--size",
                str(n),
                "--seed",
                str(seed),
            ]
            if not cache:
                command.append("--no-cache")
            subprocess.run(command, cwd=sources[after], env=env, check=True)
        record = json.loads(out.read_text())
        assert record["source"] in (AFTER if after else (PARENT,))
        assert (record["seed"], record["cache"], record["n"]) == (seed, cache, n)
        print(i, seed, cache, after, n, flush=True)


if __name__ == "__main__":
    main()
