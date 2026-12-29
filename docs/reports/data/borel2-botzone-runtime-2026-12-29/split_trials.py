"""Compare two versions of the split Botzone player on the same opening requests.

From the repository root, pass the legacy Python executable, two directories
of packages, and a fresh output directory. Each input directory contains
plain/, compact/ and theorem/, each with bot.py and data/ from --split.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import time

MODELS = {"plain": "d1d1f7df3624", "compact": "d1d1f7df3624", "theorem": "e7514b1a9ade"}
TRACE = """
import hashlib
orig = package.numpy_actor.NumpyHistoryActor.candidate_logits
def _record(self, *args, **kwargs):
    scores = orig(self, *args, **kwargs)
    assert scores.dtype == package.bot.np.float32 and package.bot.np.isfinite(scores).all()
    sys.stderr.write("Scores %d %s\\n" % (len(scores), hashlib.sha256(scores.tobytes()).hexdigest()))
    return scores
package.numpy_actor.NumpyHistoryActor.candidate_logits = _record
"""


def requests():
    from eval.botzone.mirror import rebuild
    from eval.botzone.protocol import RoundLog

    rng = random.Random(2026122902)
    for i in range(12):
        deal = {
            "stage": "deal",
            "deliver": rng.sample(range(108), 27),
            "your_id": 0,
            "global": {"level": "2", "first": -1, "last": -1, "tribute": 0},
        }
        turns = [deal, {"stage": "play", "history": [{}] * 4, "done": [], "pass_on": -1}]
        n = len(rebuild(RoundLog.from_turns(turns, [[]])).state.legal_actions())
        yield "ordinary", i, n, turns
    with gzip.open("docs/reports/data/theorem-memory-2026-12-14.json.gz") as stream:
        rows = json.load(stream)["tails"]["rows"]
    assert len(rows) == 23
    for i, row in enumerate(rows):
        yield "tail" if i < 20 else "synthetic", i, row["choices"], row["requests"]


def run(python: Path, script: Path, request: dict, model: str, n: int, trace: bool) -> dict:
    args = [python, "-I", "bot.py"]
    if trace:
        text = script.read_text()
        marker = "from collections import ChainMap"
        start = text.rindex(marker if marker in text else "from contextlib import ExitStack")
        args = [python, "-I", "-c", "__file__='bot.py'\n" + text[:start] + TRACE + text[start:]]
    env = os.environ.copy()
    env.pop("OPENBLAS_CORETYPE", None)
    env["OPENBLAS_VERBOSE"] = "2"
    started = time.perf_counter()
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = subprocess.run(
        args,
        cwd=script.parent,
        env=env,
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=90,
    )
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.perf_counter() - started
    cpu = (end.ru_utime - start.ru_utime) + (end.ru_stime - start.ru_stime)
    if result.returncode:
        raise RuntimeError(f"{script} returned {result.returncode}: {result.stderr[-1200:]}")
    item = json.loads(result.stdout)
    debug = json.loads(item["debug"])
    assert not debug.get("notes") and debug.get("checkpoint") == MODELS[model], debug
    (core,) = [line.split(": ")[1] for line in result.stderr.splitlines() if line.startswith("Core: ")]
    row = dict(response=item["response"], core=core)
    if trace:
        (line,) = [s for s in result.stderr.splitlines() if s.startswith("Scores ")]
        _, count, sha = line.split()
        assert int(count) == n
        row["sha256"] = sha
    else:
        row.update(cpu=round(cpu, 6), wall=round(wall, 6), hwm=debug["VmHWM"], peak=debug["VmPeak"])
    return row


def identify(script: Path) -> dict:
    files = sorted((script.parent / "data").glob("*.npz"))
    assert len(files) == 8
    return {
        p.name: [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()] for p in files + [script]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    packets = list(requests())
    scripts = {m: [folder / m / "bot.py" for folder in (args.before, args.after)] for m in args.models}
    identities = {m: [identify(s) for s in pair] for m, pair in scripts.items()}
    args.output.mkdir()
    (args.output / "inputs.json").write_text(json.dumps(identities, indent=2) + "\n")
    with (args.output / "runs.jsonl").open("x") as log:
        for rep in range(args.repeats + 1):
            trace = rep == args.repeats
            order = list(range(len(packets)))
            if rep % 2:
                order.reverse()
            for ix in order:
                kind, index, n, turns = packets[ix]
                request = dict(requests=turns, responses=[[]])
                for mi, model in enumerate(args.models):
                    first = (ix + rep + mi) % 2
                    rows = [None, None]
                    for i in (first, 1 - first):
                        rows[i] = run(args.python.resolve(), scripts[model][i], request, model, n, trace)
                    old, new = rows
                    record = dict(
                        kind=kind,
                        index=index,
                        n=n,
                        model=model,
                        trace=trace,
                        rep=rep,
                        first=first,
                        old=old,
                        new=new,
                    )
                    print(json.dumps(record, separators=(",", ":")), file=log, flush=True)
                    print(rep, kind, index, n, model, old.get("cpu"), new.get("cpu"), flush=True)
                    assert old["core"] == new["core"] and old["response"] == new["response"], record
                    if trace:
                        assert old["sha256"] == new["sha256"], record
    assert identities == {m: [identify(s) for s in pair] for m, pair in scripts.items()}


if __name__ == "__main__":
    main()
