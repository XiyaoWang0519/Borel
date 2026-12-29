"""Time a fresh legacy interpreter from start through exit, with per-round and score evidence."""

from __future__ import annotations
import argparse
from base64 import b64encode
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import time
import zlib

MODES = ("full", "skip", "board", "feedback")
ACTOR = "38b0c8079f2d8048101d2fc4e7edf87a433c96a596ea13a8811caa59eab2682b"
BOT = "292f4491420ebcdbf9e66eba829dd57e20a32aacd149f787d80f9a06233c2059"

TRACE = """
from hashlib import sha256
import json
import platform
import numpy as np
ns = package.numpy_actor
reads = []
read = ns._Weights.__getitem__
def track(w, name):
    if name.startswith("candidate_router.rounds.") and name.endswith(".weight"):
        reads.append(name)
    return read(w, name)
ns._Weights.__getitem__ = track
original = ns.NumpyHistoryActor.candidate_logits
def traced(self, *args, **kwargs):
    assert self.router_rounds == 6 and self.router_block == 256 and not self.grid_layers
    logits = original(self, *args, **kwargs)
    assert logits.dtype == np.float32 and np.isfinite(logits).all()
    np.save(os.environ["SCORES_PATH"], logits, allow_pickle=False)
    fields = ["k_proj_x", "board_ffn.0", "q_proj_x", "cand_ffn.0"]
    calls = [[reads.count("candidate_router.rounds.%d.%s.weight" % (t, name))
              for name in fields] for t in range(6)]
    print("WIDE " + json.dumps(dict(matrix=sha256(args[1].tobytes()).hexdigest(),
          digest=sha256(logits.tobytes()).hexdigest(), calls=calls,
          best=int(logits.argmax()), n=len(logits), numpy=np.__version__, python=platform.python_version())),
          file=sys.stderr)
    return logits
ns.NumpyHistoryActor.candidate_logits = traced
"""


def expected(mode):
    regular = [1, 1, 1, 1]
    special = dict(full=regular, skip=[0, 0, 0, 0], board=[1, 1, 0, 0], feedback=[1, 1, 1, 0])[mode]
    return [special if t in (2, 3) else regular for t in range(6)]


def compressed(source):
    return b64encode(zlib.compress(source.encode(), 9)).decode()


def program(bot, actor, mode):
    assert sha256(actor.encode()).hexdigest() == ACTOR
    assert sha256(bot.encode()).hexdigest() == BOT
    assert mode in MODES and bot.count(compressed(actor)) == 1

    def edit(source, before, after):
        assert source.count(before) == 1
        return source.replace(before, after)

    code = actor
    if mode == "skip":
        old = "        for t in range(self.router_rounds):"
        code = edit(code, old, old + "\n            if t in (2, 3):\n                continue")
    elif mode == "board":
        old = "            # Feedback reads the gated board:"
        code = edit(
            code,
            old,
            "            if t in (2, 3):\n                b = b_next\n                continue\n" + old,
        )
    elif mode == "feedback":
        old = 'first, second = dense(p + ".cand_ffn.0"), dense(p + ".cand_ffn.2")'
        code = edit(code, old, "if t not in (2, 3):\n                " + old)
        old = 'x_new = x_mid + ffn(norm(x_mid, p + ".ln_x3"), first, second)'
        code = edit(code, old, "x_new = x_mid if t in (2, 3) else " + old.split(" = ")[1])
        old = "del q_proj, out_proj, first, second"
        code = edit(
            code,
            old,
            "del q_proj, out_proj\n            if t not in (2, 3):\n                del first, second",
        )
    compile(code, "numpy_actor", "exec")
    code = edit(bot, compressed(actor), compressed(code))
    offset = code.rindex("from contextlib import ExitStack")
    return "__file__='bot.py'\n" + code[:offset] + TRACE + code[offset:]


def old_rows():
    with gzip.open("docs/reports/data/theorem-memory-2026-12-14.json.gz") as f:
        rows = json.load(f)["tails"]["rows"]
    assert len(rows) == 23
    return rows


def order(stage, alt, n):
    if stage == "old":
        rng = random.Random(2026122990)
        for _ in range(n):
            seq = list(MODES)
            rng.shuffle(seq)
            yield seq
    else:
        for i in range(n):
            yield [alt, "full"] if i % 2 else ["full", alt]


def trial(python, path, item, tag, script, target):
    file = target.with_suffix(".json")
    if file.is_file():
        print("existing", file.name, flush=True)
        return
    payload = json.dumps(dict(requests=item["requests"], responses=[[]])) + "\n"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_CORETYPE="Haswell",
        OPENBLAS_VERBOSE="2",
        SCORES_PATH=str(target.with_suffix(".npy")),
    )
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    begin = time.monotonic()
    proc = subprocess.run(
        [str(python), "-IB", "-c", script],
        cwd=path,
        env=env,
        text=True,
        capture_output=True,
        input=payload,
        timeout=240,
    )
    wall = time.monotonic() - begin
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = end.ru_utime - start.ru_utime + end.ru_stime - start.ru_stime
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1050:])
    answer = json.loads(proc.stdout)
    debug = json.loads(answer["debug"])
    assert debug["checkpoint"] == "e7514b1a9ade" and not debug.get("notes")
    assert "Core: Haswell" in proc.stderr
    (row,) = [json.loads(s[5:]) for s in proc.stderr.splitlines() if s.startswith("WIDE ")]
    assert row["n"] == item["choices"] and row["calls"] == expected(tag)
    assert row["python"] == "3.6.5" and row["numpy"] == "1.19.5"
    if "matrix" in item:
        assert row["matrix"] == item["matrix"]
    row.update(
        tag=tag,
        wall=wall,
        cpu=cpu,
        peak=debug["VmHWM"],
        response=answer["response"],
        core="Haswell",
        checkpoint=debug["checkpoint"],
        script=sha256(script.encode()).hexdigest(),
    )
    with file.open("x") as dest:
        json.dump(row, dest, allow_nan=False)
    print(file.name, row["n"], round(cpu, 3), row["peak"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draw", type=Path)
    parser.add_argument("--alt", choices=MODES[1:])
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    assert __debug__ and bool(args.draw) == bool(args.alt)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage = "new" if args.draw else "old"
    actor = Path("eval/botzone/numpy_actor.py").read_text()
    code = {k: program((args.package / "bot.py").read_text(), actor, k) for k in MODES}
    rows = old_rows()
    if args.draw:
        for k in ("full", args.alt):
            trial(args.python, args.package, rows[0], k, code[k], out / f"warm-{k}")
        rows = json.loads(args.draw.read_bytes())["rows"]
    for i, seq in enumerate(order(stage, args.alt, len(rows))):
        if args.stop is not None and i >= args.stop:
            break
        for j, k in enumerate(seq):
            trial(args.python, args.package, rows[i], k, code[k], out / f"{i:03d}-{j}-{k}")


if __name__ == "__main__":
    main()
