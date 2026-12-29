"""Measure complete Linux processes for the scalar and batched DanLM arenas."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from infra.history_artifacts import engine_digest, source_identity


def measure(command, env, log):
    with log.open("xb") as f:
        before = time.monotonic()
        with subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        wall = time.monotonic() - before
    if child.returncode:
        raise RuntimeError(f"{log}: exit {child.returncode}")
    return dict(
        wall=wall,
        user=usage.ru_utime,
        system=usage.ru_stime,
        rss_kib=usage.ru_maxrss,
        major_faults=usage.ru_majflt,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("opponent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--combined", action="store_true", help="also evaluate the DanLM cache")
    args = p.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("The timing harness uses Linux wait4 and ru_maxrss units")
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    identity = source_identity()
    if identity["dirty"]:
        raise RuntimeError("Freeze the sources before benchmarking")
    import numpy as np
    import torch

    metadata = dict(
        revision=identity["revision"],
        source=identity["source_sha256"],
        engine=engine_digest(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=1,
        cpu=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        ),
    )
    meta = args.out / "metadata.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n")
    labels = ("scalar", "batch", "cache") if args.combined else ("scalar", "batch")
    orders = list(permutations(labels))
    start = 3292493000 if args.combined else 3292491000
    for group in range(12):
        pair = {}
        for pos, label in enumerate(orders[group % len(orders)]):
            base = args.out / f"{group:02d}-{label}"
            report, receipt = base.with_suffix(".json"), base.with_suffix(".time")
            if not receipt.exists():
                command = [
                    sys.executable,
                    "-m",
                    "eval.danlm.pure_arena",
                    "duplicate",
                    "--checkpoint",
                    str(args.actor.resolve()),
                    "--weights",
                    str(args.opponent.resolve()),
                    "--workers",
                    "1",
                    "--threads",
                    "1",
                    "--seed",
                    str(start + group),
                    "--tribute-fraction",
                    "0.5",
                    "--deals",
                    "8",
                    "--output",
                    str(report),
                ]
                if label != "scalar":
                    command.extend(["--batch-size", "8"])
                if label == "cache":
                    command.append("--danlm-cache")
                perf = measure(command, env, base.with_suffix(".log"))
                perf.update(pos=pos, digest=sha256(report.read_bytes()).hexdigest())
                receipt.write_text(json.dumps(perf) + "\n")
            perf = json.loads(receipt.read_text())
            data = report.read_bytes()
            assert perf["pos"] == pos and perf["digest"] == sha256(data).hexdigest()
            pair[label] = json.loads(data)
            assert pair[label]["source_sha256"] == metadata["source"]
            print(
                group,
                label,
                round(perf["user"] + perf["system"], 2),
                round(perf["wall"], 2),
                perf["rss_kib"],
                flush=True,
            )
        fields = ["per_deal", "deal_set_sha256", "decisions", "danlm_declared_wild_choices"]
        print(
            "unequal fields",
            group,
            {label: [k for k in fields if pair["scalar"][k] != pair[label][k]] for label in labels[1:]},
            flush=True,
        )
    assert source_identity() == identity


if __name__ == "__main__":
    main()
