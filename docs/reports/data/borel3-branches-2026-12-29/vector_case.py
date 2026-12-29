"""Paired scalar and batched continuations, independent of the regular GPU checks."""

import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from infra.history_artifacts import engine_digest, source_identity

SOURCE = "d14c5a1f5a6f9c1b5c35f6a774a41310a806180fc1575bb04dda8f0eddecc1a5"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"


def command(name, output):
    extras = {
        "branch_many": [
            "--feedback",
            "--plan-branches",
            "--branch-points",
            "4",
            "--finish-share",
            "0.25",
        ],
        "branch_one": [],
    }[name]
    return [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("paired_probe.py")),
        "--output",
        str(output),
        "--tables",
        "8",
        "--updates",
        "5",
        "--arms",
        "early",
        "--verify",
        *extras,
    ]


def main(name):
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    assert torch.cuda.device_count() == 1 and os.environ.get("NVIDIA_TF32_OVERRIDE") is None
    dst = Path("../results") / (name + ".jsonl")
    start = time.time()
    print("start", name, start, torch.__version__, torch.cuda.get_device_name(), flush=True)
    subprocess.run(command(name, dst), check=True)
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).with_name("check_probe.py")), str(dst)], check=True
    )
    assert source_identity()["source_sha256"] == SOURCE
    print("finished", name, time.time() - start, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
