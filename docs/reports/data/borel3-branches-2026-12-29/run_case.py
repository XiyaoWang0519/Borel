"""Bounded GPU checks from the root of the frozen source tree."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from infra.history_artifacts import engine_digest, source_identity

SOURCE = "e7988135dab4fcf334695e1cc51eae40a972e64eafaed8d296c030a863833034"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
RUNS = {
    "ordinary": [],
    "planning": ["--feedback", "--plan-branches", "--branch-points", "2", "--finish-share", "1"],
    "control": ["--feedback", "--plan-branches", "--branch-points", "0", "--finish-share", "1"],
}
TESTS = {
    "rng": [
        "tests/test_history_model.py::test_cpu_construction_preserves_cuda_rng_state",
        "tests/test_borel3_fast.py::test_critic_replay_reuses_live_weights_and_clears_grads",
    ],
    "candidate": ["tests/test_history_candidate_router.py", "-k", "cuda"],
    "triton": [
        "tests/test_history_candidate_router.py",
        "-k",
        "triton or feedback_tiles or candidate_partials",
    ],
    "grid": ["tests/test_history_grid_kernels.py", "tests/test_history_grid_rollout.py"],
    "snapshot": [
        "tests/test_history_snapshot_batch.py",
        "tests/test_history_snapshot_decoder_kv.py",
        "-k",
        "cuda",
    ],
    "graphs": [
        "tests/test_history_summary_graph.py",
        "tests/test_history_decoder_graph.py",
        "tests/test_history_adam_graph.py",
        "tests/test_history_full_hand_graph.py",
        "tests/test_history_append_graph.py",
        "tests/test_history_rank_graph.py",
    ],
}


def main(name: str) -> None:
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    assert torch.cuda.device_count() == 1 and os.environ.get("NVIDIA_TF32_OVERRIDE") is None
    dst = Path("../results") / (name + ".jsonl")
    mark = time.time()
    print("start", name, mark, torch.__version__, torch.cuda.get_device_name(), flush=True)
    if name in TESTS:
        cmd = [sys.executable, "-m", "pytest", "-v", "--tb=short", "-rs", *TESTS[name]]
        child = subprocess.run(cmd, capture_output=True, text=True)
        report = dict(
            source=SOURCE,
            engine=ENGINE,
            case=name,
            tests=cmd[1:],
            seconds=time.time() - mark,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            status=child.returncode,
            stdout=child.stdout,
            stderr=child.stderr,
        )
        with dst.open("x") as stream:
            print(json.dumps(report), file=stream)
        print(child.stdout[-2500:], child.stderr[-1500:], flush=True)
        print("test_result", child.returncode, flush=True)
        child.check_returncode()
    elif name == "memory":
        subprocess.run(
            [sys.executable, "-u", str(Path(__file__).with_name("memory.py")), "../before.py", str(dst)],
            check=True,
        )
    else:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "bench.borel3_speed",
                "--output",
                str(dst),
                "--tables",
                "8",
                "--updates",
                "4",
                "--arms",
                "fast64",
                "learner",
                "early",
                "--verify",
                *RUNS[name],
            ],
            check=True,
        )
    assert source_identity()["source_sha256"] == SOURCE
    print("finished", name, time.time() - mark, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
