"""Run the fresh, CPU-only test of the next two-checkpoint average."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import time

import torch

from eval.lineage_eval import evaluate
from infra.history_artifacts import engine_digest, source_identity

FROZEN = "3ed61b208ff78255fdbc029358501e0000abd778f44229a1564717d4e1be357a"
INITIAL = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
CURRENT = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"
ROLL = "febd47591b18ddb2d129767f113f88d9ec1da043306dacd18eacc9a981d6fba1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert __debug__ and engine_digest() == ENGINE
    src = source_identity()["source_sha256"]
    assert src == FROZEN or (args.probe and src == INITIAL)
    assert (args.batch == 16 or args.probe) and 0 <= args.start < args.end <= 64
    which = [99] if args.probe else range(args.start, args.end, args.stride)
    for part in which:
        if args.probe:
            output = args.out / f"probe-{src[:6]}-b{args.batch}.json.gz"
        else:
            output = args.out / f"part-{part:02}.json.gz"
        seed = 3295700000 + 1000 * part
        n = 8 if args.probe else 64
        if output.exists():
            with gzip.open(output, "rt") as f:
                old = json.load(f)
                assert old["seed"] == seed and old["deals"] == n and old["candidate_policy_id"] == ROLL
                assert old["baseline_policy_id"] == CURRENT and old["evaluator"]["source_sha256"] == src
            continue
        start, clock = time.monotonic(), time.process_time()
        result = evaluate(args.candidate, args.baseline, n, seed, "cpu", args.batch)
        wall, cpu = time.monotonic() - start, time.process_time() - clock
        assert result["engine_digest"] == ENGINE and result["evaluator"]["source_sha256"] == src
        assert result["candidate_policy_id"] == ROLL and result["baseline_policy_id"] == CURRENT
        assert result["excluded_deals"] == 0 and len(result["duplicates"]["results"]) == n
        for role in ("candidate", "baseline"):
            result[role] = Path(result[role]).name
        result["runtime"] = dict(
            wall_s=wall,
            cpu_s=cpu,
            torch=str(torch.__version__),
            max_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            precision=torch.get_float32_matmul_precision(),
        )
        data = json.dumps(result, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        with output.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))
        print(output.name, hashlib.sha256(data).hexdigest(), round(cpu, 3), round(wall, 2), flush=True)


if __name__ == "__main__":
    main()
