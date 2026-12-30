"""Reproduce from the repository root with the exported actors in ../inputs/."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np


SOURCE = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
POLICIES = {
    "early": "70743253525eff22ff9dde87e7f04e8e37c0be5a7bca4112c90edcef7bd80b97",
    "roll": "febd47591b18ddb2d129767f113f88d9ec1da043306dacd18eacc9a981d6fba1",
    "latest": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
    "late": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "average": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
    "theorem": "1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
}


def schedule(arm: str, part: int) -> tuple[str, str, int, int, int]:
    if part not in range(8):
        raise ValueError(part)
    if arm == "early":
        return "average", "early", 512, 0, 3298100000 + 1000 * part
    if arm == "rollprior":
        return "roll", "late", 512, 0, 3298200000 + 1000 * part
    if arm == "versus":
        return "latest", "average", 512, 0, 3292400000 + 1000 * part
    if arm == "current":
        return "latest", "late", 512, 0, 3291100000 + 1000 * part
    if arm == "latest":
        return "latest", "theorem", 384, 64, 3291200000 + 1000 * part
    if arm == "direct":
        return "average", "late", 512, 0, 3291100000 + 1000 * part
    if arm in ("late", "average"):
        return arm, "theorem", 384, 64, 3291200000 + 1000 * part
    raise ValueError(arm)


def run(arm: str, part: int, batch: int) -> None:
    import torch
    from eval.lineage_eval import evaluate
    from infra.history_artifacts import engine_digest, source_identity

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.is_available() and torch.get_float32_matmul_precision() == "highest"
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    a, b, deals, matches, seed = schedule(arm, part)
    dest = Path("../results") / f"{arm}-{part}.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    stamp = time.time()
    print("start", arm, part, batch, seed, stamp, flush=True)
    torch.cuda.reset_peak_memory_stats()
    record = evaluate(
        f"../inputs/{a}.actor.pt",
        f"../inputs/{b}.actor.pt",
        deals,
        seed,
        "cuda",
        batch,
        match_pairs=matches,
    )
    torch.cuda.synchronize()
    wall = time.time() - stamp
    assert record["candidate_policy_id"] == POLICIES[a] and record["baseline_policy_id"] == POLICIES[b]
    assert record["excluded_deals"] == 0 and record["deals"] == deals
    assert record["engine_digest"] == ENGINE and record["evaluator"]["source_sha256"] == SOURCE
    assert len(record.get("full_matches", {}).get("pairs", [])) == matches
    assert torch.get_float32_matmul_precision() == "highest"
    record["runtime"] = dict(
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        precision=torch.get_float32_matmul_precision(),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        start_utc=stamp,
        seconds=wall,
        allocated_peak=torch.cuda.max_memory_allocated(),
        reserved_peak=torch.cuda.max_memory_reserved(),
    )
    with gzip.open(dest, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
    print("done", arm, part, record["runtime"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
