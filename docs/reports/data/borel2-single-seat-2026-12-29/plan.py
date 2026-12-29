"""Run in the source tree, with five exported actors in ../inputs/."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import platform
import sys
import time

SOURCE = "9e69b25badd75a605bda2c37495b86a1c3ab2a2be34c97b55a5a5635def2d181"
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
LINEUPS = (
    ("theorem", "lemma", "sketch"),
    ("lemma", "sketch", "theorem"),
    ("sketch", "theorem", "lemma"),
)
PLAYERS = ("theorem", "u16824", "average")
FILES = {
    "average": "17824ad09f6b3cde743ea1d4d25e01c780c4858d41751336ddffb2923d393633",
    "lemma": "e3f49fa3418a6d4a1a9f37290f218ae0672142db1d7ea3b9ec90fe6edbec2aaa",
    "sketch": "6ee9ff34dfffe24e0c2175f3253a5edaf928669eccc9afa8273c3db506311a99",
    "theorem": "4e80cc9e16134f0d9840b499d8f745ac2446a047f19296bd43a0a3cbc4b54a9f",
    "u16824": "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631",
}


def schedule(arm: str, part: int) -> tuple[tuple[str, ...], int, int]:
    if arm == "probe" and part == 0:
        return ("u16824", *LINEUPS[1]), 4, 3292299000
    if arm not in {f"{a}{b}" for a in range(3) for b in range(3)} or part not in range(8):
        raise ValueError((arm, part))
    return (PLAYERS[int(arm[0])], *LINEUPS[int(arm[1])]), 256, 3292200000 + 1000 * part


def check(report: dict, arm: str, part: int) -> None:
    players, n, seed = schedule(arm, part)
    assert report["engine_digest"] == ENGINE and report["source_sha256"] == SOURCE
    assert report["mode"] == "ladder" and report["rules"] == "botzone" and report["level"] == 0
    assert report["pairing"] == "reverse_redeal" and report["tribute"] is False
    assert not report["masked_straights"] and report["seed"] == seed and report["deals"] == n
    recorded = (report["candidate"], report["partner"], *report["opponents"])
    for name, record in zip(players, recorded, strict=True):
        assert record == {"name": name + ".actor.pt", "sha256": FILES[name]}


def run(arm: str, part: int, batch: int, device: str = "cuda") -> None:
    import numpy as np
    import torch
    from eval import ladder
    from eval.paired import deal_scores
    from infra.history_artifacts import engine_digest, source_identity

    assert __debug__
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    if arm != "probe":
        assert device == "cuda" and batch in (128, 64, 32, 16)
    if device == "cuda":
        assert torch.cuda.device_count() == 1 and batch > 0
        torch.cuda.reset_peak_memory_stats()
    else:
        assert device == "cpu" and batch in (0, 3)
    directory = "../results" if device == "cuda" else "../control"
    filename = f"{arm}-{part}" if device == "cuda" else f"cpu-{batch}"
    dest = Path(directory) / f"{filename}.json.gz"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    players, n, seed = schedule(arm, part)
    a, b, x, y = [f"../inputs/{s}.actor.pt" for s in players]
    # Check the effective device and mode of every distinct policy as it loads.
    loaded = []
    load = ladder.load_policy

    def monitored(*args, **kwargs):
        policy = load(*args, **kwargs)
        parameter = next(policy.actor.parameters())
        assert policy.device.type == parameter.device.type == device
        assert parameter.dtype == torch.float32 and not policy.sample
        assert all(
            not t.is_floating_point() or t.dtype == torch.float32 for t in policy.actor.parameters()
        )
        loaded.append((Path(args[0]).stem.split(".")[0], policy.policy_id))
        return policy

    ladder.load_policy = monitored
    stamp = time.time()
    print("start", arm, part, batch, seed, stamp, flush=True)
    try:
        record = ladder.evaluate(a, b, (x, y), n, seed, batch_size=batch or None, device=device)
    finally:
        ladder.load_policy = load
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - stamp
    assert len(loaded) == len(set(players)) and set(dict(loaded)) == set(players)
    check(record, arm, part)
    assert len(deal_scores(record).scores) == n
    assert torch.get_float32_matmul_precision() == "highest"
    record["runtime"] = dict(
        device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        precision=torch.get_float32_matmul_precision(),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        start_utc=stamp,
        seconds=wall,
        allocated_peak=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        reserved_peak=torch.cuda.max_memory_reserved() if device == "cuda" else 0,
        policies=dict(loaded),
    )
    with gzip.open(dest, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
    print("done", arm, part, batch, wall, record["runtime"]["allocated_peak"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
