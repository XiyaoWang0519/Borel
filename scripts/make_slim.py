#!/usr/bin/env python3
"""Copy a history training checkpoint without the parts only training needs.

Keep the actor and critic for evaluation. Omit the opponent population and
leave the required optimizer and RNG entries empty so workers need not
download or deserialize training state. Verify the acting weights on readback
and record both file identities beside the copy. Keep the full file for resuming.

usage: python scripts/make_slim.py FULL.pt SLIM.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "oracle", ROOT / "python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

DROPPED_KEYS = ("population",)
CLEARED_KEYS = ("optimizer", "rng")


def make_slim(full: Path, slim: Path) -> dict:
    import torch

    from eval.history_policy import load_history_policy, load_history_policy_payload
    from infra.history_artifacts import sha256
    from train.ckpt import load_checkpoint

    receipt = slim.with_suffix(".slim.json")
    for path in (slim, receipt):
        if path.exists():
            raise FileExistsError(f"refusing to replace {path}")
    if slim.name.endswith(".actor.pt"):
        raise ValueError("use a .pt output name without the reserved .actor.pt suffix")
    source = full.stat()
    payload = load_checkpoint(full, "cpu")
    full_id = load_history_policy_payload(full, payload).checkpoint_id
    dropped = [key for key in DROPPED_KEYS if key in payload]
    for key in dropped:
        del payload[key]
    for key in CLEARED_KEYS:
        payload[key] = {}
    payload["slim_copy_of_sha256"] = sha256(full)
    # A trainer may atomically replace latest.pt while we read it. The digest
    # and the extracted weights must describe the same generation.
    current = full.stat()
    if (not os.path.samestat(source, current) or source.st_size != current.st_size
            or source.st_mtime_ns != current.st_mtime_ns):
        raise RuntimeError("source checkpoint changed during export")
    with tempfile.TemporaryDirectory(dir=slim.parent) as directory:
        staged = Path(directory) / slim.name
        torch.save(payload, staged)
        record = dict(full=str(full), full_sha256=payload["slim_copy_of_sha256"], slim=str(slim),
                      checkpoint_id=full_id, dropped=dropped, cleared=list(CLEARED_KEYS),
                      updates=payload["progress"]["updates"],
                      decisions=payload["progress"]["decisions"], lineage=payload["lineage"],
                      full_bytes=source.st_size, slim_bytes=staged.stat().st_size)
        del payload
        if load_history_policy(staged).checkpoint_id != full_id:
            raise RuntimeError("acting weights differ between the full file and the copy")
        record["slim_sha256"] = sha256(staged)
        staged_record = Path(directory) / receipt.name
        staged_record.write_text(json.dumps(record, indent=1) + "\n")
        # Link the receipt last. Each link fails if a concurrent exporter won.
        os.link(staged, slim)
        try:
            os.link(staged_record, receipt)
        except OSError:
            if slim.exists() and slim.samefile(staged):
                slim.unlink()
            raise
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("full", type=Path, help="training checkpoint (kept unchanged)")
    parser.add_argument("slim", type=Path, help="copy to write; must not exist")
    args = parser.parse_args(argv)
    print(json.dumps(make_slim(args.full, args.slim), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
