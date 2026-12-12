#!/usr/bin/env python3
"""Copy a history training checkpoint without the parts only training needs.

A full checkpoint is several hundred MB, most of it the stored opponent
population. Every evaluation worker loads the whole file, so a dozen workers
would briefly need tens of GB. This writes a copy without ``population`` (the
loader requires the optimizer and rng entries, so they stay). The acting
weights are untouched: the script checks that the evaluation loader gives both
files the same weight identity (``checkpoint_id``) and writes a small record
next to the copy. Keep the full file for resuming.

usage: python scripts/make_slim.py FULL.pt SLIM.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "oracle", ROOT / "python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

DROPPED_KEYS = ("population",)


def make_slim(full: Path, slim: Path) -> dict:
    import torch

    from eval.policies import load_policy
    from infra.history_artifacts import sha256
    from train.history_model import load_checkpoint

    if slim.exists():
        raise FileExistsError(f"refusing to replace {slim}")
    payload = load_checkpoint(full, "cpu")
    dropped = [key for key in DROPPED_KEYS if key in payload]
    kept = {key: value for key, value in payload.items() if key not in dropped}
    kept["slim_copy_of_sha256"] = sha256(full)
    torch.save(kept, slim)
    full_id = load_policy(str(full)).checkpoint_id
    if load_policy(str(slim)).checkpoint_id != full_id:
        slim.unlink()
        raise RuntimeError("acting weights differ between the full file and the copy")
    record = dict(full=str(full), full_sha256=kept["slim_copy_of_sha256"], slim=str(slim),
                  slim_sha256=sha256(slim), checkpoint_id=full_id, dropped=dropped,
                  updates=payload["progress"]["updates"],
                  decisions=payload["progress"]["decisions"], lineage=payload["lineage"],
                  full_bytes=full.stat().st_size, slim_bytes=slim.stat().st_size)
    slim.with_suffix(".slim.json").write_text(json.dumps(record, indent=1) + "\n")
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
