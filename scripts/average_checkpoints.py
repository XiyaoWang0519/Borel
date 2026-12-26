"""Average trusted Borel checkpoints into a new evaluation-only file."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "python"), str(root / "oracle")]

from infra.history_artifacts import sha256
from infra.model_identity import model_digest
from train.borel3 import STAGE as BOREL3
from train.checkpoint_average import build_average
from train.ckpt import save_checkpoint


def average_checkpoints(paths: list[Path], output: Path, *, weights: list[float] | None = None,
                        include_critic: bool | None = None, allow_mixed_lineage: bool = False) -> dict:
    receipt = output.with_suffix(".soup.json")
    if output.name.endswith(".actor.pt") or output.suffix != ".pt":
        raise ValueError("use a .pt output without the reserved .actor.pt suffix")
    for path in (output, receipt):
        if path.exists():
            raise FileExistsError(path)
    payload = build_average(paths, weights=weights, include_critic=include_critic,
                            allow_mixed_lineage=allow_mixed_lineage)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        save_checkpoint(staged, payload)
        if payload["stage"] == BOREL3:
            from train.borel3.ppo import load_actor
            load_actor(staged)
        else:
            from eval.history_policy import load_history_policy
            load_history_policy(staged)
        record = dict(output=str(output), sha256=sha256(staged), lineage=payload["lineage"],
                      engine_digest=payload["run_identity"]["engine_digest"],
                      token_schema=payload["token_schema"], model_digest=model_digest(payload["model"]),
                      include_critic="critic" in payload, method=payload["averaging_method"],
                      averaged_from=payload["averaged_from"])
        staged_record = Path(directory) / receipt.name
        staged_record.write_text(json.dumps(record, indent=2) + "\n")
        os.link(staged, output)
        try:
            os.link(staged_record, receipt)
        except OSError:
            if output.exists() and output.samefile(staged):
                output.unlink()
            raise
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--weights", type=float, nargs="+", help="relative weights in input order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-critic", action=argparse.BooleanOptionalAction,
                        help="default: include only when every input has a critic")
    parser.add_argument("--allow-mixed-lineage", action="store_true")
    args = parser.parse_args(argv)
    record = average_checkpoints(args.checkpoints, args.output, weights=args.weights,
                                 include_critic=args.include_critic,
                                 allow_mixed_lineage=args.allow_mixed_lineage)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
