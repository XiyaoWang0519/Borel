"""Average trusted Borel checkpoints into a new evaluation-only file."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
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


def recent_checkpoints(live_dir: Path, count: int) -> dict[int, Path]:
    """Return the newest live policies in ascending update order."""
    if count < 2:
        raise ValueError("--auto-recent needs at least two checkpoints")
    candidates = {}
    for path in live_dir.glob("u*/policy.pt"):
        match = re.fullmatch(r"u([0-9]+)", path.parent.name)
        if match:
            update = int(match[1])
            if update in candidates:
                raise ValueError(f"duplicate live update {update}")
            candidates[update] = path
    if len(candidates) < count:
        raise ValueError(f"{live_dir}: found {len(candidates)} live policies, need {count}")
    return {u: candidates[u] for u in sorted(candidates)[-count:]}


def average_checkpoints(paths: list[Path], output: Path, *, weights: list[float] | None = None,
                        include_critic: bool | None = None, allow_mixed_lineage: bool = False,
                        expected_updates: list[int] | None = None) -> dict:
    receipt = output.with_suffix(".soup.json")
    if output.name.endswith(".actor.pt") or output.suffix != ".pt":
        raise ValueError("use a .pt output without the reserved .actor.pt suffix")
    for path in (output, receipt):
        if path.exists():
            raise FileExistsError(path)
    payload = build_average(paths, weights=weights, include_critic=include_critic,
                            allow_mixed_lineage=allow_mixed_lineage)
    if expected_updates is not None:
        actual = [item["updates"] for item in payload["averaged_from"]]
        if actual != expected_updates:
            raise ValueError(f"live directory updates {expected_updates} disagree with payloads {actual}")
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
        record = dict(stage=payload["stage"], output=str(output), sha256=sha256(staged), lineage=payload["lineage"],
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
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--auto-recent", type=int, metavar="N", help="use the newest N live policies")
    parser.add_argument("--live-dir", type=Path, help="directory containing u<update>/policy.pt")
    parser.add_argument("--print-eval-commands", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weight-scheme", choices=("uniform", "linear"), default="uniform",
                       help="linear uses 1, 2, ... in input order")
    group.add_argument("--weights", type=float, nargs="+", help="relative weights in input order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-critic", action=argparse.BooleanOptionalAction,
                        help="default: include only when every input has a critic")
    parser.add_argument("--allow-mixed-lineage", action="store_true")
    args = parser.parse_args(argv)
    paths = args.checkpoints
    updates = None
    if (args.auto_recent is None) != (args.live_dir is None):
        parser.error("use --auto-recent and --live-dir together")
    if args.auto_recent is not None:
        if paths:
            parser.error("choose explicit checkpoints or --auto-recent")
        try:
            recent = recent_checkpoints(args.live_dir, args.auto_recent)
        except ValueError as exc:
            parser.error(str(exc))
        paths, updates = list(recent.values()), list(recent)
    elif len(paths) < 2:
        parser.error("provide at least two checkpoints or use --auto-recent")
    weights = args.weights
    if args.weight_scheme == "linear":
        weights = list(range(1, len(paths) + 1))
    record = average_checkpoints(paths, args.output, weights=weights,
                                 include_critic=args.include_critic, expected_updates=updates,
                                 allow_mixed_lineage=args.allow_mixed_lineage)
    print(json.dumps(record, indent=2))
    if args.print_eval_commands:
        if record["stage"] == BOREL3:
            print("Use the Borel 3 actor loader for this checkpoint.", file=sys.stderr)
            return 0
        sources = record["averaged_from"]
        newest = max(sources, key=lambda item: item["updates"]) if all(
            isinstance(item["updates"], int) for item in sources) else sources[-1]
        print(shlex.join([sys.executable, "-m", "eval.lineage_eval", "--candidate", str(args.output),
                          "--baseline", newest["path"], "--output", str(args.output.with_suffix(".vs-latest.json"))]))
        print(shlex.join(["scripts/eval_danlm.sh", str(args.output), str(args.output.with_suffix(".danlm.json"))]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
