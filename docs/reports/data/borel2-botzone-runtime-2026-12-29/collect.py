"""Pack the original, machine-local runs. Offline verification uses recheck.py."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from split_trials import requests


def rows(path: Path) -> list:
    return [json.loads(line) for line in (path / "runs.jsonl").read_text().splitlines()]


def traces(directory: Path) -> list:
    examples = []
    for record in rows(directory / "parity-rank"):
        group = directory / record["group"]
        raw = (directory / "parity-rank" / record["raw"]).read_bytes()
        (old,) = [r for r in rows(group) if r["raw"] == record["reference"]]
        assert raw == (group / record["reference"]).read_bytes()
        assert old["trace"] == record["trace"] and old["response"] == record["response"]
        assert hashlib.sha256(raw).hexdigest() == old["trace"][1]
        assert not old["debug"].get("notes") and not record["debug"].get("notes")
        item = {
            k: record[k] for k in ("group", "model", "idx", "runtime", "response", "trace", "script_sha")
        }
        if record["group"] == "boundary-1":
            rejected = json.loads((group / "rejected.json").read_text())
            item["case"] = json.loads((group / "config.json").read_text())["inputs"]["100"]
            item["other_trace"] = rejected["trace"]
            item["other_response"] = rejected["response"]
            item["matrix"] = [
                base64.b64encode(b).decode() for b in (raw, (group / "rejected-comboC.f32").read_bytes())
            ]
        examples.append(item)
    return examples


def trajectories(base: Path) -> list:
    results = []
    for number in (2, 3, 4):
        report = json.loads((base / f"real-{number}.json").read_text())
        report["report"]["weights"] = Path(report["report"]["weights"]).name
        with gzip.open(base / f"real-{number}.rows.json.gz") as stream:
            report["rows"] = json.load(stream)
        results.append(report)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.work / "borel2-botzone-20261229"
    extra = args.work / "botzone-speed2-20261229"
    pairs = {}
    for key in ("cold", "combo", "rank"):
        subdir = base / f"paired-{key}"
        pairs[key] = dict(inputs=json.loads((subdir / "inputs.json").read_text()), runs=rows(subdir))
    data = dict(packets=list(requests()), pairs=pairs, judge=trajectories(base), extra=traces(extra))
    packed = args.work / "botzone-packed-20261229"
    for key in ("trials", "confirm"):
        directory = packed / key
        pairs[key] = dict(
            inputs=json.loads((directory / "inputs.json").read_text()), runs=rows(directory)
        )
    data["weights"] = [
        json.loads(s) for s in (packed / "log/weights-verified.jsonl").read_text().splitlines()
    ]
    with gzip.open(args.output, "xt") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
