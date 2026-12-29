"""Check the inputs, full GPU run and independent probes before interpreting the ladder contrasts."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from plan import ENGINE, FILES
from recheck import POLICY, analyze, read


def check(archive):
    root = Path(__file__).resolve().parent
    actors = json.loads((root / "actors.json").read_text())
    assert len(actors) == len(FILES)
    assert {a["name"]: a["sha256"] for a in actors} == FILES
    assert {a["name"]: a["policy"] for a in actors} == POLICY
    for a in actors:
        assert (
            a["progress"]["updates"]
            == dict(sketch=36000, lemma=68722, theorem=68722, u16824=16824, average=16120)[a["name"]]
        )
        assert a["wild"] == "all" and a["tribute"] == "heuristic"
        if a["name"] in {"u16824", "average"}:
            assert a["engine"] == ENGINE
    reports = read(archive)
    checks = analyze(reports, verify_only=True)
    assert checks["checks"] == dict(cpu_pairs_checked=4, gpu_pairs_checked=4, unequal_legs=[])
    assert checks["complete"] == list(range(8)) and not checks["incomplete"]
    assert checks["distinct_deals"] == 4104
    probe = reports["probe-0"]
    with gzip.open(root / "repeat.json.gz") as f:
        repeat = json.load(f)
    fields = set(probe) - {"runtime"}
    assert set(repeat) == set(probe)
    for key in fields:
        assert repeat[key] == probe[key], key
    for key in (
        "gpu",
        "device",
        "precision",
        "nvidia_tf32_override",
        "torch",
        "python",
        "cuda",
        "numpy",
        "policies",
    ):
        assert repeat["runtime"][key] == probe["runtime"][key]
    runtime = []
    moves = Counter()
    for key, report in reports.items():
        if len(key.split("-")[0]) != 2:
            continue
        run = report["runtime"]
        assert report["evaluator"]["batch_size"] == 128
        for field in (
            "gpu",
            "device",
            "precision",
            "nvidia_tf32_override",
            "torch",
            "python",
            "cuda",
            "numpy",
        ):
            assert run[field] == probe["runtime"][field]
        runtime.append(run)
        for row in report["duplicates"]["results"]:
            for game in ("first", "swapped"):
                moves[key[0]] += row[game]["decisions"]
    assert len(runtime) == 72
    return dict(
        checks=checks["checks"],
        runtime={
            k: probe["runtime"][k] for k in ("gpu", "precision", "python", "torch", "cuda", "numpy")
        },
        decisions_by_candidate=dict(sorted(moves.items())),
        measured_seconds=sum(r["seconds"] for r in runtime),
        allocated_peak=max(r["allocated_peak"] for r in runtime),
        reserved_peak=max(r["reserved_peak"] for r in runtime),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    assert __debug__
    print(json.dumps(check(args.archive), allow_nan=False, indent=2))
