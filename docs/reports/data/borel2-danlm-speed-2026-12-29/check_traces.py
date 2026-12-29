"""Check recorded comparisons without model files. See the report to re-run forward passes."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from recheck import ACTOR, DANLM, ENGINE, MODEL, deals


def pooled(rows):
    total = Counter()
    for item in rows:
        total.update(item["counts"])
    return total


def check():
    assert __debug__
    data = json.loads(gzip.decompress(Path(__file__).with_name("traces.json.gz").read_bytes()))
    traces = data["trace"]
    baseline = data["original"]
    digest = sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
    assert traces["seed"] == 3292490000
    events, opponent = baseline["events"], baseline["opponents"]
    assert len(events) == len(opponent) == len(baseline["outcomes"]) == 8
    assert len(set(data["input_hashes"].values())) == 1
    for name, receipt in traces["results"].items():
        assert receipt["sha256"] == digest and receipt["legs"] == len(events)
        assert receipt["events"] == sum(map(len, events))
        assert receipt["opponent_choices"] == sum(map(len, opponent))
        assert receipt["candidates"] == sum(item[4] for row in events for item in row)
        assert receipt["scored"] == traces["results"]["old"]["scored"]
        assert receipt.get("replays", 0) == 0
    multi = data["multi"]
    spec = deals(3292490800)[:3]
    expected = multi["whole"]["per_deal"]
    for name, report in multi.items():
        assert report["checkpoint_sha256"] == ACTOR and report["policy_id"] == MODEL
        assert report["engine_digest"] == ENGINE and report["danlm_weights_sha256"] == DANLM
        assert report["seed"] == 3292490800 and report["tribute_fraction"] == 0.5
        assert report["evaluator"]["workers"] == (2 if name in ("whole", "cached") else 1)
        assert report["evaluator"].get("danlm_cache", False) == (name == "cached")
        assert report["evaluator"].get("batch_size") == (None if name == "scalar" else 2)
        offset = report.get("deal_offset", 0)
        end = offset + report["deals"]
        assert end <= 3 and report["deals"] == report["scored_deals"] == len(report["per_deal"])
        assert (
            report["deal_set_sha256"]
            == sha256(json.dumps(spec[offset:end], separators=(",", ":")).encode()).hexdigest()
        )
        assert [dict(r, deal=r["deal"] + offset) for r in report["per_deal"]] == expected[offset:end]
        assert (
            sum(leg["decisions"] for r in expected[offset:end] for leg in r["legs"])
            == report["decisions"]
        )
    assert [x["seed"] for x in data["play"]] == [3292492000, 3292492100, 3292492101]
    replay = data["fixtures"]["rows"]
    assert len(replay) == 4 and len({x["kind"] for x in replay}) == 4
    return dict(
        common_trace=digest,
        runs=traces["results"],
        multi_steps=multi["whole"]["decisions"],
        compiled_fixture=pooled(replay),
        max_vs_fixture=max(x["max_mac"] for x in replay),
        games=pooled(data["play"]),
        moves=sum(x["moves"] for x in data["play"]),
        max_vs_full=max(x["error"] for x in data["play"]),
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
