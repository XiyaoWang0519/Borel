"""Reconcile earlier DanLM games with the frozen same-source runs for Theorem."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from recheck import COMMON, FILES, N, POLICY, columns, deal_check, interval

HISTORICAL = "1f263baa16fd9f62373c8339a5e88f8ffa644d9b03d8ea4f2d5c77241d161de9"
EARLY_ENGINE = "aeb2f156308489f70e69599494237d63f508f707315463f5f304ac80ef2da594"
EARLY_SOURCE = "b4910ec4166966f0dfce951099c4bd905ec1b33e17d6ed6c98c278aad1a946ab"
FAST_SOURCE = "6f4eaa03376c5ff4f079add7154a7d2de27d85a386a68bcae4fae091b1510c57"
ACTOR = dict(
    rolled="65d6ab900ab3fca81d909cc83d41fa90bc57193d1ceb74e1fa0feabe0a93347f",
    Theorem="4e80cc9e16134f0d9840b499d8f745ac2446a047f19296bd43a0a3cbc4b54a9f",
    Lemma="e3f49fa3418a6d4a1a9f37290f218ae0672142db1d7ea3b9ec90fe6edbec2aaa",
    u16824=FILES["u16824"],
)
IDS = dict(
    rolled="febd47591b18ddb2d129767f113f88d9ec1da043306dacd18eacc9a981d6fba1",
    Theorem="1746b28dbdb7198b6d3f26c71291d9f276c913ee89f41f1c4dd2c23519ebc48d",
    Lemma="832e7b61ff94e10349716e1024807dcd87a693a9e4ee240092485e4c51e29a16",
    u16824=POLICY["u16824"],
)


def validate(report: dict, name: str, kinds: list[str], *, earlier: bool = False) -> np.ndarray:
    expected = dict(COMMON, policy_id=IDS[name])
    if earlier:
        expected.update(source_sha256=EARLY_SOURCE, engine_digest=EARLY_ENGINE)
    else:
        expected.update(
            source_sha256=FAST_SOURCE,
            checkpoint_sha256=ACTOR[name],
            evaluator=dict(COMMON["evaluator"], batch_size=8, kv_cache=True, danlm_cache=True),
        )
        assert len(report["shards"]) == 20
        for i, part in enumerate(report["shards"]):
            assert (
                part["deals"] == 200 and part["deal_offset"] == 200 * i and part["elapsed_seconds"] > 0
            )
        assert (
            abs(sum(p["elapsed_seconds"] for p in report["shards"]) - report["elapsed_seconds"]) < 1e-5
        )
    for key, value in expected.items():
        assert report[key] == value, (name, key)
    assert report.get("wild_usage", "all") == "all" and len(report["per_deal"]) == N
    results = np.empty((N, 2, 2), dtype=np.int32)
    wild = 0
    for i, row in enumerate(report["per_deal"]):
        assert row["deal"] == i and row["scored"] is True and row["tribute"] == kinds[i]
        assert len(row["legs"]) == 2
        for side, g in enumerate(row["legs"]):
            assert g["status"] == "ok" and g["failure"] is None and not g["divergences"]
            x, m = g["reward"], g["decisions"]
            assert type(x) is int and 1 <= abs(x) <= 3 and g["round_win"] is (x > 0)
            assert type(m) is int and 0 < m <= 2000
            if not earlier:
                order = g["finish_order"]
                assert all(type(seat) is int for seat in order) and sorted(order) == list(range(4))
                gain = 4 - order.index((order[0] + 2) % 4)
                assert x == (gain if order[0] % 2 == side else -gain)
                count = g["danlm_declared_wild"]
                assert type(count) is int and 0 <= count <= m
                wild += count
            results[i, side] = (x, m)
        assert results[i, :, 0].mean() == row["score"]
        assert int((results[i, :, 0] > 0).sum()) == row["round_wins"]
    assert report["levels_per_round"] == results[:, :, 0].mean()
    assert report["round_win_rate"] == (results[:, :, 0] > 0).mean()
    assert report["decisions"] == results[:, :, 1].sum()
    if not earlier:
        assert report["danlm_declared_wild_choices"] == wild
    return results


def historical(path: Path, kinds: list[str]) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == HISTORICAL
    data = json.loads(gzip.decompress(raw))["danlm"]
    return {k: validate(data[k], k, kinds, earlier=True) for k in ("Theorem", "Lemma")}


def compare(data: dict, archive: Path, cached: Path) -> dict:
    records = json.loads(gzip.decompress(cached.read_bytes()))
    assert len(records) == 2
    now = records[1]
    kinds = [row["tribute"] for row in now["per_deal"]]
    assert [s != "none" for s in kinds] == deal_check()
    old = historical(archive, kinds)
    assert set(data) == {"Theorem"}
    new = validate(now, "u16824", kinds)
    a = columns(new[:, :, 0])
    result = {"u16824": interval(a)}
    for k, record in data.items():
        before = old[k]
        after = validate(record, k, kinds)
        diff = after != before
        b = columns(after[:, :, 0])
        result[k] = dict(
            replay=interval(b),
            u16824_minus=interval(a - b),
            mismatches=dict(
                rewards=int(diff[:, :, 0].sum()),
                decisions=int(diff[:, :, 1].sum()),
                where=np.argwhere(diff.any(2)).tolist(),
            ),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("cached", type=Path)
    p.add_argument("--pack", type=Path, help="parent directory of the theorem merged report")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    if args.pack:
        data = {}
        for name in ("Theorem",):
            r = json.loads((args.pack / name.lower() / "merged.json").read_text())
            r.pop("checkpoint")
            data[name] = r
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    result = compare(data, args.historical, args.cached)
    if args.pack:
        with args.archive.open("xb") as f:
            f.write(
                gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
            )
    print(json.dumps(result, indent=2, allow_nan=False))
