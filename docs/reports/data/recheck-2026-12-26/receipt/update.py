"""Rebuild the three most recent evaluation points as of the Dec 26 check.

Pass the archived live directory under the Borel 2 kit. No network access.
Store paired score counts, without hands or local paths.
"""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check(live: Path) -> dict:
    common = ("referee", "engine_digest", "seed", "deal_set_sha256", "tribute_fraction",
              "danlm_weights_sha256", "evaluator")
    local = ("checkpoint_id", "policy_id", "source_sha256", "checkpoint_sha256")
    identity, records, arrays = {}, {}, {}
    for u in (9920, 10912, 12028):
        root = live / f"u{u}"
        raw = read(root / "merged.json")
        manifest = read(root / "policy.slim.json")
        assert manifest["updates"] == u and manifest["decisions"] == u * 65536
        assert manifest["slim_sha256"] == raw["checkpoint_sha256"]
        assert manifest["checkpoint_id"] == raw["checkpoint_id"]
        if (root / "policy.pt").is_file():
            with (root / "policy.pt").open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == raw["checkpoint_sha256"]
        if not identity:
            identity = {k: raw[k] for k in common}
        assert all(raw[k] == identity[k] for k in common)
        rows = []
        chunks = sorted(map(read, root.rglob("shard-*.json")), key=lambda x: x["deal_offset"])
        assert len(chunks) == len(raw["shards"]) == 20
        for part in chunks:
            assert part["deal_offset"] == len(rows)
            assert all(part[k] == raw[k] for k in (*local, "engine_digest", "danlm_weights_sha256",
                                                   "seed", "tribute_fraction", "referee"))
            rows.extend(dict(row, deal=row["deal"] + part["deal_offset"]) for row in part["per_deal"])
        assert rows == raw["per_deal"] and len(rows) == raw["scored_deals"] == raw["deals"] == 4000
        legs = np.array([[leg["reward"] for leg in row["legs"]] for row in rows])
        assert legs.shape == (4000, 2)
        assert all(row["scored"] and row["deal"] == i and row["score"] == legs[i].mean()
                   and row["round_wins"] == int((legs[i] > 0).sum()) for i, row in enumerate(rows))
        point = [u, legs.mean(), *raw["levels_per_round_ci95"]]
        assert point == read(root / "point.json") and point in read(live / "public.json")["evals"]
        arrays[u] = legs.sum(1)
        records[u] = dict(point=point, shards=len(chunks), **{k: raw[k] for k in local})
    results = {}
    for u in (9920, 10912):
        counts = Counter((arrays[12028] - arrays[u]).tolist())
        bins = sorted(counts)
        freq = np.array([counts[k] for k in bins])
        draws = np.random.default_rng(20261226).multinomial(4000, freq / 4000, size=20000)
        results[u] = dict(twice_score_difference={k: counts[k] for k in bins},
                          mean=float(freq @ bins / 8000),
                          paired_95=np.quantile(draws @ bins / 8000, [.025, .975]).tolist())
    return dict(common=identity, records=records, u12028_minus=results)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, allow_nan=False))
