"""Recheck the matched decline estimates with all archived evaluations.

Run from the repository root with Python 3.12 and NumPy. Pass the historical
.work directory as the only argument. The live index may include newer rows.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

DATA = Path("docs/reports/data")


def read(path: Path) -> dict:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        return json.load(stream)


def historical_points(work: Path) -> dict:
    live = work / "borel2-formal-20261221/live"
    ref = read(DATA / "borel2-swings-2026-12-25.json")
    groups = ref["series"]
    pts = read(live / "public.json")["evals"]
    index = {}
    n = m = 0
    for name, series in groups.items():
        by_update = index[name] = {}
        for p in series["points"]:
            u = p["update"]
            is_b2 = name == "Borel 2"
            path = (live / f"u{u}/merged.json" if is_b2 else
                    work / f"lemma-theorem-curve-2026-12-09/{name.lower()}-{u}.json.gz")
            raw = read(path)
            n += 1
            assert raw["deals"] == raw["scored_deals"] == 4000
            for key in ("deal_set_sha256", "danlm_weights_sha256"):
                assert raw[key] == ref[key]
            val = np.array([[leg["reward"] for leg in d["legs"]] for d in raw["per_deal"]])
            assert val.shape == (4000, 2)
            for i, d in enumerate(raw["per_deal"]):
                assert d["deal"] == i and d["score"] == val[i].mean()
                assert all(l["round_win"] == (l["reward"] > 0) for l in d["legs"])
            counts = [(val == i).sum() for i in (-3,-2,-1,1,2,3)]
            assert counts == p["counts_minus3_minus2_minus1_plus1_plus2_plus3"]
            assert val.mean() == raw["levels_per_round"] and abs(val.mean()-p["net"][0]) < .000006
            by_update[u] = val.mean(1)
            if not is_b2:
                continue
            rec = read(path.parent / "policy.slim.json")
            assert rec["updates"] == u and rec["decisions"] == u * 65536
            assert rec["slim_sha256"] == raw["checkpoint_sha256"]
            assert rec["checkpoint_id"] == raw["checkpoint_id"]
            point = [u, val.mean(), *raw["levels_per_round_ci95"]]
            assert point == read(path.parent / "point.json") == next(e for e in pts if e[0] == u)
            pattern = "actions/*/borel2-shard-*/shard-*.json" if len(raw["shards"]) == 20 else "shard-*.json"
            shards = list(path.parent.glob(pattern))
            assert len(shards) == len(raw["shards"])
            rows = []
            m += len(shards)
            for seg in sorted(map(read, shards), key=lambda r: r["deal_offset"]):
                for key in ("engine_digest", "checkpoint_sha256", "policy_id", "danlm_weights_sha256",
                            "source_sha256", "referee", "seed", "tribute_fraction"):
                    assert seg[key] == raw[key]
                assert seg["deal_offset"] == len(rows)
                rows.extend(dict(x, deal=x["deal"] + seg["deal_offset"]) for x in seg["per_deal"])
            assert rows == raw["per_deal"]
    out = dict(points=n, borel2_points=len(index["Borel 2"]), shards=m, comparisons=[])
    extra_paths = {
        7688: DATA / "tiers-2026-12-08/danlm-lemma-u7688-4000.json.gz",
        4588: work / "velocity-bplus-2026-12-07/eval/u4588/danlm-bplus-u4588-4000.json",
    }
    for t, f in extra_paths.items():
        raw = read(f)
        for key in ("deal_set_sha256", "danlm_weights_sha256"):
            assert raw[key] == ref[key]
        index["Lemma"][t] = [d["score"] for d in raw["per_deal"]]
    # The source gives the matched grid but no exclusion rule. Keep exactly
    # that grid, then add observations. On ties take the earlier update.
    wt = np.random.default_rng(25).multinomial(4000, np.full(4000, 1/4000), size=2000) / 4000
    original = groups["Lemma"]["matched_updates"]
    for slots in [original, sorted(original+[7688]), sorted(original+[5456]), sorted(index["Lemma"])]:
        results, samples = {}, {}
        for name, src in index.items():
            u = [min(sorted(src), key=lambda x: abs(x-v)) for v in slots]
            if slots == original:
                assert u == groups[name]["matched_updates"]
            vals = np.array([src[i] for i in u]).T
            results[name] = -np.minimum(np.diff(vals.mean(0)), 0).sum()
            samples[name] = -np.minimum(np.diff(wt @ vals, axis=1), 0).sum(1)
        diff = results["Borel 2"] - results["Lemma"]
        ci = np.quantile(samples["Borel 2"] - samples["Lemma"], [.025, .975])
        out["comparisons"].append(dict(lemma_updates=slots, borel2_minus_lemma=float(diff),
                                       paired_95=ci.tolist()))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    print(json.dumps(historical_points(parser.parse_args().work), indent=2, allow_nan=False))
