"""Merge the shard reports of one head-to-head matchup (h2h.py --deal-offset) into one report."""
import gzip, json, sys
from pathlib import Path
import numpy as np
from eval.duplicate import bootstrap_interval

out_path, shard_paths = Path(sys.argv[1]), sorted(sys.argv[2:])
shards = sorted((json.load(gzip.open(p, "rt")) for p in shard_paths), key=lambda s: s["deal_offset"])
first = shards[0]
offset = 0
for s in shards:
    assert s["deal_offset"] == offset, "shards must tile the deal set without gaps"
    assert all(s[k] == first[k] for k in ("a_sha256", "b_sha256", "seed", "tribute_fraction", "source_sha256"))
    offset += s["deals"]
per_deal = np.concatenate([s["per_deal"] for s in shards])
weights = np.array([s["deals"] for s in shards], float)
mean_of = lambda key: float(np.average([s[key] for s in shards], weights=weights))
def group(key):
    n = sum(s[key]["deals"] for s in shards)
    return {"deals": n, "a_levels_per_round": sum(s[key]["a_levels_per_round"] * s[key]["deals"]
                                                   for s in shards if s[key]["deals"]) / n}
report = {
    "a": first["a"], "a_sha256": first["a_sha256"], "b": first["b"], "b_sha256": first["b_sha256"],
    "deals": int(offset), "seed": first["seed"], "tribute_fraction": first["tribute_fraction"],
    "shard_deal_set_sha256": [s["deal_set_sha256"] for s in shards],
    "a_levels_per_round": float(per_deal.mean()),
    "ci95": list(bootstrap_interval(per_deal.tolist(), first["seed"], 5000)),
    "a_first_out_rate": mean_of("a_first_out_rate"), "a_double_rate": mean_of("a_double_rate"),
    "b_double_rate": mean_of("b_double_rate"),
    "with_tribute": group("with_tribute"), "without_tribute": group("without_tribute"),
    "wall_seconds_per_shard": [round(s["elapsed_seconds"], 1) for s in shards],
    "device": first["device"], "batch_size": first["batch_size"], "shards": len(shards),
    "source_sha256": first["source_sha256"], "per_deal": per_deal.tolist(),
}
with gzip.open(out_path, "wt") as f:
    json.dump(report, f)
print(json.dumps({k: v for k, v in report.items() if k not in ("per_deal", "shard_deal_set_sha256")}, indent=1))
