"""Candidate-count distribution under the trained policy (u25792 self-play, greedy)."""
import json, sys, runpy
import numpy as np
import torch
from train import history_model

counts = []
orig = history_model.HistoryActor.candidate_outputs

def hooked(self, state, cand, offsets, **kw):
    c = (offsets[1:] - offsets[:-1]).detach().cpu().numpy()
    counts.append(c.copy())
    return orig(self, state, cand, offsets, **kw)

history_model.HistoryActor.candidate_outputs = hooked
out = sys.argv[1]
sys.argv = ["lineage_eval.py"] + sys.argv[2:]
try:
    runpy.run_module("eval.lineage_eval", run_name="__main__")
except SystemExit:
    pass
c = np.concatenate(counts)
q = [50, 75, 90, 95, 99, 99.9]
res = {
    "decisions": int(len(c)), "mean": float(c.mean()), "max": int(c.max()),
    "quantiles": {str(p): float(np.percentile(c, p)) for p in q},
    "share_le": {str(k): float((c <= k).mean()) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256)},
    "cand_share_from_decisions_gt": {str(k): float(c[c > k].sum() / c.sum()) for k in (16, 32, 64, 128, 256)},
    "sum_c": int(c.sum()), "sum_c2": float((c.astype(np.float64) ** 2).sum()),
    "sum_c2_share_from_gt": {str(k): float((c[c > k].astype(np.float64) ** 2).sum() / (c.astype(np.float64) ** 2).sum()) for k in (32, 64, 128, 256)},
}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
