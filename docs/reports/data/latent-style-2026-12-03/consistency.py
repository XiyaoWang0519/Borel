"""Is a direction's style real? Split each arm's deals into even/odd halves and correlate, across
directions, the deviation of each style statistic from the base model (same half). A statistic whose
direction-to-direction differences are just deal noise gives a correlation near 0."""
import json, sys
from collections import defaultdict
import numpy as np
from analyze import stats, KEYS

by = defaultdict(lambda: ([], []))
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["status"] == "ok":
        by[r["arm"]][r["deal"] % 2].append(r)
base = [stats(h) for h in by["base"]]
for alpha in sys.argv[2:]:
    arms = sorted(a for a in by if a.endswith("-a" + alpha))
    dev = np.array([[[stats(by[a][h])[k] - base[h][k] for k in KEYS] for a in arms] for h in (0, 1)])  # half, arm, key
    print(f"\nalpha {alpha}: {len(arms)} directions; per statistic: spread across directions (std of full-sample deviation), split-half correlation")
    full = dev.mean(0)
    for j, k in enumerate(KEYS):
        r = np.corrcoef(dev[0, :, j], dev[1, :, j])[0, 1]
        print(f"  {k:14s} base {np.mean([b[k] for b in base]):7.2f}   range of directions {full[:, j].min():+6.2f} .. {full[:, j].max():+6.2f}   std {full[:, j].std():5.2f}   split-half r {r:+.2f}")
