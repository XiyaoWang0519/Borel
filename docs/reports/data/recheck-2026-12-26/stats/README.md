# Paired rechecks, 2026-12-26 (Toronto)

The numbers in [results.json](results.json) follow the report index at
`db24f42`. Run from the repository root with Python 3.12 and NumPy. Use
`--historical-only` to omit the new 64-deal sample. The default uses
[pairs.npz](pairs.npz) and [fresh.json](fresh.json). The archive contains numeric counts, scores
and loss differences. It contains no hands or weights.

```sh
D=docs/reports/data/recheck-2026-12-26/stats
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$D/recheck.py" | diff - "$D/results.json"
```

To recreate the inputs, point `WORK` at the trusted historical `.work`
directory. Only the rollout needs the built engine, PyTorch, the
December 16 kit's `lib.py`, both slim checkpoints and DanLM v1 weights.
The new run used the CPU and the DanLM declaration accounting correction
in this revision. Both repacked checkpoints match the original policy
identities. The historical arms retain their original evaluators.

```sh
OUT=$(mktemp -d)
python -B "$D/extract.py" --root "$WORK" --output "$OUT/pairs.npz"
export PYTHONPATH=.:python:oracle DANLM_ROOT="$WORK/external/DanLM"
python -B "$D/holdout.py" --root "$WORK" > "$OUT/fresh.json"
python -B "$D/recheck.py" --pairs "$OUT/pairs.npz" --fresh "$OUT/fresh.json"
```

Arrays normally give the mean and two pointwise 95% percentile limits.
Bootstrap whole deals 20,000 times, keeping seat swaps and versions together.
Resampling a discrete score histogram is equivalent to resampling its deals.
The intervals condition on the fitted policies. They omit training variability.

- [008](../../../theorem-close-2026-12-17.md) compares Theorem u55428 to
  u36456. Historical indices 0–431 established the cuts, 432–1007 checked
  them. The combined figure is descriptive. The new seed 2026122608 uses
  64 further deals, each played twice. Both branches share the prefix and
  use u36456 after the single substitution. For each deal the first three
  entries count changes with an opponent at 1–5 cards, a smaller ordinary
  cover and a shorter lead, respectively. The last three sum their level
  effects across seats. Divide by two, keeping zero-change deals. The cuts overlap.
  On the fresh sample the three contributions were +0.0391 [−0.1484, +0.2188],
  +0.0234 [−0.1094, +0.1484] and −0.1094 [−0.3594, +0.1328] levels per round.
  None established a gain.
- [025](../../../greedy-fresh-u33728-2026-12-05.md) uses the same 4,000 deals
  at all three checkpoints, verified by reconstructing both deal digests.
  Compute both slopes and their difference within each deal.
- [033](../../../decision-replay-review-2026-11-29.md) uses 100,000 draws
  of 1,000 shared deal IDs. Divide the total change by the number of
  successful substitutions in each draw. The six fields give count, mean,
  two nominal limits and two Bonferroni limits across categories with at
  least 30 substitutions in the same panel. Mirror scores measure DanLM’s gain.
  The late-minus-early contrast is exploratory. Selection on observed
  games and missing substitutions limit generalization.
- [034](../../../checkpoint-game-review-2026-11-29.md) uses only the
  independent 384 deals, seed 2026112907. A leg where the rule never
  triggers contributes zero. An invalid leg excludes the pair.
- [035](../../../gap-diagnostics-2026-11-27.md) resamples whole source
  matches for history and complete deals for relay. In B−A, B−M and M−A,
  B includes prior history, M keeps round and levels, A resets both.
  Counts vary by contrast. For relay, late minus early means replacing
  our model with DanLM after the cut versus before it. Both cuts use
  the same six-way intersection. The interaction is DD + OO − DO − OD.
- 046, 071, 081 and 173 are paired checkpoint or intervention contrasts.
  100 averages the archived rounded run means within each of three shared
  training seeds before taking differences. 115 averages both seatings
  within each test seed and resamples within opponent. 150 pairs the full
  evaluation seed within two batches of ten, allowing match numbers to drift.
- 165 removes records with an earlier return visible and preserves the
  original 97.5% level. 174 uses the four nonzero differences printed in
  the report. 184 verifies the 1,536-deal prefix by both archived hashes.
  231 reconstructs the historical shuffle. V1T has no saved hand hashes.
  The 128 matching hands are a selected subset and level and tribute
  settings can still differ. No paired claim applies to all 2,000 rows.
