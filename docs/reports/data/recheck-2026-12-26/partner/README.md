# Lemma u5456 partner diagnostic, 2026-12-26

Reanalysis of [the December 9 probe](../../partner-level-probe-2026-12-09/partner_probe.py)
and [its linear readout](../../partner-level-probe-2026-12-09/analyze.py) at
`d18381a`. Run here with NumPy and CPU PyTorch. Set `ROOT` to the original
directory containing the two NPZ files named and hashed in [results.json](results.json).
The archived decisions are required. This script never runs the actor or the game.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B recheck.py --root "$ROOT" > results.json
python -B recheck.py --root "$ROOT" --refit-only > refit.json
```

## Result

Of 37,708 decisions, 282 identical pairs crossed the historical folds. After
deduplication, the first-round signal depends on which tables and versions are
held out. Decoder accuracy in rounds 4–7 exceeds chance more consistently.

| Decoder accuracy (95% interval) | First round | Rounds 4–7 |
|---|---|---|
| Five folds by table, deduplicated | 53.41% [48.38, 58.32] | 59.66% [56.54, 62.75] |
| Run B, 69 held-out tables | 51.22% [41.87, 60.63] | 57.66% [53.10, 62.41] |
| Run B, reverse split, 82 held-out tables | 58.13% [51.69, 64.49] | 59.52% [55.16, 63.69] |

In rounds 4–7, adding the decoder to public levels gave +3.80 percentage points
[−1.16, +9.07] over levels alone on the 69 tables and −0.21 [−6.02, +5.73]
in reverse. Across all rounds the differences were +4.88 [1.20, 8.85] and
+0.73 [−3.91, +5.48]. There is no consistent advantage over the score alone.
Classification does not test how the actor uses the information. In the 6,925
deduplicated decisions with a legal beat over the partner, the adjusted pass
probability difference was +0.05 percentage points [−1.34, +1.50].

## What is held out

- First reproduce all 13 published decoder accuracy points and both pooled pass
  differences. The original run-specific match split leaked across folds. Matching
  all 128 decoder entries byte for byte gives 374 pairs. Their table, match, round,
  prefix, category, candidate count, pass index, holder, top play type and rank,
  partner cards played and remaining all agree. The early partner update differs
  in 109 pairs. These are duplicates for this classifier. Subsequent play can differ.
- For a comparable five-fold check keep the first copy and bind both runs and all
  matches of a table to one fold. The collector uses the checkpoint seed and update
  to seed the environment. Its random streams are per table. The probe seed changes
  partner selection and donor assignment. The NPZ files contain no explicit deal
  hashes to check for accidental collisions across tables. For the pass comparison
  use the original top-play type and rank bins, retaining bins with at least three
  records of each type and weighting by the smaller count. This compares different
  situations and cannot establish that a change of partner causes a change in play.
- The separate retrospective holdout uses only run B (which recorded public levels)
  and only match 0 of each table. Hold out every second distinct early update in
  ascending order, starting with the second, plus the same fraction of latest-partner
  tables rounded to the nearest integer (seed 1). Fit on 82 tables and score the
  other 69 once. Seven early versions are absent from fitting. A sensitivity
  check reverses those sets and refits. Both directions use the same observations
  and cannot count as independent replications. The latest partner
  and both opponents always use u5456. No claim about unseen opponents or unseen
  strong partners is possible. This reuses historical observations, with no fresh
  deals or prospective blinding.

## Reading the output

All readouts use the original regularized logistic regression over all rounds,
standardizing features on fitting rows only. Inputs are the decoder alone, both
teams' current public levels alone, or both. The constant guess uses the fitting
majority within each reported subset. No final rewards, seat assignments, version
numbers or table IDs are features. Round numbers here start at one. Zero cards can
include passes. The stricter no-action control uses first-round prefixes 0 or 1
(the subject opens or only seat 3 has played).

Values are proportions. Triples give the estimate and the 2.5th and 97.5th
percentiles of 10,000 draws with predictions fixed. The old split resamples
run-specific matches for comparison only. The corrected pooled checks resample
whole tables. The holdout resamples eligible test tables within partner category
and uses paired draws for differences. A sensitivity check clusters the early
tables by partner update, with at most seven such groups. The separate
[refit check](refit.json) resamples training and test tables independently within
category and repeats standardization and fitting 499 times (seed 20261226).
These percentile ranges are approximate, conditional on the split and available
players, and unadjusted for multiple comparisons.

Accuracy weights decisions equally unless specified. The equal-class measure first
averages decisions within each table, then tables within each category, then the
two categories. Its negative control permutes test labels across eligible tables,
preserving category counts. The triple for this control is the mean and central
95% of shuffled scores. It is a reference distribution. The historical layout
assigned categories by table and match parity, so no randomized treatment effect
can be inferred.
