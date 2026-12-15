[中文](strength-summary-2026-11-29.md) | **English**

# Playing strength against the strongest public model: summary (2026-11-29, data for the README chart)

This page collects, in one place, the numbers used by the README progress chart (`docs/assets/progress-linear-2026-11-29.svg`, drawn by `scripts/readme_progress_chart.py`).
There are no new measurements; every number comes from the reports listed. For the main line before 4.8 billion decisions, the search gain and the parameter comparison, see the [October summary](strength-summary-2026-10-04.md).

Yardstick: DanLM v1, duplicate format, greedy play, no search, fixed-rule tribute, tribute-card ratio 0.5. The score is our net level difference per deal; 0 is a tie, and the brackets are 95% intervals.

## Main line (about 1.51M parameters)

The 19 points before 4.8 billion are the same as in the [October summary](strength-summary-2026-10-04.md).

| Checkpoint | Decisions (100M) | vs DanLM | Win rate | Deal-set seed and number of deals | Source |
|---|---:|---:|---:|---|---|
| m7 u73780 | 48.4 | −0.334 [−0.372, −0.297] | 43.6% | 20260929, 4,000 | [October summary](strength-summary-2026-10-04.md) |
| m8 u81344 | 53.3 | −0.376 [−0.414, −0.340] | 43.1% | same | [October 15](main-gradient-blowup-2026-10-15.en.md) |
| u86800 | 56.9 | −0.312 [−0.350, −0.277] | 44.3% | same | same |
| u99200 | 65.0 | −0.257 [−0.294, −0.221] | 44.3% | 20261020, 4,000 | [October 30](u99200-danlm-eval-2026-10-30.md) |
| u111202 | 72.9 | −0.256 [−0.296, −0.216] | 45.0% | 20261104, 4,000 | [November 4](main-league-danlm-2026-11-04.md) |
| u130076 | 85.3 | −0.188 | 46.2% | 20261104, 3,983 common to the four checkpoints | [November 8](main-curve-2026-11-08.md) |
| u155248 | 101.7 | −0.196 [−0.232, −0.159] | 46.5% | 20261104, 4,000 | [November 8](main-u155248-danlm-2026-11-08.md) |
| u184140 | 120.7 | −0.204 | 46.2% | 2026111001, 20,000 | [November 10](main-danlm-fresh-20000-2026-11-10.md) |
| u195450 | 128.1 | −0.131 | 47.1% | same | [November 17](main-u234993-danlm-2026-11-17.en.md) |
| u234993 | 154.0 | −0.154 | 46.6% | same | same |

## Widened decision part (6.58M parameters, trained from scratch on November 20)

| Checkpoint | Decisions (100M) | vs DanLM | Deals | Source |
|---|---:|---:|---:|---|
| u496 | 0.325 | −2.294 [−2.322, −2.266] | 4,000 | [November 27](from-scratch-run-2026-11-27.en.md) |
| u3968 | 2.60 | −1.923 [−1.955, −1.891] | 4,000 | same |
| u19840 | 13.0 | −1.009 | 20,000 | [November 23](large-vs-old-1300M-2026-11-23.en.md) |
| u26459 | 17.3 | −0.766 [−0.782, −0.748] | 20,000 | [November 25](large-vs-old-1734M-2026-11-25.en.md) |
| u35588 | 23.3 | −0.476 [−0.492, −0.459] | 20,000 | [November 27](large-vs-old-2332M-2026-11-27.en.md) |

## New recipe (6.76M parameters, trained from scratch on November 27)

| Checkpoint | Decisions (100M) | vs DanLM | Win rate |
|---|---:|---:|---:|
| u496 | 0.325 | −0.993 [−1.029, −0.955] | 32.3% |
| u4588 | 3.01 | −0.440 [−0.478, −0.404] | 42.4% |
| u5404 | 3.54 | −0.331 [−0.368, −0.294] | 43.5% |
| u7316 | 4.79 | −0.276 [−0.313, −0.238] | 45.5% |

The first 4,000 deals of seed 2026111001; the source is sections 8 and 12 of the [training report](from-scratch-run-2026-11-27.en.md).

## Where the two README sentences come from

- **"More than ten times less self-play."** u5404 reaches −0.331 with 354 million decisions, while main-line m7 reaches −0.334 with 4.84 billion, about 14 times;
  u7316 reaches −0.276 with 479 million, which falls between main-line 5.69 billion (−0.312) and 6.50 billion (−0.257), about 12 to 14 times.
  The two sides use different deal sets and each point estimate carries a card-draw error of about ±0.04, so only "more than ten times" is written. The comparison is in decisions, not GPU time.
  Same-deal evidence: on the same 4,000 deals, u4588 (301 million) is 0.259 [+0.207, +0.311] higher than main-line u44268 at 2.90 billion.
- **"−0.13, 47%."** The result of main-line u195450 on 20,000 deals. On the same deals the new recipe is still 0.156 [0.108, 0.203] below it.

## Limitations

- Comparisons across different deal sets are only rough. The new recipe and the widened version each have only one training run.
- The changes in the new recipe were switched on together, and a next-round lead-prediction head was added (from the second segment), so the credit cannot be separated.
- The evaluation rules are those from before the November 29 change to the set of legal plays. The training that uses the new play set ([launch record](full-actions-run-2026-11-29.en.md)) has no results yet.
- Search has not been measured against DanLM on any main-line checkpoint after u73780, nor on the new recipe.
