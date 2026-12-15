[中文](kaggle-campaign-results-2026-09-26.md) | **English**

# GuanZero Kaggle free-GPU campaign summary report — 2026-09-26

**All three training rounds, the internal final validation and the final DanLM comparison are complete.** The pre-fixed R2 lineage primary model beats both the five-hour baseline and its own parent in internal tests; its paired improvement interval against DanLM crosses zero, so an improvement against the external opponent was not confirmed. The independent R1 lineage's net level difference against its parent was likewise not confirmed as improved, and the low-lead style weakness remains. This task did not replace the default model.

Kaggle usage totals about **26.75 session hours**, with **$0** paid. The notebook is COMPLETE, both W&B runs finished, and the local evaluation processes and process groups have exited. All models, Adam states, leagues, configurations, sources, logs and raw scores are kept.

## Internal final test

The primary candidate was fixed as the final endpoint of lineage_r2 before R3 launched; lineage_r1 is an independent replication, and no model was swapped in based on the final results, nor was any peak from the periodic probes chosen. The endpoint SHAs were saved first, then the independent final seed **2026092691** was used. Each item has 4,000 whole duplicate deals + 1,000 full matches; the exclusion count for every item is 0.

| Endpoint comparison | Same-deal net level difference / deal (95% bootstrap CI) | Full-match win rate (95% Wilson CI) |
|---|---|---|
| Independent R1 lineage vs five-hour baseline | +0.111125 [+0.071747, +0.150250] | 594/1000 = 59.40% [56.33%, 62.40%] |
| Independent R1 lineage vs R1 parent | +0.032000 [-0.006125, +0.071500] | 531/1000 = 53.10% [50.00%, 56.18%] |
| Primary candidate R2 lineage vs five-hour baseline | +0.160000 [+0.121500, +0.198884] | 566/1000 = 56.60% [53.51%, 59.64%] |
| Primary candidate R2 lineage vs R2 parent | +0.040375 [+0.001625, +0.081000] | 565/1000 = 56.50% [53.41%, 59.54%] |

The four primary bootstrap intervals (2,000 resamples) and the match Wilson intervals were recomputed independently; the raw two legs, the match records and the 68 duplicate cells were checked. The lower bound of R1's match interval against its parent is only 50.0010%, and its net-level-difference interval crosses zero, so it cannot be called a robust replication. R2's net-level-difference interval against its parent is also only slightly above zero. The intervals are conditional on the fixed models and this test protocol, and do not cover general training-seed variance.

Against its parent, R1 shows a regression of -0.02650 [-0.05063, -0.00250] under the low-lead style. For R2 against its parent, all eight style intervals cross zero. All positive and negative style results are in the [full R3 report](kaggle-r3-results-2026-09-26.en.md); the style means were checked against the raw records, while the style intervals reuse the verified raw files and were not all independently recomputed, and no multiple-comparison correction was applied.

## Independent final comparison against DanLM

Three plain policies, with no search, were used: the fixed primary candidate, the R2 parent and the five-hour baseline. The final seed is **2026092699**, with 4,000 same-card groups, the two legs of each group swapping team seats, 8,000 deals per model in total. All three models completed 4,000 groups in common, with **3,995 groups** commonly valid; 5 groups were excluded (0.125%), and no group was left unfinished. The three models' scores and the paired differences below use only exactly these same 3,995 groups.

| Model vs DanLM | Net level difference / deal (95% whole-deal bootstrap CI) | Single-deal win rate (95% whole-deal bootstrap CI) |
|---|---|---|
| R3 primary candidate | -1.942678 [-1.975970, -1.909634] | 13.38% [12.68%, 14.08%] |
| R2 parent | -1.948436 [-1.980726, -1.916270] | 13.54% [12.85%, 14.23%] |
| Five-hour baseline | -1.975344 [-2.008642, -1.941677] | 13.34% [12.65%, 14.04%] |

| Same-deal paired comparison | Net-level-difference change / deal (95% CI) | Single-deal win-rate change, percentage points (95% CI) |
|---|---|---|
| Primary candidate − five-hour baseline | +0.032666 [-0.006762, +0.072841] | +0.037547 [-0.813517, +0.913642] |
| Primary candidate − R2 parent | +0.005757 [-0.031045, +0.043680] | -0.162703 [-0.963705, +0.663642] |
| R2 parent − five-hour baseline | +0.026909 [-0.011014, +0.063705] | +0.200250 [-0.625782, +1.026283] |

**All three paired net-level-difference and single-deal win-rate change intervals cross zero.** This data does not support "continued training has significantly improved performance against DanLM", nor does it prove the models are fully equivalent. All three models still trail DanLM clearly in absolute terms. The single-deal win rate is not the full-match win rate, and cannot be compared directly with the internal full-match results of 56.6% / 56.5% in the previous section.

Each model's per-group score is the mean of its two legs' own-side net level differences; the three models are subtracted on the same valid deals, then resampled 5,000 times by shared whole-deal index, with statistics RNG seed 2026092872. The two legs are not treated as independent samples. All scores, differences and intervals were recomputed independently, and the 240 raw gzip chunks / 24,000 single-deal records, 74 frozen code files, four model checkpoint SHAs, fixed configuration and generated card layouts all passed verification. Raw records are saved every 50 groups; the complete raw arrays, exclusion details and SHAs are in the DanLM audit (`.work/kaggle-continuation-20260925-r3/danlm-final/audit.json`), and the independent verification is in independent-verification.json (`.work/kaggle-continuation-20260925-r3/danlm-final/independent-verification.json`).

Excluded groups (0-based IDs) and reasons:

| deal ID | Failing model / leg | Reason |
|---|---|---|
| 158 | five-hour baseline / a | A DanLM choice could not be continued in the mirror engine (mirror_failed / their_choice_missing) |
| 505 | five-hour baseline / a | A DanLM choice could not be continued in the mirror engine (mirror_failed / their_choice_missing) |
| 720 | five-hour baseline / a | A DanLM choice could not be continued in the mirror engine (mirror_failed / their_choice_missing) |
| 2830 | R3 primary candidate / b, R2 parent / b | A DanLM choice could not be continued in the mirror engine (mirror_failed / their_choice_missing) |
| 3352 | five-hour baseline / a | A DanLM choice could not be continued in the mirror engine (mirror_failed / their_choice_missing) |

The primary candidate and the parent each have 1 failed deal (the same one, 2830), and the baseline has 4; the union of the three is excluded, so every sample in the tables is commonly valid. Both legs and all errors of these 5 groups are kept, and failed deals are neither counted as wins nor hidden.

This test uses the DanLM engine as judge, with the GuanZero engine synchronously supplying its own observations. Non-fatal discrepancies still occurred during adaptation:

| Adaptation count | Primary candidate | R2 parent | Five-hour baseline |
|---|---|---|---|
| our_candidate_unmatched | 227 | 256 | 243 |
| their_choice_reading | 31 | 27 | 29 |
| their_choice_missing | 1 | 1 | 4 |

`our_candidate_unmatched` means our candidate could not be mapped to a DanLM legal action and was filtered out; `their_choice_reading` means actions of the same type and same cards but parsed differently were adapted; `their_choice_missing` made it impossible to continue and excluded the whole group. These are event counts, not counts of failed groups. On all commonly valid deals, both sides' final finishing orders and rewards were checked to agree, but this does not support claiming that rule and action support are fully equivalent. The conclusion applies only to this fixed adaptation protocol and the retained commonly valid card groups, and does not claim a standard external leaderboard score, G9 or SOTA.

This machine ran only CPU inference and statistics; the supervisor script ran for **3251.34 seconds (54.19 minutes)** and exited normally at 2026-09-26 01:34:36 UTC, ahead of the independent hard deadline of 02:55:06 UTC; there was no restart and no sample extension based on results. The macOS ARM64 / CPython 3.12 dependencies went through a short pre-check, and no Darwin binaries were uploaded to Linux.

## R1 / R2 selection process

Both rounds started from the same verified five-hour endpoint and Adam state, with training seeds 2026092601 / 2026092602; in each round the original LR 1e-5 and half LR 5e-6 groups ran 8 hours each, with critic LR 1e-4 throughout. The development seeds are 2026092611 / 2026092612, and each item has 2,000 whole duplicate deals + 500 full matches.

| Round / comparison | Net level difference / deal (95% CI) | Full-match win rate (95% CI) |
|---|---|---|
| R1 original LR vs start | +0.027250 [-0.026256, +0.085006] | 55.40% [51.02%, 59.70%] |
| R1 half LR vs start | +0.085250 [+0.032738, +0.138506] | 55.00% [50.62%, 59.31%] |
| R1 half LR vs original LR | +0.042750 [-0.011750, +0.095256] | 53.20% [48.82%, 57.53%] |
| R2 original LR vs start | +0.043750 [-0.013756, +0.098256] | 57.80% [53.43%, 62.05%] |
| R2 half LR vs start | +0.104250 [+0.050744, +0.159006] | 55.20% [50.82%, 59.50%] |
| R2 half LR vs original LR | +0.043750 [-0.007506, +0.098006] | 52.20% [47.82%, 56.54%] |

Half LR vs original LR is positive in both rounds; the two rounds combined with equal weight by a stratified whole-deal bootstrap (20,000 resamples, statistics seed 2026092620) give **+0.043250 [+0.003875, +0.082253]**. This meets the direction, combined lower bound, random held-out style and no-clear-regression-in-full-matches thresholds frozen before R2 launched, so half-LR continued training was adopted. This combined interval is conditional only on the two fixed model pairs and is not general training-seed variance; the two single-round direct intervals each still cross zero.

A counterexample must be kept: under the fixed low-lead style, half LR vs original LR in the two rounds is **-0.04425 [-0.07825, -0.00850]** and **-0.04600 [-0.08025, -0.01225]** respectively. The fixed styles and the random held-out styles in the frozen threshold are not the same set, so passing the threshold does not mean this weakness disappeared. It cannot be claimed that half LR is better for all styles or for full matches.

R3 inherits the R1/R2 half-LR parents and their Adam states respectively, and trains 10 more hours each with independent training seeds 2026092603 / 2026092604; the original league + five-hour baseline + two parents are rebuilt in common. The environment, counters and league statistics are reset, so this is a warm start. The algorithm source is frozen at 4940246fbd520ff6bd9e246e729f425b69dfcba8; policy LR 5e-6 / critic LR 1e-4, 1024 env / rollout 64 / epochs 4 / minibatch 8192 / engine 1 / torch 1. No other task's optimizations or earlier search gains were mixed in.

## Budget, final state and artifacts

| Session | Kaggle version | Quota session duration | Artifact SHA verification |
|---|---|---|---|
| R1 | 4 | about 8.19h | 173 items, 4,159,982,857 bytes |
| R2 | 5 | about 8.19h | 178 items, 4,289,298,341 bytes |
| R3 | 6 | 37,332.6 seconds = 10.37017h | 207 items, 5,098,415,347 bytes |

The cumulative total is about 26.75017h, below this campaign's 29.75h cap; for the first two rounds the account's 0.01h-precision quota increments were used, so the total is approximate. The above is Kaggle T4 x2 session quota time, and the two cards are not counted as two sessions. Paid spending is $0. The account was refreshed to 30h on September 26; this campaign's quota was not increased by the refresh, and no training was launched to use up the quota.

The final CLI confirms the notebook is COMPLETE and both R3 W&B runs finished; the local supervisor/worker PIDs and process groups are gone. End-state evidence: cloud terminal state (`.work/kaggle-continuation-20260925-r3/campaign-terminal-check.json`), provider duration (`.work/kaggle-continuation-20260925-r3/terminal-provider-proof.json`), local terminal state (`.work/kaggle-continuation-20260925-r3/danlm-final/terminal-process-proof.json`).

Raw artifacts kept:

- R1 full results (model/Adam/league/configuration/logs/source) (`.work/kaggle-continuation-20260924/results-r1`)
- R2 full results (`.work/kaggle-continuation-20260925-r2/results`)
- R3 full results (`.work/kaggle-continuation-20260925-r3/results`)
- DanLM raw chunks and card layouts (`.work/kaggle-continuation-20260925-r3/danlm-final`)
- [R1 report](kaggle-r1-results-2026-09-25.en.md)
- [R2 report](kaggle-r2-results-2026-09-25.en.md)
- [R3 report (including all styles)](kaggle-r3-results-2026-09-26.en.md)

Fixed model SHA256:

- R3 primary candidate: `60d7bf62e93f6ddc2ea27729dfb033de9801e75bd2340ea69b2684febd4b1a15`, checkpoint (`.work/kaggle-continuation-20260925-r3/results/results/lineage_r2/run/latest.pt`)
- R2 parent: `6cd944888c26dd8a86bd08ecd7e906a2fff1968955a1944551811773c7baf585`, checkpoint (`.work/kaggle-continuation-20260925-r3/dataset/lineage_r2.pt`)
- Five-hour baseline: `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`, checkpoint (`.work/overnight-20260924/final/main-final.pt`)
- DanLM opponent: `5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244`.

This task keeps the existing private Dataset and Notebook, deletes no user data, and does not automatically replace the default model. This campaign has ended; no further training will be launched and the final test set will not be used for tuning. The automatic check `guanzero` was set to **PAUSED** through the application tool, and the configuration was read back to confirm.

[Machine-readable summary report (including all raw report summaries, exclusion details and evidence SHAs)](data/kaggle-campaign-results-2026-09-26.json).
