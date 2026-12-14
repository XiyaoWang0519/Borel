[中文](history-longrun-batched-2026-09-29.md) | **English**

# Mainline resumed for 8 hours (snapshot batching + memory trimming) and a 256-deal evaluation (2026-09-29)

Status: training finished, evaluation finished. A single Vast RTX 4090 (machine 67872); the training instance cost an estimated $4.52 at the quoted price, and the account credit dropped by $4.54 overnight; the instance was destroyed and the API confirms 0 remaining.
This is a single-seed, single-lineage engineering result, not a pre-declared controlled experiment. Strength was measured only on the 256-deal development set of duplicate deals against one opponent (B11); the final test deals were not opened.

## Method

- **Starting point**: `latest.pt` of main-w4 (update 844, 55.31 million decisions), resumed with `train.history_ddp --world-size 4 --resume init.pt --allow-source-change`, a direct continuation of the mainline.
- **The only difference from main-w4**: at launch, `--resume-set batch_snapshot_policies=true` and `rollout_trim_cuda_cache=auto` (the former is recorded in the checkpoint's `config_changes`). Both are speed switches and do not change the recipe; see the same-day snapshot-batching report for the basis. The model, recipe and layout all come from the checkpoint: width 128, 4 layers, 8 heads, lr 3e-4, entropy coefficient 0.03, 2 epochs, auxiliary response 0.1, snapshot interval 2, the latest 4 snapshots form the opponent pool, 256 tables per rank.
- **GPU checks before training**: triton 80 items, graphs 224 items, wide 69 items, learner 10 items, snapshot 49 items, trim 7 items, all passed (`gates.json`).
- **Safeguards**: after a crash, recover from `latest.pt` (at most 6 times); when memory runs out, batching is turned off automatically (fallback); training stops if the loss shows a non-finite value. None of these triggered this time.

## Training results

| Item | Value |
|---|---|
| Updates | 845–2623, 1,779 in total, 65,536 decisions each |
| Decisions | 116,588,544 added, lineage total **171,900,928** |
| Training time | 8.00 hours, finished in a single launch; stopped because the training time limit was reached |
| Restarts / fallbacks / memory-allocation retries | 0 / 0 / 0 |
| Average speed | about 4,046 decisions/second (added decisions ÷ training time); each 31-update window lies between 3,693 and 4,837, with the first window fastest because the history is shorter |
| Per update | collection 8.9–10.6 seconds, learning 7.0–8.0 seconds (first window 7.5 / 5.7 seconds) |
| GPU memory (nvidia-smi, from 10 minutes after training started, sampled every 5 seconds) | 12.3–20.9 GB, mean 17.6 GB |
| GPU | average utilization about 90%, average power about 232 W |

- **Entropy (rank 0, in windows of 124 updates)**: the 8 windows over updates 845–1836 have means between 0.609 and 0.634; the 1837–1960 window drops to 0.563, and the next 5 full windows lie between 0.534 and 0.559. By segment: 845–1836 mean 0.622 (lowest single value 0.583), 1837–2623 mean 0.550 (lowest single value 0.507). The drop appears around update 1840, and afterwards every window mean lies between 0.534 and 0.559, with a lowest single value of 0.507. The cause has not been found.
- **approx KL**: of the 1,779 updates, 13 exceed 0.02, the largest 0.0555 (update 2050), then 0.0436 (update 2358); none of the first 589 updates (up to 1433) exceeds 0.02. Updates above 0.02 occur in runs of at most 2 (1445–1446), and training was not interrupted.
- **Artifacts**: 57 `update-*.pt` (one every 31 updates) plus `latest.pt`, 5.9 GB in total.

The values above are computed from `metrics.jsonl`, `gpu-samples.jsonl` and `train-clock.json`, or taken from `longrun-summary.md`.

## Strength evaluation (256 duplicate deals, against B11)

The evaluation ran on local CPU, using the same 256-deal development set of duplicate deals, the same evaluation method, and the same opponent, B11 main, as before. The u844 result matches the actor-ranks evaluation (`.work/actor-ranks-2026-09-28/eval-256/main-w4.json`) bit for bit: the 256 per-deal scores and the 64 pair-level match results are identical.

| checkpoint | decisions | net levels/round vs B11 [95%] | match win rate [95%] | vs u844 (paired) |
|---|---:|---|---|---|
| u0844 | 55.3M | −0.18 [−0.32, −0.04] | 29% [22, 36] | — |
| u1333 | 87.4M | −0.35 [−0.52, −0.18] | 36% [28, 44] | −0.17 [−0.37, +0.04] |
| u1612 | 105.6M | −0.10 [−0.25, +0.06] | 38% [30, 46] | +0.08 [−0.12, +0.29] |
| u1829 | 119.9M | +0.02 [−0.15, +0.20] | 51% [43, 59] | +0.20 [−0.01, +0.41] |
| u2015 | 132.1M | −0.03 [−0.20, +0.13] | 45% [37, 53] | +0.15 [−0.07, +0.36] |
| u2108 | 138.1M | +0.09 [−0.07, +0.26] | 51% [41, 60] | +0.27 [+0.06, +0.49] |
| u2201 | 144.2M | +0.25 [+0.08, +0.41] | 48% [40, 55] | +0.42 [+0.21, +0.63] |
| u2263 | 148.3M | −0.01 [−0.18, +0.16] | 50% [44, 57] | +0.17 [−0.05, +0.39] |
| u2356 | 154.4M | +0.14 [−0.02, +0.31] | 49% [41, 58] | +0.32 [+0.12, +0.54] |
| u2418 | 158.5M | −0.02 [−0.18, +0.14] | 53% [45, 62] | +0.16 [−0.05, +0.37] |
| u2480 | 162.5M | +0.10 [−0.06, +0.27] | 48% [40, 58] | +0.28 [+0.05, +0.51] |
| u2542 | 166.6M | +0.15 [−0.00, +0.30] | 54% [46, 62] | +0.33 [+0.11, +0.54] |
| **u2623 (endpoint)** | **171.9M** | **+0.08 [−0.08, +0.24]** | **60% [52, 69]** | +0.26 [+0.03, +0.49] |

The single-point interval is the evaluator's bootstrap over the 256 deals (2,000 resamples), and the match win-rate interval comes from a bootstrap over the 64 pair-level matches; the paired interval is a bootstrap of the per-deal differences (4,000 resamples).

**Late-stage pooling (the 8 checkpoints from u2108 on, averaged per deal first and then bootstrapped)**

- Against B11: **+0.10 [+0.02, +0.18]**; relative to u844: **+0.27 [+0.11, +0.45]**.
- Trend: the OLS slope over the 515 updates is −0.01 [−0.04, +0.03] per 100 updates; the last 4 points minus the first 4 is −0.04 [−0.15, +0.07].
- Reading (inferred): the average rate of improvement from u844 to the center of the late stage (average update about 2374) is about +0.018 per 100 updates, which lies within the slope interval above. **So the data cannot tell whether the late stage has flattened or is still rising at the earlier rate.** Differences between adjacent checkpoints are often around ±0.15 (for example u2201→u2263 is −0.26 [−0.46, −0.05]), and single-point highs and lows are mostly noise.
- The +0.25 of u2201 is the largest of the 13 points and was picked after the fact, so it is not taken as a conclusion by itself. Subtracting the endpoint u2623 from any late-stage checkpoint gives a paired interval that contains 0, so there is no basis for choosing another checkpoint in place of the endpoint.

These checkpoints belong to the same lineage and use the same deals, so the pooled value is a smoothed estimate, not independent repeats. On these 256 development-set deals, the late stage is roughly on par with or slightly above B11; we cannot say it has stably surpassed B11, and this is not a strength promotion.

## Two notes on the evaluation method

1. **Evaluation against B11 only**: the old freeze contained both B11 and an MLP continuation endpoint. To speed up evaluation, a separate freeze containing only B11 was exported (`b11only/freeze.b11-only.json`, everything else unchanged). Re-running u2201 with it matches the original two-opponent result bit for bit: 0 of 256 deals differ, 0 of 64 pair-level matches differ, and the whole B11 report is identical (`b11only/verify.json`, conclusion PASS). The per-point time dropped from 36 minutes to 25 minutes. u2263, u2418, u2480, u2542 and u2623 were evaluated this way.
2. **Must be evaluated from the export of `b8c0c54`**: `49797b0`, `f757ba2` and `ce24c5d`, which come after `b8c0c54`, modified `train/history_model.py`, and `49797b0` also modified `eval/history_policy.py`, so the evaluator source fingerprint changed from `14e72581…` to `0e935769…`. The u2480 and u2623 results run directly in the working tree belong to a different source and have been discarded, moved to `out-tainted-mixed-source/`, and not used in the table above. All points in the table above use the read-only export `src-b8c0c54`, with source fingerprint `14e72581…` throughout.

## Problems during launch

1. **First launch (instance 53298552)**: the kit then waited only 10 minutes for SSH (`lifecycle.py` comment: `was 600`). `lifecycle.jsonl` records that about 605 seconds after creation the instance was marked "stopped, awaiting recovery" (`left_stopped_for_recovery`, actual status `exited`) and training did not start; "SSH could not connect" is inferred from these records, and the log does not say so directly. What was left was an empty stopped instance that only incurred storage cost; it was destroyed manually after about 21 minutes and confirmed gone. About $0.09 at the quoted price (excluding storage while stopped). Afterwards the kit was changed to wait up to 25 minutes for SSH (`RUNNING_WAIT_SECONDS = 1500  # (was 600)`), and any failure before training has started destroys the instance directly.
2. **Second launch**: `lifecycle.jsonl` has only a `launch` event, no `created`, and no instance was produced. It reused offer 50569796 that the previous instance had used, creation failed, and there was no cost.
3. **Third launch (instance 53300701, offer 50569797)**: connectable 33 seconds after creation, the remote process started at 75 seconds; after the build and checks finished, training started about 4.5 minutes after creation. After it ended, 111 files were downloaded and all verified, then the instance was destroyed and the API confirmed it no longer exists.
- Cost: the third instance existed for 29,206 seconds, an estimated $4.52 at $0.557/h (`teardown-summary.json`, excluding traffic). The account credit fell from $9.93 before the first launch to $5.39 after the end, $4.54 overnight in total.

## Code and artifacts (`.work/` is not in the repository)

- Training code: `5b7078e` on branch `longrun-batched-2026-09-28`, merged into `main`. The source is packaged in the kit's `source.tar.gz`.
- Evaluation code: the read-only export of `b8c0c54`, `.work/longrun-batched-eval-2026-09-29/src-b8c0c54/`.
- Training kit: `.work/longrun-batched-2026-09-28/`, containing `README.md`, `lifecycle.jsonl`, `teardown-summary.json` and `instance-*.closed.json`. Raw results are in `download/results/`, including `longrun-summary.md`, `orchestrator.jsonl`, `gates.json`, `gpu-samples.jsonl` and `segments/main-overnight/metrics.jsonl`; the data for ranks 1–3 is in `rank-*/`.
- Evaluation: `.work/longrun-batched-eval-2026-09-29/`, containing `results.v2.md|json`, `out/` (two opponents), `out-b11/` (B11 only), `b11only/` (verification) and the discarded `out-tainted-mixed-source/`.
- **New mainline endpoint**: `.work/longrun-batched-2026-09-28/download/results/segments/main-overnight/latest.pt` (update 2623, 171,900,928 decisions), SHA256 `6fd3b94d9ce8f4ae42e5164c3b8645990c09cb4ab1b1e564897ef3732b7972a9`.

## Next steps

1. The next mainline segment starts from u2623. Because the late-stage slope cannot be resolved, deciding whether to add more training should rest on more deals or a longer span, not on single points.
2. Find out the entropy drop at about update 1840: which quantities change at the same time, and whether a separate A/B is needed.
3. On speed, see the same-day snapshot-batching report for the next step.
