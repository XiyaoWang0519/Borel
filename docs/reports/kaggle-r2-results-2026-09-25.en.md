[中文](kaggle-r2-results-2026-09-25.md) | **English**

# Kaggle R2 recheck and R3 decision: 2026-09-25

The second round ended normally, and both arms completed 8 hours of training. The half learning rate passed the primary-metric gate that was frozen before R2 started, so it can be used as the configuration for the third-round continuation. The evidence shows only a small advantage in net level difference. It cannot establish that the half learning rate is stronger in full matches or against every opponent style. The default model was not replaced.

| R2 comparison | Same-deal net level difference per deal (95% bootstrap CI) | Full-match win rate (95% Wilson CI) |
|---|---|---|
| Original LR vs the five-hour starting point | +0.04375 [-0.01376, +0.09826] | 289/500 = 57.8% [53.43%, 62.05%] |
| Half LR vs the five-hour starting point | +0.10425 [+0.05074, +0.15901] | 276/500 = 55.2% [50.82%, 59.50%] |
| Half LR vs original LR | +0.04375 [-0.00751, +0.09801] | 261/500 = 52.2% [47.82%, 56.54%] |

Each row is 2,000 whole duplicate deals and 500 full matches, development seed 2026092612; excluded deals and matches were both 0. The raw two legs, the paired scores, the match records and the three primary bootstrap intervals were all independently recomputed and checked. Full-match win rate and net level difference measure different things, so the larger net level difference of the half LR against the starting point cannot be used to infer that its full-match win rate is higher.

The net level difference of half LR against original LR was +0.04275 in R1 and +0.04375 in R2. The equal-weight, stratified whole-deal bootstrap pooled mean over the two rounds is **+0.04325, 95% CI [+0.003875, +0.082253]**, with 20,000 resamples and statistical RNG seed 2026092620. Both rounds point in the positive direction, with no reproduced heldout-style regression and no clear direct full-match regression, so the frozen gate is passed. This interval is conditional on these two trained models; it does not describe the variance across general training seeds, and each of the two single-round intervals still crosses zero.

A counterexample that must be kept: against the fixed low-lead opponent style, half LR versus original LR was **-0.04425 [-0.07825, -0.00850]** in round one and **-0.04600 [-0.08025, -0.01225]** in round two. This is a repeated style weakness. The fixed style is not the same set as the random heldout styles in the frozen rule, so passing the gate does not remove the problem. The style intervals are not corrected for multiple testing, and later reports will keep all results, not only the positive ones.

Training source frozen at `4940246fbd520ff6bd9e246e729f425b69dfcba8`; same five-hour weights and Adam as R1, rebuilt league, 1024 env / rollout 64 / epochs 4 / minibatch 8192 / one T4 each, training seed changed to 2026092602. Original LR: 4,806 updates / 154,110,280 learner decisions; half LR: 4,809 updates / 154,393,086 learner decisions. Comparison is by wall-clock budget, and the dynamic league evolved separately in each arm.

Kaggle version 5 is COMPLETE, UI duration 8h11m23s, script duration 29,463.24 seconds; success and all_children_stopped are both true. All 178 artifact manifest entries match their SHA256, 4,289,298,341 bytes in total. The raw W&B logs are kept separately and are not in this manifest. Retrieved directory: `.work/kaggle-continuation-20260925-r2/results/`; audit: `.work/kaggle-continuation-20260925-r2/r2-audit.json`.

Key SHA256:

- Five-hour starting point: `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`
- R2 original LR: `be784c81503cb61a0ff6ff7c5657bf0a636bc1c408f872bca459c08581660282`
- R2 half LR: `6cd944888c26dd8a86bd08ecd7e906a2fff1968955a1944551811773c7baf585`
- R2 runner: `7fdf92cd6b989db52613ea0ae54b6b6bd11c65858352f564ef35443b38510ed4`

The account quota used is 16.48h with 13.52h left; after subtracting 0.10h from before the campaign, the cumulative total is about 16.38h and the R2 increment is about 8.19h. The platform shows a precision of 0.01h; paid spending is $0.

## R3 frozen before launch

Two independent model lines continue from the R1 and R2 half-LR end points, 10 hours each, policy LR 5e-6, critic LR 1e-4, training seeds 2026092603 / 2026092604. Each keeps its own weights and Adam; the initial league is rebuilt in common and includes the five-hour baseline and the two parent models. Environments, counters and league statistics are reset; this is a warm-start continuation, not a full recovery of the original process. No new training or performance algorithms from other tasks are added.

**The final end point of the R2 lineage is designated in advance as the primary candidate**, and the R1 lineage serves as an independent recheck. We may not pick whichever line performs better on the final test, and we do not pick a periodic-probe peak. Both end points are evaluated with the never-used internal seed 2026092691, each against the five-hour baseline and against its own parent model, with 4,000 duplicate deals + 1,000 full matches and the eight-style evaluation. The comparison against its own parent separates the benefit of the added training.

The final DanLM seed 2026092699 stays unused. It is planned as 4,000 same-deal deals comparing the fixed R2-lineage end point, the R2 parent model and the five-hour baseline, computing the paired change and its CI only over whole deals that are valid for all three, and also keeping each model's exclusions. The DanLM extension on this machine is CPython 3.12 / macOS ARM64; first run an independent smoke-seed dependency check, and if necessary retrieve the models and run local CPU inference with a deadline. Never run long training locally.

The R3 ordinary script has an independent deadline of 41,400 seconds, and the platform session is conservatively reserved at 12h: 16.38 + 12 = 28.38h, below the campaign cap of 29.75h. The GPU runs in the cloud and does not need this machine to stay online; retrieving results and the local DanLM inference need this machine online. The full frozen configuration is in `.work/kaggle-continuation-20260925-r3/frozen-plan.json`. This section records the decision and preparation; the actual launch must be confirmed separately with active provider and W&B metrics.

Machine-readable results: [kaggle-r2-results-2026-09-25.json](data/kaggle-r2-results-2026-09-25.json). All results in this report are internal development results; they do not claim G9, external SOTA or a DanLM improvement.

At 13:51:48 UTC, an actual W&B read-back confirmed that both R3 lines had completed 4 formal updates, about 133,000 learner decisions each; the actual policy LR was 5e-6 and critic LR 1e-4, the metrics were finite and the heartbeat was fresh. Each run has 63 user config items. Current quota used is 16.55h with 13.45h left; the completed sessions' 16.38h plus the current full reservation of 12h is unchanged. The evidence is in submission-proof.json and wandb-live-proof.json in the R3 directory. Automation has been switched to R3, checking every half hour, and stays quiet when healthy.
