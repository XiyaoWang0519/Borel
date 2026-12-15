[中文](kaggle-r1-results-2026-09-25.md) | **English**

# Kaggle R1 continuation results — 2026-09-25

The first round finished normally, with each of the two arms trained for 8 hours. The internal development evaluation shows a positive signal, but we cannot yet say that halving the learning rate beats the original learning rate; as planned, it will be re-tested with a second training seed. The default model was not replaced, and neither the final internal set nor the DanLM set was used.

| Comparison | Paired net level difference per deal (95% bootstrap CI) | Full-match win rate (95% Wilson CI) |
|---|---|---|
| Original LR vs. starting point | +0.02725 [-0.02626, +0.08501] | 277/500 = 55.4% [51.02%, 59.70%] |
| Half LR vs. starting point | +0.08525 [+0.03274, +0.13851] | 275/500 = 55.0% [50.62%, 59.31%] |
| Half LR vs. original LR | +0.04275 [-0.01175, +0.09526] | 266/500 = 53.2% [48.82%, 57.53%] |

Each comparison has 2,000 complete duplicate deals (the two deals with the sides swapped count as one statistical unit) and 500 complete matches, with evaluation seed 2026092611. The raw per-deal records, paired scores and match records are all kept; no deal or match was excluded. The bootstrap intervals of the three main comparisons were recomputed independently from the downloaded raw paired scores and agree. The intervals are not corrected for multiple testing.

The results across the eight opponent styles are inconsistent: the paired change of half LR vs. original LR under the low-lead style is -0.04425 [-0.07825, -0.00850]; the direct-comparison intervals for the other styles all span zero. The original LR vs. the starting point regresses on one heldout style. These multiple development results are for later testing; a single one cannot support a claim of general improvement or the elimination of a configuration.

Both arms start from the same five-hour endpoint, with the same Adam state and a rebuilt league; training seed 2026092601, 1024 envs, rollout 64, epochs 4, minibatch 8192, one T4 each. Policy LR is 1e-5 and 5e-6 respectively, and critic LR is 1e-4 for both. The original LR completed 4,615 updates / 148,013,252 learner decisions, and half LR completed 4,540 updates / 145,808,955 learner decisions. The comparison is at an equal wall-clock budget, not an equal number of updates; each dynamic league evolves on its own.

Kaggle version 4 status is COMPLETE, UI session time 8h11m26s; the script recorded 29,465.44 seconds, with success and all_children_stopped both true. The account quota used is 8.29h with 21.71h left, versus 0.10h before the continuation, so the campaign has used about 8.19h (quota values are precise to 0.01h). Paid spend is $0.

189 output files were retrieved locally, and all 173 manifest entries match their SHA256, with 4,159,982,857 bytes verified. The manifest does not include the W&B directory, but the raw W&B logs were also downloaded. The source, configuration, checkpoints, optimizer, league, training logs and evaluations are all kept in `.work/kaggle-continuation-20260924/results-r1/`; the audit is `r1-audit.json` in the parent of that directory.

Key SHA256 values:

- Frozen training source: `4940246fbd520ff6bd9e246e729f425b69dfcba8`
- Starting point: `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`
- Original LR endpoint: `152d780777052f39edf40a397acbad3915e736abfec02d77eb0a86a358b2afb2`
- Half LR endpoint: `28dcfbd31b0d4918aa3f9a3f723139c967111e85c9969bd71c51e6bc90453656`
- R1 runner: `690288d6c192f3ef69baae9571398502d3fd2224459cbaa6b6f9da1708f99c67`

Machine-readable summary: [kaggle-r1-results-2026-09-25.json](data/kaggle-r1-results-2026-09-25.json). These are development results under the internal house rules; they cannot replace final independent validation or a DanLM comparison. The W&B `evaluation/*` entries are periodic probes and the endpoints are under `development/*`; the two must not be read together.

## Rules frozen before R2 starts

R2 restarts the two-arm comparison from the same five-hour starting point, keeping R1's configuration, Adam, rebuilt league, 8-hour budget per arm and 34,500-second script deadline. The shared training seed changes to 2026092602, and the shared endpoint development seed changes to 2026092612; the periodic probes keep 2026092610. It uses the separate run IDs `kg26r2-control` and `kg26r2-half_lr`. This round does not mix in new performance optimizations developed for other tasks.

Primary selection criterion: the net level difference of half LR vs. original LR is positive under both training seeds, and the two-round, equally weighted, round-stratified whole-deal bootstrap 95% lower bound is above zero; in addition, there must be no replicated heldout-style regression and no clear full-match regression. Full matches and the eight styles are secondary evidence, and no model is chosen by the peak of the 128-match periodic probes. If the result is still uncertain, no LR winner is declared; the control configuration is kept, and either broader development validation or prioritizing final validation is considered. The pooled deal interval holds only for these two sets of training results and cannot represent the variance across training seeds in general.

Before R2 starts, the conditions of an R1 terminal state, complete retrieval, SHA checks and a raw-data audit are met. A conservative reservation of 12h: about 8.19h used + 12h reserved = 20.19h, below the whole campaign's 29.75h cap; R3 is decided only by the validation results and the remaining quota. The total authorization must not be increased because the quota refreshes. The frozen R2 configuration and code list are in `.work/kaggle-continuation-20260925-r2/frozen-plan.json` and `code-manifest.json`.
