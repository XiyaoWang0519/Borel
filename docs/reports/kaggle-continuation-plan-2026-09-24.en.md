[中文](kaggle-continuation-plan-2026-09-24.md) | **English**

# Kaggle continued-training plan of about 30 hours — 2026-09-24

> Historical record. The proposals, budgets and next steps below belong to
> this dated experiment. The active route is now random-start Transformer
> self-play, with old MLPs used only for evaluation; see
> [DESIGN.md](../DESIGN.md) and [STAGE_C_TODO.md](../archive/STAGE_C_TODO.md).
> Preserve the recorded results and artifacts; do not launch an old plan as
> the new experiment or infer current provider state from its snapshot.

The user authorized using the remaining free GPU quota to advance GuanZero, and asked for real-time W&B monitoring. The account has 29.90 hours left; the paid budget is $0. The sum of the hours actually used in this round's sessions and the conservative reservation for unfinished sessions is capped at 29.75 hours, the authorization is not enlarged across quota refreshes, and a margin is left at the end for saving results. Kaggle's official single-session limit is 12 hours; the script runs in segmented jobs of no more than about 9.6 hours, and the account quota is rechecked before each launch.

## Next step and experimental question

Continue training from the verified five-hour endpoint `main-final.pt`, comparing the original policy LR `1e-5` with half LR `5e-6`. Both arms have critic LR `1e-4`, and the only planned algorithmic variable is the policy LR. Each arm takes one T4, 1024 environments, 1 engine thread, 1 torch thread, rollout 64, epochs 4, minibatch 8192; each has the same 8-hour wall-clock budget. Seed 2026092601, shared warm-start weights and Adam state, rebuilding the same overnight initial league and adding the five-hour endpoint. Each side dynamically appends its own training snapshots. The environments, opponent-pool statistics and random streams restart, so the results are not attributed to a strictly complete-state continuation.

The source stays at the already tested `4940246fbd520ff6bd9e246e729f425b69dfcba8`. The checkpoint SHA256 is `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`. The already degraded advantage filter is no longer used in this round; candidate expansion and structural changes such as the Transformer are left for separate experiments.

## Segment allocation

1. R1: both arms in parallel for 8 hours, followed by a development evaluation; the script budget including setup, preflight, evaluation and exit is 34,500 seconds, submitted through the editor to keep the Secrets authorization; the UI offers no separate timeout, the script has its own independent deadline of 34,500 seconds, and quota is also conservatively reserved at the platform's published 12-hour limit.
2. R2: depending on the R1 result, first re-verify the LR comparison with a second training seed; if there is clear degradation, stop that configuration and use the time for valuable continued training or verification. The next round's configuration and selection rule are frozen before launch.
3. R3: use the remaining quota to advance the re-verified configuration and run the final independent evaluation; if further training no longer gains or reliability problems arise, keep the evidence and wrap up, and do not run empty jobs merely to use up quota.

R2/R3 are not tasks that have run. After each round, download and verify SHA256 before submitting the next, with no overlapping rental of several GPU Notebooks. The automatic checks depend on the local Codex being online; a single cloud training segment already submitted can finish on its own, but a seamless hand-off to the next segment cannot be promised while the machine is off. Kaggle/W&B keys must not be written into source or Datasets.

## Evaluation boundary

During training, a fixed internal development probe runs every 2 hours (512 duplicate deals, 128 full matches, seed 2026092610). Each takes at most 240 seconds, and its time counts against the same wall-clock budget. The short probe is for drawing curves and does not serve as independent final validation.

At the end of R1, each of the two arms is evaluated against the start on 2000 duplicate deals, 500 full matches, the fixed style and 3 out-of-sample styles; in addition, the two arms play each other directly, development seed 2026092611. The complete raw pair scores, confidence intervals and item-by-item results are kept. The two arms at the same budget are compared first; the win rate in the training log cannot replace independent evidence of playing strength.

This round's final internal seed is 2026092691 (4000 duplicate deals, 1000 full matches) and the final DanLM seed is 2026092699 (4000 same-deal deals); neither is run before the final candidate is decided, and the final sets are not used to tune. DanLM runs in a later cloud CPU evaluation with verified dependencies; the final report distinguishes internal full matches from the DanLM single-deal comparison, and does not claim G9 or external SOTA. The default model is not replaced automatically.

## W&B

[Private project](https://wandb.ai/mcraenanren-university-of-toronto/guanzero); the workspace has been verified with the existing credentials. The two training runs are `kg26r1-control` and `kg26r1-half_lr`, group `kaggle-20260924-r1`. The separate `connection-check-no-training` has verified metric upload and API read-back, and does not mean GPU training has started.

Every update reports all finite numeric metrics, including policy/value/auxiliary loss, KL, entropy, clip fraction, importance ratio deviation, policy/critic gradient norm, explained variance, return/value, actual epochs, league statistics, collection/learning time, cumulative and per-update throughput, learner-side decision count, CPU RSS and GPU memory. The fully parsed configuration (including default parameters), model size/structure, actual optimizer LR, source/model SHA and evaluation seeds are kept. The SDK also records system GPU/CPU metrics. Training curves are aligned by default on the learner-side decision count, and evaluation metrics are grouped apart from training metrics.

Credentials are read only from the Kaggle Secret `WANDB_API_KEY` authorized for that Notebook; if enabling online logging fails, training must not silently fall back to launching without monitoring. W&B does not automatically upload weights or source; the Kaggle private output keeps the checkpoint, optimizer, league, configuration, logs and raw evaluation data.

## Execution preparation

The working directory `.work/kaggle-continuation-20260924/` contains the state, worker, probe, runner, build script and the code SHA manifest. The training checkpoint is saved every 300 seconds, with a full snapshot kept periodically. A separate ordinary thread enforces the deadline and cleans up child processes; insufficient disk headroom or the failure of either training arm stops the other training arm of this round. Every preflight, training, probe and evaluation subprocess has a timeout. The 8-hour training is entered only after the cloud W&B Secrets connectivity and the CUDA checkpoint/resume preflight pass.

Official rule references: [Notebook specifications](https://www.kaggle.com/docs/notebooks), [GPU quota](https://www.kaggle.com/docs/efficient-gpu-usage). The actual quota and final state are as read back from the account CLI/API.

## Launch and real-time monitoring verification

At 2026-09-24 21:07 UTC it was verified that R1 version 4 was running on a Kaggle GPU T4 x2, and the two independent training processes had produced real updates. The W&B read-back shows control at 200 updates and about 6.48 million learner-side decisions, and half_lr at 196 updates and about 6.33 million learner-side decisions; the actual policy LRs are `1e-5` and `5e-6`, and the critic is `1e-4` for both. Each run has 61 user configuration items and over 130 summary fields (including training progress, statistics and metadata); this is not a playing-strength result, and the first periodic evaluation is not yet due.

- [Original-LR training curve](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r1-control)
- [Half-LR training curve](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r1-half_lr)

The latest account read-back shows 0.44 hours used and 29.56 hours remaining, both including earlier speed tests. This round is conservatively reserved at the single-session maximum of 12 hours, and the session time already used has not been double-counted against the full reservation. The Codex account's shared weekly quota has 71% left; other windows did not return. The check automation `guanzero` is set to every 30 minutes; it stays quiet when healthy and notifies only on important changes.

The evidence is saved in `.work/kaggle-continuation-20260924/latest-check.json`, `wandb-live-proof.json` and `state.json`. After the user's authorization, the key was saved and linked to the Kaggle Secret; both the cloud CPU connectivity preflight and the current GPU training upload passed. The current version uses the editor's "run on GPU for this run only"; the default CPU draft setting shown by the remote pull cannot represent the actual current allocation.

## R1 complete and R2 re-verification

On 2026-09-25 all R1 outputs were retrieved and verified; see [R1 results and the R2 frozen selection rule](kaggle-r1-results-2026-09-25.en.md). The first round's internal results support continuing to re-verify, but do not support declaring half LR better than the original LR.

At 05:13:59 UTC version 5 was submitted through the editor in the same private Notebook, version name `R2 Second Seed LR Comparison 8h`. The UI read-back shows GPU T4 x2; the remote code AST is exactly identical to the local frozen code, SHA256 `7fdf92cd6b989db52613ea0ae54b6b6bd11c65858352f564ef35443b38510ed4`. The Secret stays linked, and the inputs are still the two authorized private Datasets.

This round's training seed is 2026092602 and the endpoint development seed 2026092612; the original-LR and half-LR groups are rerun from the same five-hour start and Adam state, 8 hours per group. The current working directory is `.work/kaggle-continuation-20260925-r2/`; the shared check scripts and state remain in the original `.work/kaggle-continuation-20260924/`, and read the W&B run IDs dynamically according to the current round.

- [R2 original-LR curve](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r2-control)
- [R2 half-LR curve](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r2-half_lr)

Before launch the campaign had used about 8.19h, the current R2 conservative reservation is 12h, a total of 20.19h; R3 has still not started. At 05:15 UTC the account had about 21.69h remaining. All spending is free quota, paid $0. The next round must first retrieve and verify this round's output and then decide from the result, and cannot enlarge the campaign's 29.75h cap across quota refreshes.

At 05:18:40 UTC it was verified that both R2 arms had 14 real training updates, each with about 463,000 learner-side decisions; the correct seed and actual LR, finite numeric metrics and live heartbeat all passed. The save/restore preflight on both GPUs completed, and formal training has started. Each run has 61 user configuration items; monitoring has been switched to R2, waking every 30 minutes and staying quiet when healthy. The account's Codex weekly quota has 63% left, other windows unknown. The evidence is `wandb-live-proof.json` and `submission-proof.json` in the R2 directory; the default model was not replaced.

## R2 complete and R3 continued training

On 2026-09-25 at 13:31 UTC R2 was confirmed COMPLETE, and all 178 artifact SHAs and the raw pairing data audit passed. See [R2 results and the third round's frozen decision](kaggle-r2-results-2026-09-25.en.md) for details. The equal-weighted main net level difference of the two rounds supports choosing half LR, but the low-lead style shows a replicated degradation, so no overall advantage is claimed.

At 13:47:46 UTC the same private Notebook version 6 was submitted (scriptVersionId 352705092). The actual UI is GPU T4 x2; the remote AST is consistent with the local SHA256 `4eb5adc00703f36c53d6d313cbc25e4d7178fc702f77e0d43681e4dfc3beb164`. The Secret stays ticked, and the added private Dataset contains only the two verified parent models and a manifest, about 132 MB. The smoke/save/restore on both GPUs all passed, and the script began formal training at 182.804 seconds.

R3 continues training the R1/R2 half-LR endpoints for 10 hours each, using different fixed seeds, to check the effect of further training; the lineage_r2 endpoint is fixed in advance as the main candidate. The two lines use the same rebuilt league, keep their own Adam, and reset counters and environments. The algorithm source is still 4940246. The development evaluation of each line every two hours now includes confidence intervals; the final internal evaluation uses the independent seed 2026092691, with results recorded in final_internal/*. The model is not selected on the final data.

- [R1 lineage continued-training curve](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r3-lineage_r1)
- [R2 lineage continued-training curve (fixed main candidate)](https://wandb.ai/mcraenanren-university-of-toronto/guanzero/runs/kg26r3-lineage_r2)

Before launch the campaign had used a cumulative 16.38h, the R3 conservative reservation is 12h, a total of 28.38h, below the 29.75h cap; the script's actual deadline is 11.5h, paid $0. Monitoring continues every 30 minutes and stays quiet when healthy. The DanLM local CPython3.12/macOS environment has completed an independent smoke seed 2026092680, with 4/4 whole deals valid and 0 excluded; the final seed 2026092699 has not been used, and after the models are retrieved a CPU inference with a deadline and a raw whole-deal pairing audit are needed.

At 13:51:48 UTC the actual W&B read-back confirmed that both R3 lines completed 4 formal updates, each with about 133,000 learner-side decisions; the actual policy LR is 5e-6 and critic LR 1e-4, the metrics are finite and the heartbeat is fresh. Each run has 63 user configuration items. The current quota is 16.55h used / 13.45h left; the completed sessions' 16.38h plus the current full reservation of 12h is unchanged. The evidence is in the R3 directory's submission-proof.json and wandb-live-proof.json. The automation has been switched to R3, checking every half hour and staying quiet when healthy.
