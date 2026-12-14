[中文](kaggle-r3-results-2026-09-26.md) | **English**

# Kaggle R3 internal final validation — 2026-09-26

The third training round and its internal final validation have finished. Kaggle version 6 is COMPLETE, and the models and raw data were fully retrieved. The primary candidate fixed in advance, lineage_r2, obtained a positive net level difference and full-match results both against the five-hour baseline and against its own R2 parent model; the independent confirmation of lineage_r1 against its parent model is still uncertain in net level difference. The final DanLM comparison is now complete: of 4,000 groups, 3,995 are valid for all models, and the paired improvement interval crosses zero, so no improvement is confirmed. See the overall report for details. The default model was not replaced.

| Fixed-endpoint comparison | Same-deal net level difference / deal (95% bootstrap CI) | Full-match win rate (95% Wilson CI) |
|---|---|---|
| R1 lineage vs five-hour baseline | +0.111125 [+0.071747, +0.150250] | 594/1000 = 59.4% [56.3259%, 62.4021%] |
| R1 lineage vs R1 parent | +0.032000 [-0.006125, +0.071500] | 531/1000 = 53.1% [50.0010%, 56.1752%] |
| Primary candidate R2 lineage vs five-hour baseline | +0.160000 [+0.121500, +0.198884] | 566/1000 = 56.6% [53.5087%, 59.6408%] |
| Primary candidate R2 lineage vs R2 parent | +0.040375 [+0.001625, +0.081000] | 565/1000 = 56.5% [53.4082%, 59.5420%] |

Independent final seed 2026092691; each comparison uses 4,000 whole duplicate deals, 1,000 full matches and eight styles, with zero deals/matches excluded. The four primary net-level bootstrap intervals (2,000 resamples) and the match Wilson intervals were all recomputed independently from the raw records; the paired two-leg scores of the 68 duplicate evaluation units and all match records were checked. The confidence intervals are conditional on these fixed models and do not represent general training-seed variance. Full-match results and per-deal net level difference are different metrics and should not be mixed.

The lower bound of the full-match interval for R1 lineage vs its parent is 0.50001025, barely above 50%; together with the net-level interval crossing zero, it cannot be described as a robust independent replication. The net-level interval for R2 lineage vs its parent is also only slightly above zero. The candidate choice was fixed before training and the endpoint hash was saved before the final evaluation; R1 lineage is not chosen instead based on this result, no model is chosen from periodic-probe peaks, and the final set is not used to keep tuning.

## Style results and limitations

The table below is the same-deal "endpoint's net level difference against that style" minus the "reference model's net level difference against that style". All style results are kept; all are secondary intervals without multiple-comparison correction. The style means were checked against the raw scores, and the intervals follow the raw computation in the already verified file; not all style bootstraps were rerun.

| Style | R1 vs baseline | R1 vs parent | R2 vs baseline | R2 vs parent |
|---|---|---|---|---|
| greedy | +0.03012 [-0.00637, +0.06550] | +0.00825 [-0.02625, +0.04400] | +0.04000 [+0.00412, +0.07662] | +0.00237 [-0.03389, +0.03638] |
| styled:bomb-happy | +0.08038 [+0.03886, +0.12088] | +0.00363 [-0.03450, +0.04263] | +0.07075 [+0.02637, +0.11239] | +0.02625 [-0.01450, +0.06738] |
| styled:bomb-shy | +0.02750 [-0.00800, +0.06063] | +0.00487 [-0.02751, +0.03600] | +0.03850 [+0.00675, +0.07187] | +0.00150 [-0.03037, +0.03263] |
| styled:high-lead | -0.00525 [-0.02226, +0.01188] | +0.00137 [-0.01550, +0.01887] | -0.00438 [-0.02113, +0.01250] | -0.00762 [-0.02350, +0.00762] |
| styled:low-lead | -0.00600 [-0.03100, +0.01950] | -0.02650 [-0.05063, -0.00250] | +0.02325 [+0.00050, +0.04663] | -0.00537 [-0.02775, +0.01800] |
| heldout:0 | +0.00962 [-0.00025, +0.01912] | +0.00637 [-0.00325, +0.01613] | +0.00487 [-0.00513, +0.01537] | +0.00275 [-0.00750, +0.01337] |
| heldout:1 | +0.01562 [+0.00287, +0.02825] | +0.00050 [-0.01150, +0.01188] | +0.00838 [-0.00525, +0.02125] | -0.00187 [-0.01400, +0.01075] |
| heldout:2 | +0.00737 [-0.00650, +0.02038] | -0.00112 [-0.01400, +0.01150] | +0.00887 [-0.00475, +0.02125] | +0.01063 [-0.00250, +0.02300] |

R1 lineage vs its parent regresses on the low-lead style at -0.02650 [-0.05063, -0.00250]; for the primary candidate R2 lineage vs its parent, all eight style intervals cross zero. In the earlier R1/R2 learning-rate comparison, half LR vs original LR was clearly negative on the low-lead style in both rounds (-0.04425 / -0.04600); this known weakness must be kept in view, and passing the primary-metric gate must not be read as an across-the-board advantage.

## Training, retrieval and budget

The algorithm source was frozen at 4940246fbd520ff6bd9e246e729f425b69dfcba8. Each of the two model lines kept the weights and Adam state of its own half-LR parent, with policy LR 5e-6 and critic LR 1e-4; 1024 env / rollout 64 / epochs 4 / minibatch 8192 / engine 1 / torch 1, one T4 each. Training seeds 2026092603 / 2026092604. The original league was rebuilt in common, with the five-hour baseline and the two parent models added; environments, counters and league statistics were reset, so this is a warm start.

The two lines trained for 36,000.30 / 36,001.82 seconds, completed 5,652 / 5,568 updates, and made 181,748,733 / 179,156,611 learner decisions. The W&B metrics from training and the periodic development probes are kept separately; the final results use the final_internal namespace.

The Kaggle UI shows a successful run of 37,332.6 seconds (10h22m13s); the script completion is success=true, all_children_stopped=true, and the script timer reads 37,307.756 seconds. All 207 manifest files, 5,098,415,347 bytes in total, match their SHA256; W&B and other outputs are saved as well. The full evidence and all models, optimizers, leagues, configs, logs and sources are kept in .work/kaggle-continuation-20260925-r3/results.

The session total for this campaign is about **26.75 hours** (about 8.19h each for R1/R2, plus the R3 provider time), below the 29.75h cap, with **$0** paid. The quota display for the first two rounds has 0.01h precision, so the total is approximate. The account quota refresh to 30h on September 26 does not add to this authorization; the current cloud session has been terminated, and no new training will start automatically.

Key SHA256 values:

- R1 lineage final endpoint: `d6900e33b1813fe399281fcef49234c89f82137ac6155fe4790071ad0d7cb58e`
- R2 lineage primary candidate: `60d7bf62e93f6ddc2ea27729dfb033de9801e75bd2340ea69b2684febd4b1a15`
- runner: `4eb5adc00703f36c53d6d313cbc25e4d7178fc702f77e0d43681e4dfc3beb164`
- artifact manifest: `6bcd61712cabb49c219c42311de47a7f1422f35e9808a351e0ebc08d413a7c86`

## DanLM final comparison complete

Each of the three models completed 4,000 same-deal groups; 3,995 are valid for all, with 5 mirror_failed groups excluded; the raw 24,000 records, file hashes and paired bootstrap were independently verified. The local job exited normally, and no training was extended or added. The primary candidate's paired net level difference against the five-hour baseline is +0.032666 [-0.006762, +0.072841], and against its parent +0.005757 [-0.031045, +0.043680]; neither confirms an improvement.

[Final overall report with the full limitations](kaggle-campaign-results-2026-09-26.en.md).
