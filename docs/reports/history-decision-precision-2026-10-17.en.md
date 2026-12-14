[中文](history-decision-precision-2026-10-17.md) | **English**

# Q Stability and Local Decision Value Under a Thousand Deals

Date: 2026-10-17. Status: the fixed budget of 327,680 rollouts is fully complete and independently recomputed, with no exclusions. The user authorized continuing to increase the number of sampled deals per action at the original 8 information sets, first re-verifying Q and the action ordering, and then separately evaluating the gain from true identity and public history. This round used local CPU only and did not train PPO.

**More deals markedly reduced the numerical fluctuation of Q, but the strict top choice is still not stable. The new pooled1024 identity scheme has a gain of −0.00076 relative to the stronger prior scheme, with a 95% interval for the separate evaluation, fixing these 8 spots, of [−0.01227,+0.01102]; the current public posterior did not change any action.** This does not mean the theoretical value of identity is zero: the positive gain of the old identity scheme relative to its weaker old prior still exists on the new deals and must be kept; but the absolute return of the old identity scheme is still lower than that of this round's new prior scheme. The following distinguishes these baselines; all gains are in units of the PPO this-deal team `seat_return`, not win-rate percentage points.

## Budget fixed before the run

We continue to use the 8 hand information sets, four frozen Transformer opponents, 5 candidates per spot, and 32 public histories from the [first screening](history-decision-value-2026-10-17.en.md) and the [64-plus-64-deal re-verification](history-decision-stability-2026-10-17.en.md). Our own hand, seat, level, posterior, actor top choice, and candidates were all checked item by item against the original artifacts; no samples were replaced and no predictor changed based on the gains of the first two rounds.

| Purpose | Deals per type and candidate | Scored-deal branches |
|---|---:|---:|
| Independent valuation A | 512 | 81,920 |
| Independent valuation B | 512 | 81,920 |
| Pooled selection | A+B total 1,024 | Reuses the two above, no new games |
| Independent evaluation | 1,024 | 163,840 |
| Total | 2,048 independent worlds | 327,680 |

Relative to the previous round, the number of deals in each valuation group and in the independent evaluation was increased 8 times. Here 2,048 is the total number of new deal worlds per information set; the four types and five candidates are paired across these worlds and cannot be counted as more independent information sets.

This round generated 16,384 new deal seeds for all 8 spots; they overlap neither the 2,192 seeds of the first two rounds nor each other. The evaluation deals of the first two rounds are not merged into the new valuation or the new evaluation.

At most 4 local CPU processes divide the work by information set, each process fixed to a single torch thread, a single engine thread, and chunks of 16 worlds at a time. The test of consistency between independent processes and serial rollout returns passed. The model is frozen, and the continuation, temperature 1, first-deal terminal return, and information boundary all follow the earlier instrument: first average over compatible private hands, then choose the action by type probability, and the actor input has no true identity or other seats' private hands.

## Order of valuation and evaluation

First complete both valuation groups A and B for all information sets, and compare, on the first 64, 128, 256, and 512 worlds of each group, the Q RMSE, top-choice agreement rate, pairwise-ordering agreement rate, and bidirectional cross-action gap. We continue to use the original descriptive threshold: at the highest sample count, both the true-identity top-choice agreement rate and the pairwise-ordering agreement rate reach 80%; additionally reported is the share of cases where both sides' cross-action gaps are no more than 0.1 this-deal return. It is not a statistical guarantee of the exactly optimal action.

Then the action choices for A512, B512, the pooled pooled1024, and each predetermined nested sample size are written to files and sealed with SHA256. Independent evaluation starts only after all 8 spots are sealed. Whether or not the stability threshold is passed, the predetermined evaluation is completed, unstable positions are not excluded, and no deals are added on the fly.

The main scheme is pooled1024, and A or B is not chosen based on the final gains. The gain is the selected action's PPO this-deal team `seat_return` relative to the prior action of the same scheme, with true identity, the public-history posterior, and the current actor greedy FULL/ROUND reported separately. The world bootstrap over the fixed 8 spots keeps the type-and-candidate pairing within the same world; the information-set bootstrap keeps 8 clusters; both kinds of interval are exploratory descriptions.

## Re-verification results for Q and ordering

The table below computes over the four types within each information set and then averages the 8 spots with equal weight. Q RMSE is the mean of each spot's RMSE; the bidirectional cross gap is the gap of both sides' optimal actions in the other side's valuation table, descriptive only and not a true regret.

| Worlds per group | True-identity top-choice agreement | Pairwise-ordering agreement | Q RMSE | Bidirectional cross gap | Both sides' gaps no more than 0.1 |
|---:|---:|---:|---:|---:|---:|
| 64 | 59.38% | 70.16% | 0.28145 | 0.09619 | 65.63% |
| 128 | 46.88% | 73.91% | 0.22326 | 0.08936 | 56.25% |
| 256 | 43.75% | 77.66% | 0.16934 | 0.06598 | 53.13% |
| 512 | 46.88% | 78.75% | 0.12226 | 0.03748 | 84.38% |

The numerical difference of Q and the valuation impact of ordering disagreements shrank, but the strict top choice did not converge to the 80% threshold. At the highest sample count the ordering agreement rate is close to the threshold, while the top-choice agreement rate is still low. At 512 deals per group, the top-choice agreement rate is 75% for both the uniform prior and the public posterior, and the pairwise-ordering agreement rates are 91.25% and 90.94% respectively. These results support more precise valuation and cannot be written as having reliably determined each type's optimal action.

After pooling 1,024 deals, the median standard error of the single-type action Q is 0.06654; the median gap between the top and second choice is 0.04346, and the median standard error of the paired difference is 0.07148. The action gap is still often smaller than the valuation noise. The top choice is selected from the same valuation table, and the difference intervals are not corrected for selection and multiple comparisons, so one cannot declare the exactly optimal action from them.

The pooled1024 true-identity scheme chose differently from the prior scheme in 8/32 selections, and the public posterior in 0/32. All actions were sealed before the independent evaluation began, so the evaluation gain of the public posterior is identical to the prior sample by sample; this does not mean public history generally has no decision value.

At the highest sample count, 17/32 type conditions have inconsistent top choices, of which 12 have both sides' cross gaps within 0.1 and the other 5 have at least one side exceeding 0.1. Compared with reporting only the strict top choice, this describes the size of the remaining disagreement more accurately. Relative to the previous round's pooled128, the pooled selection has an identity-action agreement rate of 46.88% and a prior agreement rate of 37.5%; the increased samples also changed the reference scheme, so cross-round gains cannot be taken directly as repeated estimates of the same policy effect.

## Main results on independent deals

For each action another 1,024 evaluation deals were taken, and the selections of the main scheme and the two re-verification schemes were all sealed before the evaluation began. Both kinds of interval below resample 10,000 times, with no multiple-comparison correction. The fixed-information-set world bootstrap resamples worlds at each spot and keeps the type-and-candidate pairing within the same world; it fixes these 8 spots, the history, the weights, and the sealed selections, and describes the evaluation Monte Carlo uncertainty. The information-set bootstrap resamples the 8 clusters in pairs; these are repeatedly used positions and do not constitute confirmation on unseen positions.

| pooled1024 initial scheme | Mean return on independent evaluation | Gain relative to the new prior | Fixed-info-set world 95% interval | Info-set 95% interval |
|---|---|---|---|---|
| New prior Q scheme | 1.17862 | 0 | Reference | Reference |
| True-identity Q scheme | 1.17786 | −0.00076 | [−0.01227,+0.01102] | [−0.01093,+0.00952] |
| Public posterior Q scheme | 1.17862 | 0 | Same action, identical sample by sample | Same action, identical sample by sample |
| Current actor greedy ROUND | 1.08099 | −0.09763 | [−0.11774,−0.07715] | [−0.21823,−0.00870] |
| Current actor greedy FULL | 1.08099 | −0.09763 | [−0.11774,−0.07715] | [−0.21823,−0.00870] |

The identity scheme's gains across the 8 information sets are 2 positive, 4 negative, and 2 zero. Its interval bounds the gain of the policy selected by this finite valuation under these fixed conditions, not an upper bound on the identity-optimal value under exact Q. The ordering of single-type actions is still unstable, so it cannot be written as "the value of true identity is at most 0.011".

The zero of the public posterior comes from 32/32 actions matching the prior; the [0,0] interval is a consequence of policy identity, not a proof of exactly zero value for all ways of exploiting public history. The current count-table posterior did not re-tune its temperature or decoder, and the maximum category probability is still about 26.97% on average. The greedy actor FULL/ROUND initial actions are also identical, and the gain of the full initial softmax was not measured.

Under this round's extra rollout budget, prior Q planning has +0.09763 more return than the greedy initial action of the same actor, with a fixed-information-set interval of [+0.07715,+0.11774]. This shows that planning within these candidates has realizable gain, but it does not show that the new identity scheme gains further on top of it. This comparison is only a local reference of the initial action and fixed continuation, not a conclusion about complete playing strength or general planning gain at the same inference budget.

The two separately valued schemes sealed in advance were also scored on the same evaluation table:

| Action-selection scheme | Identity gain | Info-set 95% interval | Public posterior gain |
|---|---:|---|---:|
| A512 | −0.00467 | [−0.01678,+0.00626] | 0 |
| B512 | −0.00681 | [−0.01968,+0.00494] | 0 |
| pooled1024 main scheme | −0.00076 | [−0.01093,+0.00952] | 0 |

Each row's identity gain is relative to its own selected prior action, so differences between rows cannot be taken directly as policy improvements under a common baseline. The plug-in identity value within the pooled1024 valuation table is +0.00732 and the independent evaluation gives −0.00076; the former passes through a maximum selection and is not proof of gain.

## Positive result of the old scheme and baseline controls

The following is a descriptive analysis added after the main results were complete, with no new rollouts and no re-selection of actions. The previous round's sealed pooled128 selections were scored directly on this round's new evaluation deals:

| Previous round's sealed scheme | Mean return on this round's new deals | Gain relative to old prior | Fixed-info-set world 95% interval |
|---|---|---|---|
| Old prior | 1.11496 | 0 | Reference |
| Old true-identity scheme | 1.13852 | +0.02356 | [+0.00452,+0.04211] |
| Old public posterior | 1.11337 | −0.00159 | [−0.00668,+0.00354] |

The information-set interval for the old identity scheme's gain is [+0.00089,+0.04901]. This weak positive result on independent deals must be kept, and this round's near-zero gain of the main scheme cannot be summarized as "no identity scheme has any gain". But the old prior is 0.06366 lower than the new prior, and the old identity scheme itself is also 0.04010 lower than the new prior, so the old scheme's positive increment still cannot prove that it surpasses the current, better type-blind action choice.

A type-matching control with a fixed policy was also done: keep the action marginal distribution used by the identity scheme and randomize the actions to be independent of the true type. The compared quantity is `mean_z Q_z(a_z) − mean_{z,z'} Q_z(a_z')`. This checks the contribution of matching actions by type; the reference is the same action mixture, not the best type-blind action.

| Type-matching scheme | Gain relative to independent action mixture | Fixed-info-set world 95% interval |
|---|---|---|
| Old pooled128 identity mapping | +0.00691 | [−0.00511,+0.01854] |
| New pooled1024 identity mapping | +0.00770 | [−0.00130,+0.01685] |

Neither of these two additional comparisons reliably established a matching gain, and neither was corrected for multiple comparisons. They show that we cannot yet attribute all of the old scheme's gain over the old prior to type exploitation; likewise, we cannot assert from them that type exploitation has no potential value. The multiple analyses above reuse the same evaluation table and cannot be accumulated into additional independent experiments.

## Judgment and boundaries for follow-up

This round raised numerical precision and brought the valuation gap of most top-choice disagreements within 0.1; the strict top choice and the complete ordering still did not pass the predetermined threshold. For these 8 spots and the current candidate set, the latest sealed scheme did not show an identity increment over the stronger prior action, and the public posterior did not change any action. The old identity scheme's positive result against the weak old prior is kept, and the conclusion must not be extended to zero theoretical value for identity.

The task is still limited to four known old opponents, the opening lead, 5 candidates per spot, and a fixed round-only continuation. Potential optimal identity decisions, multi-step counter-play, other positions, complete matches, and other ways of decoding history are not covered by this round. These limits make it not yet sufficient as a positive-gain acceptance problem for the PPO history-adaptation fix; the fusion structure or capacity cannot be confirmed as the root cause from it. This budget has been stopped: no more deals are added, PPO is not started, and the main line is not changed.

## Code and artifacts

Implementation: [history_decision_precision.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_decision_precision.py), reusing the previously frozen rollout and analysis instruments. Tests: [test_history_decision_precision.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_decision_precision.py).

23 related tests passed before the run; new checks include consistency of independent CPU processes with serial returns, separation of new deals from the first two rounds, an ordering check at up to 512 worlds, and that the evaluation must refuse to start after a sealed selection is altered.

Artifact directory: `.work/history-decision-precision-2026-10-17/`. `protocol.json` wrote the budget and the source/checkpoint identities before the official rollout; `seed-validation.json` stores the seed-separation check. `root-XX/` stores inputs, the chunks and full raw returns of each group, stability, Q standard errors, and the sealed selections. `estimation-complete.json` must be generated first before the evaluation can start; its hash is verified at both the start and the end of the evaluation. `source-snapshot/` stores the relevant source.

`evaluation-summary.json` stores the absolute gains of the three predetermined schemes and both kinds of interval. `validation-analysis.json` recomputes, by concatenating all chunks, the 327,680 returns, the sealed selections, the stability, and the summary, confirming that deal separation, action sealing, and key source/checkpoint identities all stayed consistent. `complete.json` records completion. `previous-choice-recheck.json` and `type-alignment.json` store the post-hoc controls above and state their exploratory scope; the related analysis scripts are in the same `.work/` directory, only read existing tables, and added no scored games.

23 related tests passed; the highest-sample-size test, after adding assertions on prefix and full-sample top-choice flips, also passed on its own, to prevent misuse of the old 64-deal statistical upper limit. The small-model instrument rounds added are not counted in the official 327,680 rollouts. The original code, model, and checkpoint were not changed; the first two rounds' data was not mixed into this round's independent evaluation.

The valuation stage took 779.69 seconds of wall clock, and the evaluation stage including summary took 865.18 seconds, about 27.41 minutes in total, excluding preparation, tests, and post-hoc analysis; the sum of the rollout timings across the four processes is about 105.86 minutes, and the two must not be mixed; this is not a speed A/B. PyTorch 2.14.0, NumPy 2.5.3, Python 3.12, CPU. The run needs the existing checkpoint, public history, and matching model source; this round continued to use `train` of `.claude/worktrees/heuristic-kirch-e482e8`, and does not assume main is compatible with the qknorm checkpoint.

To rerun from the project root, use an environment that has torch/numpy and an engine extension matching Python 3.12; the output directory must be a new directory:

```sh
PYTHONPATH="$PWD/.claude/worktrees/heuristic-kirch-e482e8:$PWD:$PWD/python:$PWD/oracle" \
  python bench/history_decision_precision.py --stage estimate --output .work/history-decision-precision-repeat
PYTHONPATH="$PWD/.claude/worktrees/heuristic-kirch-e482e8:$PWD:$PWD/python:$PWD/oracle" \
  python bench/history_decision_precision.py --stage evaluate --output .work/history-decision-precision-repeat
```

Evaluate may be run only after estimate has fully finished and sealed all actions. `.work/`, the checkpoint, and the matching worktree are local evidence and are not delivered automatically with the repository; the report does not treat these paths as portable dependencies. The engine, trainer, production configuration, and every checkpoint were not modified.
