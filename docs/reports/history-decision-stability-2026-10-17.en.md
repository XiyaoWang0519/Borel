[中文](history-decision-stability-2026-10-17.md) | **English**

# Q stability and decision value after enlarging the card-assignment sample

Date: 2026-10-17. Status: the fixed budget of 40,960 deals is fully complete, with no exclusions. The user authorized increasing the number of card assignments (sampled hidden-card deals) per action, first checking the stability of the valuations and the ranking, and then retesting the decision value of true identity and public history with independent card assignments. Local CPU only, all models frozen, no PPO started.

2026-10-17 follow-up: the [thousand-assignment recheck](history-decision-precision-2026-10-17.en.md) completed another 327,680 deals, keeping this round's positions and candidates, with 512 assignments per group for valuation, the choices sealed after pooling, and 1,024 independent assignments for evaluation. The strict ranking is still not stable, and the new identity scheme did not exceed the stronger new prior; the positive increment of this round's old identity scheme over the weaker old prior is still retained on the new evaluation assignments. The raw results of this round's 64/64/128 assignments are kept below.

**Enlarging the sample reduced the Q valuation noise, but the action ranking is still unstable; the point estimates of the independently evaluated gain from true identity and public history are positive, but the intervals still span zero, so a stable positive-gain task that PPO could be accepted on has not yet been established.** For each action, groups A and B first value it with 64 assignments each, the pooled 128 lock the choice, and another 128 are used for evaluation. The independent gain of true identity over the prior scheme is +0.03467, with a paired world bootstrap 95% interval under fixed information sets of [−0.02246,+0.09106]; public history is +0.01099, [−0.00244,+0.02466]. The unit is the PPO team return for the deal, not percentage points of win rate.

## Fixed design

It reuses the 8 hand information sets, 4 frozen opponents, 5 candidates at each, 32 public histories and the original count-table posterior of the [first CPU screening](history-decision-value-2026-10-17.en.md). The candidates and histories were checked item by item against the old artifacts, and are not filtered or replaced according to the old returns. What is new this time is the valuation, recheck and evaluation card assignments; it is not a new confirmation set of hand distributions.

For each opponent and each candidate, two disjoint sets of 64 card assignments are used for valuation, called A and B. The two valuation groups for all 8 positions are completed first, the stability is recorded, and the action choices of the prior, true identity, public posterior and actor greedy FULL/ROUND for A64, B64 and the pooled128 after merging are written to files and sealed with a SHA256. Only then are the other 128 independent card assignments started for evaluation. All new seeds are disjoint from the seed sets of the first round and of the other splits.

The total budget is `8×4×5×(64+64+128)=40,960` scored-deal branches. Each group is chunked into blocks of 16 worlds to limit memory; the same world is paired across all types and candidates, and seat-independent random streams ensure independence from the block order. Each branch takes only the return of the complete first deal, and exceeding the fixed number of steps raises an error, so slow deals cannot be dropped. The budget does not change with the results.

The trained weights, the same healthy control endpoint, the frozen Transformer opponents u2623/u20264/u35588/u86800, level 2, seat 0 leading first, and the fixed continuation that sees only the history of the scored deals are all as in the first round. The average over the other three players' private cards compatible with one's own legal observation is taken first, and then the action is chosen; true identity is used only for experiment scheduling and the identity scheme, and is not fed into the actor. The evaluated quantity is the PPO team `seat_return` for the deal.

## Stability rules

On the first 8, 16, 32 and 64 worlds of A and B respectively, Q values, the top choice and the pairwise ordering among candidates are compared. Within a root node, the prior, the four true identities and the four public posteriors are each computed:

- Top-choice agreement rate; pairwise ordering agreement rate, where the same strict order counts 1, a reversed order counts 0, a tie on one side only counts 0.5, and a tie on both sides counts 1.
- RMSE between the two groups' Q; the gap that each group's best action has in the other group's valuation, averaged over both directions.
- The proportion for which the gap of the actions chosen by both sides in the other group is no more than 0.1 deal return.

The descriptive stability threshold fixed before the run is: with 64 worlds per group, both the top-choice agreement rate and the pairwise ordering agreement rate of the 32 true-identity conditions reach 80%. This is only a screening criterion and does not guarantee that the truly best action has been estimated. Also reported are the Q standard error of the pooled128, the gap between the top and second choices, and the standard error of the difference computed paired on the same world; the intervals of these selected differences are not corrected for selection or multiple comparisons and are descriptive only.

Whether or not this threshold is passed, the predetermined independent evaluation is completed, and the limits of the valuation stability are stated truthfully. The evaluation stage only reads the sealed actions and does not re-choose actions according to the evaluation returns.

## Q and ranking stability results

The table below is computed over the four true identities within each information set and then averaged with equal weights over the 8 information sets; the Q RMSE is therefore the mean of the per-information-set RMSEs.

| Card assignments per group | Top-choice agreement | Pairwise ordering agreement | Q RMSE between the two groups | Two-way cross-action gap |
|---:|---:|---:|---:|---:|
| 8 | 37.50% | 60.94% | 0.88090 | 0.53906 |
| 16 | 28.13% | 56.09% | 0.66608 | 0.36523 |
| 32 | 25.00% | 57.97% | 0.52209 | 0.24854 |
| 64 | 46.88% | 66.09% | 0.36977 | 0.11523 |

More samples clearly reduced the Q numerical difference and the cross-action gap, but the top choice and the full ranking did not stabilize to the predetermined threshold. With 64 assignments per group, the proportion for which both sides' top choices differ by no more than 0.1 in the other's valuation is 46.88%; this is also not enough to explain all the disagreements as ties with negligible effect.

After pooling 128 assignments, the median Q standard error of a single type-action is 0.18766; the median gap between the chosen top two is 0.09375, and the median standard error of its paired difference is 0.18307. In most positions the action gap is still smaller than the valuation noise. The top choice comes from these valuations, so these gaps also carry a selection effect, and their uncorrected intervals cannot be used to declare an action reliably optimal.

Of the 32 type conditions, the pooled128 true-identity scheme changes the prior scheme's action 19 times, and the public posterior scheme 1 time. All choices were sealed before the independent evaluation; whether these changes bring a gain is decided by the independent evaluation.

Compared with the actions chosen by the first round's 6 assignments, the pooled128 true-identity actions agree only 8/32, and the prior actions agree 3/8. This shows that the first round's small-sample choices were unstable; it is not that the actor or the opponents changed.

## Decision gain on independent card assignments

The main scheme is the pooled128 fixed before the run. The evaluation mean of the true-identity scheme is 1.19067, of the prior scheme 1.15601, and of the public-history scheme 1.16699. Of the returns at the 8 information sets corresponding to the 19 action changes of true identity, 4 are positive, 3 negative and 1 zero; the public-history scheme changes the action in only 1 type condition, and all of its positive point estimate comes from this one place.

| Gain of the pooled128 scheme over the prior | Point estimate | World bootstrap 95% interval over the fixed 8 positions | Information-set bootstrap 95% interval |
|---|---:|---|---|
| True identity | +0.03467 | [−0.02246,+0.09106] | [−0.02344,+0.09814] |
| Public-history posterior | +0.01099 | [−0.00244,+0.02466] | [0,+0.03296] |
| Current actor greedy ROUND | −0.06323 | [−0.12549,+0.00073] | [−0.22827,+0.05273] |
| Current actor greedy FULL | −0.06323 | [−0.12549,+0.00073] | [−0.22827,+0.05273] |

The fixed-information-set interval independently resamples the 128 evaluation worlds at each position, keeping the four-type and action comparisons of the same world paired; it treats the information sets, histories, weights and sealed choices as fixed, and describes only the Monte Carlo uncertainty of this round's evaluation. The information-set interval resamples the 8 information sets paired. Both are exploratory intervals from 10,000 resamples, with no multiple-comparison correction; 8 reused information sets are not enough to confirm a gain on unseen positions.

The lower bound of the information-set interval for public history is zero because 7 choices are completely unchanged, while the return point estimate at the single changed place is positive. This bootstrap only resamples the point estimates of those information sets and cannot reflect the evaluation noise at the single changed place; its fixed-information-set world interval still contains negative values, so a positive gain cannot be declared on this basis.

Under these 32 public histories the current actor's greedy initial choice is still the same as ROUND, so the returns of the two are equal sample by sample; its mean return is 1.09277. The expected return of the full softmax over the initial action was not measured. Compared with the first round, the actor weights are completely unchanged; the move of the gain over the prior from positive to negative involves the change in the Q scheme's choices and the independent evaluation sample, and cannot be interpreted as a decline in actor strength.

The two separately valued groups' schemes were also scored on the same independent evaluation by their sealed choices, with the results below. The reference of each row is the prior action chosen by that scheme itself, so the three rows cannot be treated as independent experiments or subtracted directly into a recipe gain under a unified baseline.

| Action-selection scheme | True-identity gain | Information-set 95% interval | Public-history gain |
|---|---:|---|---:|
| A64 | +0.00537 | [−0.06030,+0.08081] | 0 |
| B64 | +0.02856 | [−0.01074,+0.06348] | −0.00317 |
| pooled128 main scheme | +0.03467 | [−0.02344,+0.09814] | +0.01099 |

The plug-in identity value on the pooled128 action-selection table is +0.06470, and the independent evaluation is +0.03467. Compared with the first round's large optimistic bias, the two are closer, but the ranking recheck and the independent gain interval still do not pass the stable-positive-gain judgment. Under exact Q the identity value should be non-negative; what this experiment evaluates is the actual scheme chosen by noisy Q, which is still not an upper bound from an exact identity oracle.

## Conclusion and boundaries

This round completed the sequence of "add samples, recheck the ranking, then evaluate independently", without dropping information sets because the stability threshold was not passed, and without adding budget after seeing a positive point estimate. The two valuation groups show that the Q values are closer, but the best action is not yet chosen reliably; the independent evaluation also did not prove that identity or the current public posterior can bring a stable gain.

The conclusion is still limited to these 8 opening hands, 5 candidates, four known old opponents, and a single initial action with a fixed continuation. The maximum posterior probability is still about 26.97% on average, with no re-tuning of the temperature or training of a decoder. Small gains may be masked by valuation noise; beyond-candidate actions, multi-step counters, other levels and mid-deal nodes are also not covered. This round's negative acceptance cannot be used to infer that public history has no value in general, nor to confirm the root cause of the fusion structure.

If work continues, priority should go to the task and the reliability of Q selection, for example constructing positions with more decision difference on data separate from the formal confirmation, and rechecking the gain of the sealed actions. This round does not expand the budget, change the posterior recipe, train native/history4, or start PPO.

## Code and artifacts

Implementation: [history_decision_stability.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_decision_stability.py). Tests: [test_history_decision_stability.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_decision_stability.py).

19 related tests passed before the run, including the boundary of the original information sets, no re-selection in the independent evaluation, the distinction between near-ties and ranking changes, paired differences cancelling shared noise, separation of card-assignment seeds, and the real engine's block-wise returns being exactly identical to the whole-batch rollout returns.

The local artifacts are in `.work/history-decision-stability-2026-10-17/`. `protocol.json` writes the budget and the source/checkpoint identities before the scored rollouts; `root-XX/estimate-{a,b}/` hold the two groups' blocks and the complete raw tables; `stability-summary.json` and `estimation-complete.json` are generated before the evaluation. The latter holds the hashes of all `sealed-choices.json`; the evaluation stage verifies the hashes at both its start and its end. `source-snapshot/` holds snapshots of the key source code.

`evaluation-summary.json` holds the full results and both kinds of intervals of the main scheme and the two recheck schemes; `root-XX/evaluation/` holds the raw tables of the independent evaluation. `validation-analysis.json` re-stitches all blocks and recomputes the 40,960 returns, action choices and stability statistics, verifies that all new seeds are separate from the old trial and the other splits, and that all sealed choices, the key source code and the identities of the five checkpoints remain consistent. `complete.json` records completion, with no extra training.

The local CPU rollouts took 644.07 seconds in total, about 10.73 minutes; this excludes loading, statistical calibration, tests and post-processing, and is not a throughput comparison. PyTorch 2.14.0, NumPy 2.5.3, a single torch thread and a single engine thread. The new instrument tests and the earlier related tests total 19 passed; there was also a small-model instrument round, not counted in the formal 40,960 deals. The first round's 2,880-deal result is kept and not merged into this independent evaluation.

A rerun needs the original checkpoints, the public histories and the matching model source, and cannot be ported by the `.work/` paths alone. This round continues to use the matching `train` in `.claude/worktrees/heuristic-kirch-e482e8`; the model file SHA256 is `8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`, and the control checkpoint SHA256 is `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7`. Run from the project root; `python` needs torch/numpy and must match the existing Python 3.12 engine extension:

```sh
PYTHONPATH="$PWD/.claude/worktrees/heuristic-kirch-e482e8:$PWD:$PWD/python:$PWD/oracle" \
  python bench/history_decision_stability.py --stage estimate --output .work/history-decision-stability-repeat
PYTHONPATH="$PWD/.claude/worktrees/heuristic-kirch-e482e8:$PWD:$PWD/python:$PWD/oracle" \
  python bench/history_decision_stability.py --stage evaluate --output .work/history-decision-stability-repeat
```

estimate must be fully complete before evaluate can start; the output directory must be a new directory. No change was made to the engine, trainer, production configuration or checkpoints.
