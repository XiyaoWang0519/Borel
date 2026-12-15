[中文](history-next-prediction-2026-11-14.md) | **English**

# u195450 next-play prediction: reader structure × capacity — 2026-11-14

Status: the first two steps authorized by the user are complete. With u195450 and the same filtered opponent pool fixed, separate copies compared the original attention reader, small and large versions of an improved reader structure, and checked whether correct history improves prediction of the opponent's next public play. The main line was not changed, no PPO was trained, no play policy was reconnected, and playing strength was not tested.

**This round established no additional prediction gain from correct history, and gave no evidence that a larger reader would solve the problem.** The validation set selected the zero-history branch back for the original-structure small and large versions and the improved small version; only one optimization seed of the improved large version kept its trained branch, and it did not improve on the new test set. The true-identity reference likewise shows no reliable gain, so the results cannot prove that history is useless, that the whole model's capacity is sufficient, or that the single cause of RL not learning history has been found.

## 1. Frozen identity and new test

- actor: u195450, SHA-256 `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`.
- population: reuses the filtered pool saved by u196664, 20 eligible Transformer snapshots; SHA-256 `a5f4673410c291ecd00b5adaee2869f967ca72412935179ec585876783135fbb`. It is not a main-line pool freshly obtained live.
- Training/validation: reps 0–19 / 20–23 of the original collection, 800 / 160 matches, giving 2,400 / 480 prediction samples respectively.
- Test: seed base `20261114411`, reps 40–47, 20 types × 8 deal seeds × two team orientations, **320 matches, 160 seed groups, 957 prediction samples**. None of the deal seeds overlap with the original collection or with the 320 matches added in the previous round.
- Each match keeps the collection rule of round_index=3 and the first non-forced decision of ours after the current round's public Play events reach 0/20/50. Three of the new test matches have no qualifying capture at threshold=50; the raw samples and the gaps are kept, and samples are not dropped by target class. All 3,837 samples actually saved are in the Play phase and all have a later target.
- While the vector environment waits for a slow lane, some lanes keep advancing, but all features are strictly cut at the saved decision prefix; later logs only generate labels.
- The two opponent seats in each match share one frozen type, and our two seats are u195450; evaluation uses the original pool's conditioned snapshot weights, which is still not the full main-line mixed-seat distribution.

## 2. Prediction task and visible information

The label is: **the 11 action types of the next opponent public Play in the same round, after the actual action we have already observed**. It includes pass, single, pair, triple, full house, straight, consecutive pairs of three, plate, ordinary bomb, straight flush and four jokers. The four-joker target is 0 in training/validation/test, and this round does not evaluate the ability on that single class.

All versions receive the same 545-dimensional current context: our native private query, a frozen state that encodes only the current round, the action we chose, our seat, the current prefix length / round number / sampling threshold, and the current round's public behaviour statistics. The prediction target is the opponent's next play conditioned on our actual action, not a joint valuation of all our candidate actions.

The history branch receives only the public streams of the previous three completed rounds and their frozen encoder representations. Old rounds and the current round are encoded separately, and the old-round branch contains no future events of the current round. The opponents' hands, the legal set, the forced flag and the type index do not enter the four tested readers; the true identity enters only the separate privileged diagnostic group.

All old tokens are automatically organized by **relative seat × number of rounds ago** into 12 groups, plus one BOS group. All public phases and seats are kept, and there is no "answer range" that cuts out only one opponent in the previous round. Both structures get the same public group numbering and per-group token counts; the grouping looks at neither card types nor prediction labels.

## 3. How the four structures and capacities are matched

The "original structure" keeps the linear Q/K/V attention reading form. In this round all four groups re-initialize the **offline prediction reader module** under the same rules; it does not compare the weights of an existing small reader against a randomly initialized large reader. The encoder/private network of u195450 is frozen; the natively pre-trained reader has a separate frozen reference group.

| Group | Reading method | Trainable reader parameters, excluding the shared prediction head |
|---|---|---:|
| original_small | Linear attention over all old tokens, internal 128 dimensions, 8 heads | 67,840 |
| original_large | Same structure, internal 256 dimensions, 8 heads | 133,760 |
| improved_small | Per-token MLP, mean+max by public group, then attention over the merged groups | 67,872 |
| improved_large | Same structure, enlarged token MLP and inter-group attention | 133,760 |

The token MLPs of the improved groups are `128→64→128` / `128→128→128`, with LeakyReLU; each group's mean and max are concatenated and merged by `256→128`, and the inter-group attention internal dimensions are 32 / 128. All groups output 128 dimensions and use the same downstream prediction head. The small versions differ across structures by only 32 parameters, and the large versions have exactly the same parameter count. The share of parameters allocated to token feature processing versus attention differs, which is a structural choice of the comparison; the amount of computation is not the same.

All four groups share training-set-statistics standardization, per-head Q/K LayerNorm and a stable LeakyReLU head. This prevents the known Q/K saturation and dead diagnostic heads from masking the capacity comparison. The result describes structural learning ability under a common numerical treatment, and does not mean the original main-line reader has already accepted these fixes.

### Current baseline and history increment

For each optimization seed, a current-situation baseline of `current context→128 LeakyReLU→11` is trained first and then frozen. The history groups predict:

`frozen current-baseline logits + residual head(current-context representation, history readout)`.

The shared residual head is `256→64 LeakyReLU→11`, with the last layer zero-initialized so that step 0 exactly equals the current baseline. The history readout uses BatchNorm over the training batch, and is recalibrated with all training samples at each candidate checkpoint; validation/test do not take part in the statistics. All groups allow the validation set to select step 0.

Extra references: the same residual head with history held at zero, `current_extra`; a true type embedding; raw public history statistics; and the readout of the frozen u195450 native attention over old rounds. The last still uses the original scale, and is a reference different from the four re-initialized groups.

## 4. New test results

The primary metric is the **11-class Brier probability prediction error, lower is better**. Each match first averages its capture points, then the two orientations of the same deal are averaged, and finally the results are aggregated by pool weight; the three optimization seeds are averaged first and cannot be counted as three times the samples. The ordinary action accuracy here is not the same metric as the history-fact balanced accuracy of the previous round.

| Group | Brier with correct history | Brier with shuffled old history | Ordinary action accuracy |
|---|---:|---:|---:|
| Training class frequencies only | 0.698573 | — | 47.04% |
| Baseline from the current situation only | **0.479400** | — | **66.96%** |
| Original structure, small | 0.479400 | 0.479400 | 66.96% |
| Original structure, large | 0.479400 | 0.479400 | 66.96% |
| Improved, small | 0.479400 | 0.479400 | 66.96% |
| Improved, large | **0.480992** | **0.480818** | 66.37% |
| Told the true opponent identity | 0.478537 | not applicable | 67.24% |

`current_extra`, the raw history statistics and the frozen native readout also all chose zero residual, and their test predictions are identical to the current baseline item by item.

The Brier improvement of the improved large version over the current baseline (baseline error minus this group's error) is **−0.001592, paired 95% CI [−0.005966, +0.002984]**; the adjusted interval for the twelve pre-specified comparisons is [−0.008031, +0.004968]. No improvement is confirmed, and it is also not confirmed to be worse.

The improvement of correct history over shuffled history for the improved large version is **−0.000174, 95% CI [−0.000726, +0.000419]**; the adjusted interval is [−0.000958, +0.000667]. Correctly matched history shows no reliable prediction gain.

The true-identity reference relative to the current baseline is **+0.000863, 95% CI [−0.001431, +0.003306]**, likewise establishing no stable gain. This is an identity reference for a constrained prediction head, not a theoretically optimal oracle.

### Why three groups have exactly the same numbers

This is not rounding, and it is not that training was not run. For the original-structure small and large versions and the improved small version, all three seeds selected **step 0 with zero residual** on the validation set, so their test function is indeed equal to the current baseline. For the improved large version only seed 72 selected lr=0.001, step 200; the other two seeds are still at step 0.

Hence the correct/shuffled difference of the three groups is zero, with an interval of [0,0] as well, which only means that **the selected model did not enable the history branch at all**. This is not a zero-interval estimate of the information content of history, and one cannot claim from it that the three architectures have equal potential or that history is useless.

### Same opponent, a different match's history

Before the new test was first scored, an extra inference-only control was sealed: take the history of the same type, same seat of ours and a different deal seed, preferring to keep the sampling threshold. It keeps the opponent type and destroys this match's history details.

The improved large version's Brier here is 0.480756; the improvement of correct history over it is −0.000235, 95% CI [−0.000865, +0.000386]. Still no difference is detected. Since the main history gain was not established in the first place, this result is not enough to further decompose the contributions of style information versus this match's information.

## 5. Optimization did not stall; the main observation is overfitting

Each of the four main configurations has 6 runs, 24 in total, and all actually completed 2,000 steps. After excluding step 0, each group recorded 168 scheduled sampling points, and **both the history-feature gradient and the Q-projection gradient are nonzero in 168/168**. At step 0 the residual output is deliberately zero, so no gradient reaches the reader for the moment; this is an initialization design, not ReLU death.

| Group | Final-step training Brier range | Final-step validation Brier range |
|---|---:|---:|
| Original structure, small | 0.003–0.013 | 0.617–0.678 |
| Original structure, large | 0.001–0.009 | 0.636–0.706 |
| Improved, small | 0.004–0.051 | 0.610–0.642 |
| Improved, large | 0.001–0.011 | 0.602–0.697 |

The validation Brier values of the corresponding three baselines are 0.4964 / 0.5021 / 0.4803. The readers can fit the training trajectories, and increasing capacity also lowers some training error, but this did not translate into a reliable prediction gain on new matches. This observation must not be written as "the model is not optimized at all" or "more parameters are necessarily useful".

## 6. Supplement to earlier conclusions

The 94.74% of the [history-fact experiment](history-reader-mechanism-2026-11-14.en.md) shows that specific facts can be learned to be decoded from the frozen encoder; this round does not overturn it. This round switches to predicting future actions under unknown hands and automatically summarizes all old rounds, which is already a harder and different task.

This round still did not pass the gate of "history facts → generalizable opponent-behaviour prediction". It supports neither changing the main line now on the capacity hypothesis, nor expecting playing strength to improve directly after connecting the new mean/max reader to the main line.

Reasons still not separated include: whether three rounds of history are enough to identify these adjacent filtered snapshots; how much behaviour the current context already explains in natural situations; the noise of single random-trajectory labels and hidden hands; whether 800 independently trained matches are enough; and whether the residual learning, regularization, checkpoint spacing and this round's structure are appropriate. The capacity limit of the frozen encoder has also not been ruled out by "enlarging only the reader".

The [earlier repeated-sampling task with the same hands](filtered-history-diagnosis-2026-11-13.en.md) measured a behaviour-prediction gain from the true identity; this round's natural-trajectory task did not stably reproduce the identity gain. The conditions, targets and estimation methods of the two differ, and neither can substitute for the other. If work continues, the priority should be to calibrate the positive identity reference and public-history identification on identifiable repeated-situation prediction tasks, and only then decide whether to expand data, capacity or do policy training. This round did not start that follow-up work.

## 7. Statistics, budget and verification

- 6 current-baseline runs + 48 history/reference-branch runs, in total **54 runs and 108,000 offline diagnostic updates**. Three seeds 71/72/73, two learning rates 0.0003/0.001, each 2,000 steps, batch 32, AdamW weight decay=0.001, clip norm 1; the training objective is pool/match-weighted CE, with no class rebalancing.
- Every 200 steps the checkpoint is chosen by validation Brier, and then the learning rate; step 0 is included. All selections were sealed before test scoring. No learning rate was added and no configuration changed using the new test results.
- Local CPU, at most 4 workers, one torch thread per worker; the total runtime of all runs is about 1,112 seconds (the sum of concurrent task durations). No remote training operations or new compute rentals.
- 5,000 paired deal-seed-group bootstrap resamples stratified by fixed opponent type, keeping both orientations and all capture points. The twelve pre-specified primary comparisons additionally report intervals at alpha=0.05/12; the other references are descriptive 95% intervals. The intervals are conditional on the selected models and do not cover the full optimization randomness or the future distribution of new opponents.
- The primary shuffle control permutes old history between the same split, same seat of ours, same threshold and different deal seeds; the receiver's current input is kept. There is no cross-seat rotation re-encoding problem, but the length and the specific state of old rounds can change. The test permutation checks dependence, and does not equal retraining a shuffled-history model.
- An independent scan of the raw `public.npz` rechecked all **3,837 future-action labels**; it checked the grouping of **1,017,611 public tokens**, the prefix boundaries, private flags, donor constraints and that the new test seeds are not reused.
- **35 related tests pass**, covering the target's round/seat/phase boundaries, that public grouping does not read the answer, padding/empty groups, parameter-budget matching, zero-residual baseline consistency, training-statistics isolation, and correct weighting by match/seed group when capture points are missing.
- The SHAs of the actor, population and owning training source are unchanged, and the original actor object was verified parameter by parameter to be unchanged after every branch training; `train/` and `cpp/` have no changes from this round. The implementation was still being completed when the protocol was sealed, and the actual training source hash is saved consistently in all run records.

## 8. Code and artifacts

- [Data and training](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_next_prediction.py)
- [Post-seal scoring](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_next_prediction_score.py)
- [Tests](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_next_prediction.py)
- [Portable protocol, results, selections and verification records](data/history-next-prediction-2026-11-14.json)

The local artifacts `.work/history-next-prediction-2026-11-14/` contain the four newly collected blocks, `dataset.pt`, `protocol.json`, `base-choices.json`, `choices.json`, all training curves and the selected diagnostic weights, predicted probabilities, summaries, the same-type permutation protocol, the independent recheck and the capture-gap records. `.work/` is not distributed with the code; reproduction requires the corresponding frozen actor/population and the original training/validation trajectories.

```sh
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_next_prediction collect
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_next_prediction prepare
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_next_prediction train
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_next_prediction_score
```
