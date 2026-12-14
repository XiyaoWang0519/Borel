[中文](history-reader-mechanism-2026-11-14.md) | **English**

# u195450 history reading: diagnostic head, query, localization and pooling — 2026-11-14

Status: complete. The user authorized continuing, in an independent copy, to diagnose why the encoder's information is not effectively read out by attention, first ruling out a dead diagnostic head and then separating query problems from pooling problems. **No main-line code, checkpoint, training job or configuration was changed; no PPO, remote operation or additional compute rental.**

**This round has a clear positive result: with the same frozen encoder, supervised only by 12 history-fact answers per match, processing each token nonlinearly first and then max pooling reaches 94.74% balanced accuracy on brand-new test matches.** With the same number of parameters, averaging first and then processing gives 64.23%, and processing first and then averaging gives 82.07%. This rules out the main confound of the previous round's per-token scheme, in which card-type labels were additionally obtained.

Replacing only the diagnostic head or the query did not produce an equal improvement; giving attention an explicit public seat/deal range raises it from 51.26% to 67.48%. The evidence supports a **history localization and pooling bottleneck** for this task, and does not support attributing all failures to a dead ReLU head or a single query direction. Successfully reading facts is still not policy adaptation or a strength acceptance.

## 1. Data, frozen identity and independent test

- Actor: u195450, SHA-256 `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`.
- Opponent pool: the u196664 filtered population sealed in the previous two rounds, 20 eligible Transformer snapshots; population SHA-256 `a5f4673410c291ecd00b5adaee2869f967ca72412935179ec585876783135fbb`. This is a fixed pool; it is not claimed to be the latest pool of the main line at this moment.
- Training/validation: reps 0-19 / 20-23 of the existing matches, 800 / 160 matches. **Last round's test reps 24-31 are completely excluded.**
- New test: a separate seed base `20261114211`, 20 types × reps 32-39 × two team orientations, 320 matches, 160 card-seed groups. The card seeds do not overlap with the old data; the two orientations are grouped together.
- For every match, the first non-forced decision of our side at the start of round_index=3 with threshold=0 was collected. Only the public prefix that had occurred by that moment and the native private query are used. While the vector environment waits for slow lanes, some completed lanes continue to advance, but all labels and inputs are cut at the saved original prefix, with no later events mixed in.
- The same frozen type occupies both opponent seats, and both of our seats are u195450; this is not the main line's mixed seat distribution. Scoring uses the original pool's conditional snapshot weights: 16 archive snapshots at 0.03125 each, 4 recent snapshots at 0.125 each.

The question follows [the previous round](history-answer-learnability-2026-11-14.en.md): for the opponents at relative seats +1 and +3, whether in the **previous deal** they played a bomb family, pair, full house, straight, consecutive triples or plate, 12 binary answers in all. All questions, training class weights and the evaluation method were fixed before scoring the new test. The labels contain no opponent hands or private tribute information.

The main metric is the macro-averaged balanced accuracy over the 12 questions, where constant guessing is 50%. Each configuration uses three optimization seeds, and the table gives the mean of the three; the three models are not three times the test sample. The validation balanced BCE selects a checkpoint every 200 steps (including step 0), and then the learning rate is selected; after all selections were sealed, the new test was scored uniformly.

## 2. First, ruling out a dead diagnostic head

This group strictly reuses the previous round's reader, the fixed initial training-set standardization, the `128 → 64 → 12` head, the same initialization and minibatches, and only replaces ReLU with a LeakyReLU with negative slope 0.1. The comparison is made under the native Q/K and under per-head Q/K LayerNorm respectively.

| reader / diagnostic head | New-test balanced accuracy; 95% CI | Number of training samples with zero input gradient at the selected head, three seeds, each out of 800 |
|---|---:|---:|
| Original structure + ReLU | 49.86% [48.47, 51.42] | 0 / 0 / 0 |
| Original structure + LeakyReLU | 50.21% [48.77, 51.79] | 0 / 0 / 0 |
| Q/K normalization + ReLU | 52.11% [50.77, 53.43] | 0 / **526** / 0 |
| Q/K normalization + LeakyReLU | 51.17% [49.48, 52.76] | 0 / 0 / 0 |

Sampled at the scheduled times, each structure/activation combination has 6 runs and 174 gradient records:

- With the original structure, the Q gradient is nonzero for ReLU / LeakyReLU in **6/174 and 7/174** records respectively. In both, the gradient from the diagnostic head to the reader output is nonzero in 174/174 records; Q/K saturation is not caused by the head cutting the gradient.
- With normalization and ReLU, the reader input gradient and Q gradient are nonzero in **121/174**; with LeakyReLU both are **174/174**. The previous round's confound of a dead diagnostic head is actually eliminated.
- But after fixing the head there is no reliable test gain: for the original structure Leaky−ReLU is +0.34 pp, 95% CI [−0.07, +0.77]; with normalization it is −0.93 pp [−2.35, +0.33]. This cannot be used to support "a dead ReLU is the whole root cause". Nor is the absence of a significant difference interpreted as strict equivalence.

For the original structure, all three seeds under both activations selected step 0; training did run through the full budget, only validation did not select later weights. What is diagnosed here is the new fact head, and it is not claimed that the main line's action head is dead.

## 3. The query changed, but reading from the full history still was not clearly learned

From here on a stable diagnostic head is used throughout: each sample has 12 reading slots, concatenated with a 12-dimensional question index, sharing a `140 → 64 LeakyReLU → 1` head; the reader output is standardized by the training minibatch, and at each candidate checkpoint the mean/variance is recalibrated on the **whole training set**. Validation and test do not take part in calibration. All 800 training samples of every selected model have nonzero head input gradient.

All six attention versions copy the same pretrained Q/K/V/out projections and enable the same per-head Q/K normalization. Every version has 12 slots, to avoid confusing query changes with changes in the number of output slots. The encoder, the original private-query network and the original action head are frozen.

| Query and search range | New-test balanced accuracy; 95% CI | Shuffled old history |
|---|---:|---:|
| Current query, whole prefix | **51.26% [49.93, 52.62]** | 51.00% |
| Training-set mean query for the same own seat, whole prefix | 51.14% [49.97, 52.34] | 51.04% |
| Training-set mean-removed / per-dimension standardized query, whole prefix | 51.97% [50.16, 53.84] | 50.49% |
| Learnable question query, whole prefix | 51.18% [49.85, 52.57] | 50.51% |
| Current query, explicitly specifying previous deal / opponent seat | **67.48% [65.62, 69.23]** | 49.47% |
| Learnable question query, explicitly specifying previous deal / opponent seat | 58.84% [56.88, 60.79] | 50.80% |

The "learnable question query" is 24 target absolute seats × card-type family vectors, learned from random initialization, adding 3,072 parameters; it receives the public identity of the question, but not the answer. The target-range mask uses only the deal number, seat and Play stage, and **does not read card types**.

The paired gains of the average, standardized and question queries relative to "current query / whole prefix" are −0.12, +0.71 and −0.08 pp respectively, all with intervals spanning zero. The projection directions of the mean-removed and question queries did change markedly, so the intervention did take effect; but it did not produce a reliable fact-reading benefit. The question query under the explicit range is actually 8.64 pp lower than the current query, so this initialization/budget does not support treating it as a fix.

Keeping the current query and adding only the correct public range gives an improvement of **+16.22 pp, paired 95% CI [13.66, 18.60]**; the Bonferroni-adjusted interval over the nine scheduled comparisons is still [12.61, 19.73]. This clearly supports the existence of a **localization/selection difficulty** in this task. The mask is address information given by the experiment, not a retriever that the main line has itself learned.

The 12-slot inputs of whole prefix / current query are the same; the target mask gives the two opponents different readouts. The number of slots is the same, but the mask also provides routing from a question to a history range, so this gain cannot be described as merely the effect of reducing the number of tokens.

## 4. The pooling order gives a stronger causal contrast

This group fixes the same target range, training-set input standardization, diagnostic head, initialization, parameter count and the 12 final-answer supervisions. `phi = 128 → 64 LeakyReLU → 128`. There are no token card-type classification labels and no transfer from the old classifier. Only the order of phi and pooling, and the mean/max operator, are changed:

| Order of operations | New-test balanced accuracy; 95% CI | Three seeds | Shuffled old history |
|---|---:|---:|---:|
| Average tokens first, then phi | **64.23% [62.36, 66.05]** | 63.96 / 64.64 / 64.08 | 49.70% |
| Per-token phi first, then average | **82.07% [80.43, 83.70]** | 81.36 / 82.17 / 82.67 | 49.33% |
| Per-token phi first, then per-feature max | **94.74% [93.82, 95.61]** | 96.42 / 94.24 / 93.56 | **49.74% [47.68, 51.79]** |

- **Merely swapping the order of the nonlinear processing and the average: +17.84 pp, 95% CI [15.85, 19.85], adjusted interval [14.90, 20.60].** Compressing to a mean first does hurt the learnable history information in this group.
- **Then replacing the average with max: +12.67 pp, 95% CI [11.13, 14.25], adjusted interval [10.49, 14.92].** "Whether it ever occurred" suits keeping a single strong piece of evidence, while averaging dilutes rare events; this agrees with the observation.
- The matched−shuffled difference of early-max is **+45.00 pp, 95% CI [42.87, 47.12]**. Keeping the current query / current deal and replacing the old deals brings the original answers' score back to near random, showing that the high score depends on the history content.
- Supplementary check: for the shuffled inputs, scoring instead by the answers of their actual donor, early-max still gets **96.12%, 93.45%, 92.22%** for the three seeds. The permutation did not simply corrupt the input into undecodable data; the model is mainly reading the history that was swapped in. This donor check is a descriptive recheck, and was not used for model selection or independent interval inference.

The three pooling schemes are strictly compared only within this group. They differ from the attention group, using token input standardization and phi, so the entire difference attention→early-max cannot be attributed solely to max. Equal parameters also do not mean equal compute: per-token phi does more computation than phi after aggregation.

## 5. What the actual attention is doing

For the frozen original model, among the 2,560 top-1 selections over the 320 positions of the new test and 8 heads: round 0 accounts for 1,473, round 1 for 501, and round 2, which the question needs, for 586. BOS was never selected. The native attention's mean entropy is about zero, close to each head hard-selecting one token; the paired directional cosine of the corresponding query projections is 0.999991. The original reader's mean vector norm is about 1,161, with a cross-sample RMS variation of about 9.08.

Normalization alone raises the mean attention entropy to 5.12, but does not automatically learn localization: for each question, the attention mass on the correct previous deal / target seat is only **7.91%**; the corresponding value for reading the whole prefix uniformly is **8.03%**. The actual-all after training under the stable diagnostic head is also only about 7.95%. These are unweighted descriptive means over all test positions/slots/heads; they are not a causal decomposition of attention's contribution to the answers.

So "gradients exist after normalization" is far from "found the relevant history". The original structure has saturated hard selection, and after normalization it still blends most of the history roughly evenly. The correct address can recover part of it, and **extracting nonlinear event evidence before compression** can recover more. The final max matches this round's existence question especially well.

These numbers do not mean that early-round tokens are necessarily useless for actual play, nor that a single token contains only that step's information: the encoder is a causally contextualized representation. They describe the reading mechanism for the history facts specified in this round.

## 6. What can and cannot be confirmed

Can be confirmed: the information in the frozen encoder is enough to support reliable reading of history facts; no extra token labels are needed; a head cutting the gradient is not the explanation for the failure after the fix; changing the query alone is insufficient to solve this setting; both explicit addressing and the order of nonlinear processing/pooling have reproducible independent benefits.

Cannot be confirmed: why exactly the main line learned its current parameters in RL; whether the model believes the history is "useless"; the share of the sparse match reward's contribution; whether these facts contain opponent style worth exploiting; whether max suits all history questions; whether win rate or net level difference improves after connecting back to play. That the change of the native query helps the current fact task only a little also does not imply that it is useless for decisions. The negative result here, with the encoder/private network frozen, 800 training matches and a 2,000-step budget, does not prove that other query-learning schemes cannot succeed.

This round narrows the next step to: in an independent copy, let the reader both find the relevant seat/deal segment and extract event evidence before compression, then test whether this representation improves predictions with decision value and the play itself. **No scheme has yet been connected to the main line or any strength claim made.**

## 7. Budget, statistics and verification

- 13 configurations × 3 seeds × 2 learning rates (0.0003, 0.001) × 2,000 steps, **78 runs and 156,000 independent diagnostic updates** in all; batch 32, Adam, no weight decay, gradient clip 1. Only the copied reader/phi/query parameters and the diagnostic head are trained.
- Local CPU, at most 4 workers, one torch thread per worker. The 78 runs took about 3,146 seconds in total (the sum of concurrent run durations, not serial wall-clock time). The actual source SHA of all runs is identical, and each run verified that the original actor state_dict was unchanged.
- 5,000 bootstrap resamples of card-seed groups stratified by type; the two orientations are kept grouped. The 95% intervals describe the uncertainty of the fixed three models on the current test distribution; they do not cover the full optimization randomness or new opponent types. The nine scheduled main comparisons also report adjusted intervals at `alpha=0.05/9`.
- The shuffled history takes a donor from the same split, same orientation and a different card seed, rotates the public seats, concatenates it with the receiver's original current-deal suffix and re-encodes. The history length may change; this is a negative control on fact content, not a pure style or equal-length intervention.
- **1,280 × 12 = 15,360** answers were rechecked against the independent `public.npz` raw action log, item by item consistent; all prefixes exclude future events, and the training/validation/test card-seed groups do not overlap with one another.
- **24 related tests passed**: LeakyReLU still passes gradient under all negative activations; the explicit mask does not depend on card type; repeated slots agree with the original single-query attention; positions outside the target range and padding do not affect the readout; the pooling controls have the same parameters but retain different information; gradients are effective after training calibration; the paired bootstrap is correctly preserved under the new replicate numbering; and the existing label/cache copy boundary checks.
- The hashes of the original actor, population and owning training source are unchanged, and `git diff --stat -- train cpp` is empty. The known rare numerical differences of the old CPU cached/reencode paths were not declared resolved: the training comparisons in this round uniformly use the re-encoded frozen memory, while the original query uses native capture.

## 8. Reproduction and artifacts

- [Collection, data and training code](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_reader_mechanism.py)
- [Post-seal scoring code](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_reader_mechanism_score.py)
- [Mechanism control tests](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_reader_mechanism.py)
- [Portable protocol, results, selection record and check record](data/history-reader-mechanism-2026-11-14.json)

The local artifacts `.work/history-reader-mechanism-2026-11-14/` contain the protocol, the 4 newly collected blocks, `dataset.pt`, the 78 run curves / selected diagnostic weights, `choices.json`, `predictions.npz`, `summary.json`, `mechanism-audit.json`, `input-checks.json`, source copies and logs. `.work/` is not delivered with the code, and reproduction needs the frozen actor, population and original training/validation trajectories mentioned above.

```sh
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_reader_mechanism collect
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_reader_mechanism prepare
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_reader_mechanism train
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -m bench.history_reader_mechanism_score
```
