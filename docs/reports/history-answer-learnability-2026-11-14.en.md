[中文](history-answer-learnability-2026-11-14.md) | **English**

# u195450 History-Fact Decoding and Learnability of the Reader Module — 2026-11-14

Status: the frozen layer-by-layer decoding and the supervised training comparison of an independent reader module are done. The user authorized reusing u195450 and the existing filtered deals, to check at which layers the history answers can be recovered, and then to compare whether the original structure and Q/K normalization can learn them; the main line must not be touched.

**Key new evidence: the token representations of the final shared encoder can still recover this set of history facts (balanced accuracy 95.31%), while probes on the native attention readout and the final state are close to 50%. The failure of the mean-pooled probe cannot be interpreted as the encoder having already lost the history.** In this round's limited training of a reader module with the encoder/query frozen, the original structure got 50.05% and Q/K normalization 51.67%, with the difference's interval spanning zero. Normalization clearly improved part of the Q/K gradients, but did not produce a reliable history-fact reader under this protocol.

This locates a **gap between history retention and reading/aggregation**; it is not a proof that opponent style has been learned, that the win rate has risen, that a single root cause has been determined, or that some structure can never learn it. One normalized training seed also showed a newly dead diagnostic head, which limits attributing the learning failure to the structure.

## 1. Identity, Data and Boundaries

- Actor under test: u195450, SHA-256 `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`.
- Reuses the 1,280 filtered matches of the [November 13 diagnosis](filtered-history-diagnosis-2026-11-13.en.md), from the sealed u196664 population, all 20 eligible snapshots. No new matches were collected, and the pool is not passed off as a continuously updated latest pool.
- From each match, only the first non-forced decision of ours at the start of round 4 under the original protocol with threshold=0 is taken. The previous deal means round 3, that is, zero-based round_index=2.
- Question: for the two opponents at seats +1 and +3 relative to our seat, did they play, in the previous deal, a bomb (including straight flush and four jokers), a pair, a full house, a straight, three consecutive pairs, or a plate. Each match has 12 binary answers.
- The labels read only the public action type of the corresponding seat, the previous deal, in the Play phase. The current deal, our/partner's actions, and tribute/return-tribute events do not count toward answers. Private tribute flags are rejected; no opponent hands, legal sets or forced markers are read.
- By original seed group, **800 training, 160 validation and 320 test matches** are kept; the two team orientations of the same card seed are not split. The test set is 160 independent card-seed groups.
- Scored by the original pool's conditional snapshot weights (16 archives at 0.03125 each, 4 recent at 0.125 each). Questions are checked for eligibility only by a training-set positive rate of 5%–95%; all 12 questions passed this time, and no question was screened by test results.

Bombs, pairs and the like occur at uneven rates, so the main metric is the **balanced accuracy, averaging positive and negative accuracy per question first and then averaging over the 12 questions**. The baseline of always guessing "yes" or always guessing "no" is 50%; this is not ordinary accuracy. Each configuration uses three initialization seeds, and the result is the average of the three models' metrics, not treating three models as triple the test samples.

## 2. Frozen Layers: Mean-then-Decode and Per-Token Decoding Give Different Conclusions

### Mean-Pooled Probe

For each target seat, the mean of the representations of the corresponding previous-deal public tokens is taken, and then concatenated. Taken separately are the public embedding, the four encoder layers and the final stream norm. The readout output and the final state use the native activation saved in the original rollout.

All layer probes together receive a fixed current context (our query and the state encoding only this deal), and then the feature under test at up to 256 dimensions; zero padding keeps the input width at 512. The diagnostic head is `512 → 64 ReLU → 12`, with training-set standardization, 1,000 steps, batch 64, Adam 0.001, three seeds, and a checkpoint chosen every 100 steps by validation balanced BCE, including step 0. The encoder and the original actor are entirely frozen.

### Why Add Per-Token Decoding

The first round of training/validation curves showed that late-layer features after mean pooling have difficulty generalizing. But pooling itself may lose information, so before reading the test-set results `token-protocol.json` was sealed: train a public action-type classification head on each frozen token representation, then deterministically aggregate the same 12 answers from the predicted action types.

There are 55,661 previous-deal opponent public Play tokens in total, split by the match they belong to into 34,738 / 6,918 / 14,005 training/validation/test tokens. **Tokens were not randomly assigned to different splits.** Each layer uses `128 → 64 ReLU → 11 types`, three seeds, 1,000 steps, batch 256, Adam 0.001, with the checkpoint chosen by validation token CE. After classification, the argmax of each token is taken, and then it is checked whether the seat has shown the corresponding action type; the aggregation threshold is not tuned against test results.

The per-token scheme uses finer supervision, and gets an explicit public deal-number/seat index and a deterministic aggregator. It is a stronger decoder for checking whether the information is still present in the memory bank, and **is not a strength comparison with the native policy reader at equal capacity and equal supervision**. That a classification head can recover the input's public action types also does not mean the model has formed a concept of opponent style.

### Test Results

| Frozen representation | Mean tokens first, then decode | Decode per token, then aggregate the same history answers |
|---|---:|---:|
| Raw public action counts | 90.56% | Deterministically reading the true public events: 100% |
| public embedding | 64.56% | 100.00% |
| encoder layer 1 | 57.31% | 99.99% |
| encoder layer 2 | 57.22% | 99.95% |
| encoder layer 3 | 58.70% | 99.85% |
| encoder layer 4 | 49.58% | 94.16% |
| final stream norm | 50.06% | **95.31% [94.23%, 96.46%]** |
| Native private attention readout | **50.53% [49.34%, 51.77%]** | — |
| Native final decision state | 50.46% | — |
| Current context only | 51.08% | — |

Brackets are descriptive 95% intervals from a bootstrap over the test card-seed groups. Full per-question/per-seed metrics are in the machine-readable record. The ordinary accuracy of public-token action types for the last stream norm is 97.50%; the 95.31% in the table is the **history-fact balanced accuracy** after aggregation, and the two must not be mixed. The test set has only 1 four-jokers token, and the class-level macro average is affected by this rare class, so it is not interpreted as a stable single-class capability estimate.

What can be confirmed: the information these history facts need can still be decoded from the final token bank. **The near-random result of pooling at layer 4 is not enough to say the information vanishes at layer 4**; the per-token scheme directly refutes that explanation. The native readout provides no reliable gain over the current context on the same fact probe: the difference is −0.56 pp, 95% interval [−1.78, +0.73].

## 3. Supervised Training of the Reader Module: Q/K Normalization Has Not Yet Produced a Reliable Learning Gain

The encoder, private query, original fusion and action head are fixed. Only `q_proj`, the K/V halves of `kv_proj` and `out_proj` are copied, plus a new diagnostic head; the original actor object and checkpoint file are unchanged. The diagnostic head is attached after the reader output, bypasses the original play head, and no PPO is trained.

| Group | What can be updated |
|---|---|
| frozen | Original reader fixed, only the diagnostic head is trained |
| native | The original reader's Q/K/V/out + the diagnostic head |
| norm_frozen | Adds a per-head Q/K LayerNorm with no affine parameters, reader fixed, only the diagnostic head is trained |
| norm | The same Q/K LayerNorm, updating the reader's Q/K/V/out + the diagnostic head |

Q/K normalization does not reset the old projections; it changes the forward function and is not a function-preserving migration. Both structures use the same diagnostic head architecture `128 → 64 ReLU → 12`, the same seed initialization and minibatch indices. The input centering/scale is computed only from each group's training-set initial reader output. For each group and seed, two learning rates, 0.0003 / 0.001, were tried, each for 2,000 steps with batch 32; Adam without weight decay, gradient clip 1. Every 200 steps a checkpoint is chosen by validation balanced BCE, and then the learning rate by validation loss. 24 fixed-budget runs in total; the test set was scored only after all selections were sealed.

| Sealed group | Test balanced accuracy; 95% interval | This-deal input only | Old deals shuffled, this deal and current query kept |
|---|---:|---:|---:|
| frozen | 49.48% [47.99%, 51.05%] | 50.09% | 49.84% |
| native | **50.05% [48.92%, 51.08%]** | 50.62% | 50.09% |
| norm_frozen | 50.85% [49.08%, 52.53%] | 50.69% | 49.55% |
| norm | **51.67% [50.43%, 52.85%]** | 49.58% | 50.92% |

The main comparison norm − native is **+1.62 pp, paired 95% interval [−0.01, +3.23]**; an improvement is not reliably established. norm − norm_frozen is +0.82 pp [−0.61, +2.26], and it also does not confirm that training the reader module itself contributed a gain. The test results of the three norm seeds are 49.94%, 50.99% and 54.07%, so the small improvement in the average cannot be written up as stable learning.

All three seeds of the original structure ended up choosing step 0 by validation. It did complete 2,000 steps of training and was not left unexecuted: at the selected learning rate the final-step training balanced BCE fell to about 0.515–0.520, while validation rose to 0.806–0.831. This is the result of training fit failing to generalize in this setup; the evaluation kept the validation-set selection rule and did not pick the number of training steps by test scores.

### Gradient and Diagnostic Head Limitations

The six native runs recorded 174 scheduled gradient sampling points in total, with nonzero Q/K at only **6/174 (3.45%)** and V/out at 174/174. In the six norm runs, nonzero Q/K was **121/174 (69.54%)**, and the absolute gradients were also larger. These are the recorded sampling points, not an assertion about all update steps or all main-line batches.

The Q/K gradients recorded before each selected normalized checkpoint were all nonzero, and the corresponding projections actually changed. But the optimization was not clean: the selected model of norm seed 72 had, on **65.75%** of training-sample inputs, all 64 ReLU units of the diagnostic head switched off; the other two selected norm models had no row with everything switched off, but their activation fractions were also low. This problem occurred in this new diagnostic head and **cannot be attributed directly to the main-line action head**.

So this round can only say: under this fixed supervised training protocol, Q/K normalization alone did not reliably teach fact reading. It cannot rule out that other learning rates, head parameterizations, more data, a trainable query/encoder or a new way of reading could succeed. After the test results came out, no further tuning, training extension, or picking a "successful fix" on the same test set was done.

## 4. How to Understand Its Progress on the Root Cause

1. **Information retention: clear positive evidence.** The final encoder token bank can recover these facts that have occurred, so "the history never entered the model/was entirely forgotten" does not fit this evidence.
2. **Reading and aggregation: a clear usage gap.** Suitable per-token decoding recovers the answers, while mean pooling and the native reader both do very badly. The focus should be how to read by target, how to aggregate multiple histories, and the optimization of the current query/projections; the failure cannot simply be pinned on the shared layer 4.
3. **Reward sparsity is not a proven sole explanation.** This round supplied fact labels directly, bypassing the delayed feedback of winning or losing a match, and still did not train a reliable reader. But the data volume, frozen scope, supervision target and diagnostic head optimization are all limited, so the role of reward in real RL cannot be ruled out on this basis.
4. **The Q/K scale correction is not a verified complete fix.** Gradient recovery, successful retrieval, fact generalization and an actual win-rate improvement are different acceptance conditions. This round advanced only to a clearer information/reading diagnosis, and does not approve adopting normalization in the main line.

The questions do not prove these facts are worth using for any current action, still less that opponent habits have exploitable value. The strategic value of strength and history still follows the open conclusion of the [November 13 report](filtered-history-diagnosis-2026-11-13.en.md).

## 5. Numerics, Statistics and Verification

- The layer-by-layer encoder reconstruction matches the original `encode_batch` item by item. The one previously known cached reader / re-encoding numerical exception remains: of the 1280 current samples the maximum reader difference is 0.6788; the native reader/state probes use the saved native activation, the recomputed version is reported separately, and the final metrics of the two are the same this time. No outlier sample was dropped.
- Reader module training is compared on the same re-encoded memory and CPU math SDPA; Q/K use FP32, with no model quantization.
- The old-deal negative control takes a donor from the same split, the same team orientation, and a different card-seed group, rotates seats by the current observer, and splices the donor's old-deal prefix with the receiver's own current-deal suffix, leaving the current query unchanged. The old prefix length changes with the donor, so this is not an equal-length causal intervention; the negative-control difference is not interpreted as pure style or pure content value. The frozen layer probes separately use a feature-vector permutation; the two differ.
- Intervals use a 5,000-draw bootstrap: within each fixed opponent type, its 8 test seed groups are resampled; the two team orientations stay together. The three optimization seeds are averaged first and not treated as new test samples. The intervals describe the test-set uncertainty of the currently trained models and do not cover the full uncertainty of the optimization-seed population. Apart from norm − native, the other layer-to-layer/control comparisons are descriptive analyses and were not confirmed with multiple-comparison correction.
- All **1,280 × 12** answers were regenerated from the independently saved `public.npz` event log and agree item by item with the sample-token labels. The token split agrees item by item with the split of the match it belongs to.
- **23 related tests passed**: label deal/seat/phase boundaries, rejection of private flags, consistency of reader with owning attention, padding being invisible, copy gradients/updates not contaminating the original model, old-deal replacement keeping the current suffix, the balanced metric not rewarding majority-class guessing, per-token aggregation, and seed-group bootstrap boundaries.
- The SHAs of the u195450 checkpoint, the original sample files and the existing training implementation are the same before and after; `train/` and `cpp/` are unchanged. This round updated only local diagnostic model copies, with no remote operations or main-line training intervention.

## 6. Code and Evidence

- [Layer-by-layer preparation and reader A/B](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_answer_probe.py)
- [Supplementary per-token decoding](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_answer_tokens.py)
- [Scoring after sealing](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_answer_score.py)
- [Tests](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_answer_probe.py)
- [Portable protocol, results, selection records and hashes](data/history-answer-learnability-2026-11-14.json)

Raw artifacts: `.work/history-answer-2026-11-14/`, containing `protocol.json`, `token-protocol.json`, `dataset.pt`, `token-dataset.pt`, each run's curves and selected diagnostic weights, `choices.json` / `token-choices.json`, `summary.json`, `selected-head-diagnostics.json`, `checks.json` and the test logs. `.work/` is local evidence, and reproduction also needs the corresponding u195450 checkpoint and the original filtered collection; these files do not ship with the code automatically.
