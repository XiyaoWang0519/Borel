[中文](filtered-history-diagnosis-2026-11-13.md) | **English**

# u195450 / current filtered pool: diagnosis of history information and its layered use — 2026-11-13

Status: the two-step frozen diagnosis is complete; the conclusions have clear statistical and task-scope limits. The user authorized using u195450 and the current filtered pool to check the extra value of history and locate the stage of use, and required that main-line training not be touched. All simulation, probe fitting and activation intervention was done locally on CPU; no PPO, optimizer step, GPU job or main-line configuration change was run.

**This round did not establish evidence that "correct history can increase return". There are indeed predictable behavioral differences between opponents, but this round's public-history probes did not recover a useful identity posterior. The phenomenon that the private attention readout is nearly constant and has very little influence on the final action was reproduced again on the current filtered pool.** One cannot conclude from this that history itself is useless, nor attribute the whole problem solely to sparse reward, filtered, or the loss of all information at some one layer.

## 1. Frozen identity and experiment boundary

- Actor: u195450, SHA-256 `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`.
- Opponent pool: the filtered population of the main-line **u196664** save point, read only, SHA-256 `a5f4673410c291ecd00b5adaee2869f967ca72412935179ec585876783135fbb`. This is the pool sealed at collection time; the main line keeps advancing, so it is not called a continuously live "latest".
- All 20 eligible native snapshots were used: 16 archive, 4 recent, covering u196000–u196664. Aggregated by the true sampling weights conditional on the snapshot branch: each archive snapshot is 0.03125 and each recent one is 0.125; the full native identities and acting hashes are in the machine-readable record.
- In each match the two opponents share the same frozen snapshot, and both of our seats use u195450. This is a controlled distribution convenient for recognizing styles; it is **not** the main line's mixed-seat distribution including the current learner, i.e. the full training distribution.
- Checkpoints are used read-only; the public probes do not receive opponents' hands, the legal action set, forced flags or the true identity. The true identity is used only as a supervision label or as an explicitly marked privileged oracle. The simulator of course needs an opponent's own hand to execute its policy, but this data was not given to the public observer.

## 2. Data and evaluation method

### Public history and layered probes

20 opponent types × 32 independent deal seeds × two team seatings, **1,280 four-round matches** in total. The same seed is paired across the two seatings; seeds of different types and replicates are independent. Training/validation/test are split by whole seed group into 20/4/8 replicates; the test set has 160 independent deal-seed groups and 320 matches, to avoid treating multiple decisions in one match as independent samples.

In each match, samples are taken at the start of round 2, and at the first non-forced decision of ours after the current public Play event count in round 4 reaches 0/20/50. That gives 5,120 activation samples in all; one of them had no opponent action later in its round, so a prediction label cannot be built; its original input is kept but it is not counted in prediction scoring. The main probes use round 4: 3,839 rows, 959 in the test set. The activation intervention still uses all 960 round-4 test decisions.

The prediction label is the category of the next public play by an opponent in the round after our actual play: pass, single, bomb, other. All probes share a 545-dimensional current context: our query, the separately encoded state of this round, the action we chose, seat/phase and a summary of current public behavior. Each adds 128 dimensions:

1. Public action statistics of the previous three rounds;
2. The encoder's mean representation of the opponents' public tokens in the previous three rounds;
3. The actual cross-attention readout;
4. The actual final decision state.

Model parameters are frozen; only ridge statistical probes are fitted. Standardization uses the training set only, regularization strength is chosen only by validation-set Brier, and test labels take no part in selection. Lower Brier is better. The four main comparisons use **98.75% seed-group bootstrap intervals**; other diagnostics are descriptive 95% intervals. The Brier level is aggregated over rows by pool weights, and the gain is first averaged within seed groups; a single missing row makes a slight difference between the two.

### Independent same-hand problems

128 brand-new identical opening hands, 64 policy samples per opponent type; the first 32 calibrate the public behavior distribution and the last 32 are scored. Within the same problem the opponent's hand and random numbers are paired, and calibration and scoring sampling are independent. The observer sees only the final public play category, and does not read probability logits, private cards or the legal set.

The public identity probe for the previous three rounds' history uses only history statistics or the history encoder representation, not the current private query. Its test posterior is used to answer these independent problems, to test whether history can recover the predictable differences.

### Independent decision value

From neutral u195450 matches, conditioned on public card count / our hand, **12 independent-source mid-to-late-game information sets** were taken in sequence, not screened by return or opponent difference. At each, 3–4 legal candidates are kept, including the original policy's first choice; the opponent type is assigned only at the scoring node. Hidden hands are resampled uniformly only according to the current information set, and the actual hidden ground truth is not given to the move chooser.

Each type/candidate is valued with **32 move-choosing worlds**, averaging over hidden worlds first and then taking argmax. After sealing the actions of three schemes — not knowing the identity, knowing the true identity, and having only the public-history posterior — they are scored in pairs with **64 independent evaluation worlds**, **82,560 complete round branches** in all. Only the current step is changed, and what follows is still executed by the frozen policy. The main metric is the PPO team round return, with the win rate of the round as an addition.

This is a local diagnosis with a limited candidate set, a fixed follow-up policy, and uniform hidden deals; it is not the upper bound of history's value in natural full matches. The history posterior comes from independent reference matches of the same type, not from the true earlier play of this neutral scoring position.

## 3. Step one: predictable differences exist; return from history is not established

### Knowing the identity can predict some different ways of playing

On the independent same-hand problems:

| Information | Test Brier | Improvement over not knowing the identity; 95% interval |
|---|---:|---:|
| Pool prior, identity unknown | 0.162406 | — |
| True identity given | 0.150210 | +0.012195 [0.007426, 0.017800] |
| Identity inferred from the previous three rounds' public statistics | 0.162406 | +0.000000174 [−0.000000938, 0.000001252] |
| Identity inferred from the previous three rounds' encoder representation | 0.162399 | +0.000006292 [−0.000073055, 0.000081559] |

So one cannot say that "the filtered opponents are all the same". But **the oracle's advantage in behavior prediction does not mean public history can identify them, nor that a profitable level difference exists**. The mean TV between the posterior from the previous three rounds' public statistics and the pool prior is only 0.000869; its identity Brier of 0.921903 also does not beat the prior's 0.921875. The encoder posterior also did not improve the identity Brier.

### Independent hidden deals did not confirm a gain

| Scheme relative to not knowing the identity | Round win-rate increment; 95% interval | PPO round-return increment; 95% interval |
|---|---:|---:|
| Move choice with true identity | −0.297 pp [−1.473, +0.684] | +0.001994 [−0.047040, +0.059083] |
| Move choice with public-history posterior | 0: all actions identical | 0: all actions identical |

The true identity changes the first choice in 27.08% of the weighted conditions; the public-history posterior did not change the prior action in any of the 12 × 320 conditions. The zero difference of the latter means **the two chosen policies are exactly the same**; it is not a zero-width interval estimate of the optimal value of history.

The valuation precision is clearly insufficient: splitting the 32 move-choosing worlds into two halves, the first-choice agreement of the identity scheme is only **44.01%**, and that of the prior is 41.67%. Within the move-choosing sample the identity scheme seemed to gain +0.02588 return, but under independent scoring only +0.00199 remains. This result must not be read as "identity has no value" or "no matter how the reward changes it cannot be learned"; this round keeps it as a limited-precision diagnosis with independent evaluation, and does not treat the branch count as 82,560 independent positions.

## 4. Step two: at present we cannot say at which layer style information vanishes; weak use of the readout reproduces

On the same round-4 test decisions:

| Added history features | Test Brier | Improvement over current context; 98.75% interval |
|---|---:|---:|
| None; current context only | 0.488029 | — |
| Raw public history statistics | 0.501381 | −0.013400 [−0.022900, −0.004262] |
| History encoder representation | 0.495037 | −0.007027 [−0.013179, −0.001074] |
| Attention readout | 0.495794 | −0.007774 [−0.012889, −0.002998] |
| Final decision state | 0.490346 | −0.002323 [−0.004354, −0.000407] |

The current context does have predictive power: the test Brier using only training-set category frequencies is 0.653996. After adding history features, the linear probes generalize worse on this limited dataset; shuffled history statistics also get worse. **This is not proof that "history carries negative information"**, and a linear probe's failure certainly cannot be equated with the information not existing. Even when the true identity is appended to the natural-trajectory probe, the improvement is still −0.000729 [−0.003134, +0.001624]. A limited sample, the current context already explaining the main behavior, categories that are too coarse, or insufficient decoder capacity have not yet been separated.

So there is no evidence chain of "raw history is clearly useful → the encoder keeps it → some layer suddenly loses it"; this round cannot pin down exactly which layer of the public Transformer loses the style information.

### Intervening on the real readout confirms that it rarely steers move choice

This part directly uses the activations actually used at the time of the rollout, to avoid mistaking offline re-encoding error for a network-structure effect. The weighted mean readout vector from the **training set** replaces the real readout of every test-set decision, keeping our current query, the legal candidates and the subsequent computation:

- Of 960 test decisions, only **2 changed their first-choice action (0.208%)**.
- The mean TV of the play probabilities is **0.2238%**; the median is 0.0704% and the 95th percentile 0.9908%.
- The mean vector norm of the real readouts is about 1161.32, and the median norm of a single deviation from the mean is only 8.16.
- Among the private 8-head attention, 7 heads are nearly one-hot on all 960 decisions; the other is 959/960. This refers to u195450's private cross-attention, and does not claim that the public four-layer encoder is saturated.
- About **94.4%–96.8%** of each head's mass lands on old deals, which shows it really reads old-deal representations; "reading old deals" and "using opponent style to improve actions" are still two different things.
- Each head's median cosine between its query and the mean direction is **0.999917–0.999999**, still close to a fixed query direction.

After the readout is replaced by a constant the actions hardly change, which is this round's most direct evidence of weak use. It agrees with the [November 12 Q/K and gradient diagnosis](history-root-cause-2026-11-12.en.md), but does not by itself explain why these weights formed. No normalization was added to the main line and the reward was not changed.

## 5. Numerical and tooling corrections, 2026-11-13

Failed versions and original inputs are kept; none of the problems below was solved by deleting abnormal samples.

1. `PublicTap` originally intercepted only the event-list interface, and the new batch drain bypasses it. The new diagnosis uses a `DiagnosticStore` subclass so that the existing training collector goes through the public event interface; the training code is unchanged. Tests verify the public stream is exactly identical. Before and after adding the native taps, the SHAs of all public trajectory files of the 16 blocks are also exactly identical.
2. The original plan recomputed the layers offline from the raw prefix. Among 5,119 labeled samples, **1** had a log-prob difference beyond `1e-4`: the maximum is 0.02953, the probability TV 0.1704%, and the first choice unchanged. The reproduced cache/re-encoding memory maximum difference is about `9.09e-6`, and the gap between the top two of one head in that decision is only about 0.187; large-scale, nearly tied attention is sensitive to tiny numerical differences.
3. Changed to record directly the query, memory pool, reader and state of the actual cached inference, and then do the analysis and constant-readout intervention. Offline re-encoding is used only for this round's comparison and descriptive attention statistics, with anomalies kept and marked; among the 960 attention samples one recomputed reader is inconsistent. The recomputation from native state to action all passed validation.
4. This **limits** the extrapolation range of the earlier 24 passing CPU cache checks, without overturning the results on those 24 samples. No sign has been found that the cache discards or wrongly reuses history; but small-sample parity can no longer be treated as strict equivalence on all inputs. This round did not test the numerics of the full current GPU path.

## 6. Judgments that can and cannot be drawn

Can be said: the current pool has behavioral differences; this round's history observer did not recover a usable identity posterior; independent endgame evaluation did not confirm a return gain from identity/history; the actual history readout is nearly constant, and the final play responds very weakly to changes in it.

Cannot yet be said: that history in theory carries no extra information, that the model has learned the optimal policy of "history is useless", that the whole encoder learned nothing, that the sole root cause is sparse reward, or that normalization will necessarily improve playing strength. The two gates of information identifiability and decision value have not been passed, and this round's negative result cannot be used directly to approve a main-line training change.

If diagnosis continues, we should first raise the stability of the independent move-choosing valuation and raise the discriminating power of the public-history observer; we must not merely lengthen PPO training, let the small-scale probes keep overfitting, or treat making attention sensitive as already being able to win more.

## 7. Reproduction and artifacts

- Collection: [bench/filtered_history_collect.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/filtered_history_collect.py)
- Held-out probes: [bench/filtered_history_analyze.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/filtered_history_analyze.py)
- Independent decision evaluation: [bench/filtered_history_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/filtered_history_value.py)
- Readout intervention: [bench/filtered_history_mechanism.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/filtered_history_mechanism.py)
- Portable results, protocol, snapshot identities and file hashes: [data/filtered-history-diagnosis-2026-11-13.json](data/filtered-history-diagnosis-2026-11-13.json)
- Raw `.work/filtered-history-2026-11-12/`: the public events and native activations in `collection/`, `questions.npz`, `posterior.npz`, the move-choosing/scoring branches in `value/` and the previously sealed `choices.json`, each summary, and the logs. `.work/` is not in the repository; reproduction requires obtaining the corresponding checkpoint and population-source; it is not a portable code dependency.

Verification: 21 related tests pass, covering public-event collection consistency, rejection of private flags, test labels taking no part in selection, averaging over hidden worlds before choosing an action, independent move-choosing/scoring seeds, and isolation of the existing cached rollout from hidden ground truth. The checkpoint file SHAs are unchanged before and after; the actor parameters after the readout intervention are bit-for-bit unchanged; `train/` and `cpp/` have no changes from this round.
