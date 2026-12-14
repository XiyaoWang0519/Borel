[中文](history-identification-2026-11-15.md) | **English**

# u195450 / filtered: history identifiability, layer-by-layer readout and conditional-behavior diagnostics

Date: 2026-11-15. Status: **all diagnostics complete; main-line training not modified.**

**Public history does identify the useful differences among this set of opponents.** Using a public-history probability reference built from known frozen policies, 1/3/10 deals recover about **42% / 79% / 98%** of the true-identity prediction advantage. Using only the part of the history whose hands can be determined from the public record, with no dependence at all on hidden-card Monte Carlo, 3 deals still recover **67%**. Therefore the previous result, "knowing the identity helps but the learned predictor did not measure it", cannot be read as the history having no identity information.

On the other hand, the 48 diagnostic fits on raw tokens, the embedding, the four-layer encoder, the final norm and native attention all failed to establish a stable predictive gain. **The raw-token probe also failed, so these negative results cannot locate the information loss solely in the encoder or in attention.** The representative fits clearly reduce training loss while validation loss worsens; dead diagnostic heads are not the main explanation this round.

A supplementary control on another 160 new test histories shows that explicitly combining the legal choices available at the time and the deviation of the action from the u195450 reference policy recovers about **4.56%** of the identity gain at 10 deals; play frequency alone has no reliable gain. The paired improvement over the frequency baseline stays positive after correcting for 12 comparisons. This supports checking first **how to extract stable policy preferences from historical actions and the choice opportunities at the time**, but does not prove that this factor is the only root cause, nor a gain in winning.

## 1. Scope and fixed sources

The user authorized running the probability reference, the history-length curve and the layer-by-layer readout diagnostics, to separate as quickly as possible "the history carries no information" from "the model has not learned to use it". All experiments are local frozen-policy inference, separate diagnostic heads or statistical fits; there is no PPO, no change to the main-line configuration, no remote job operation and no new GPU rental.

- Our side and reference model: u195450, SHA256 `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`.
- The same u196664 filtered pool, SHA256 `a5f4673410c291ecd00b5adaee2869f967ca72412935179ec585876783135fbb`; 20 fixed snapshots, 16 archive ones each with weight 0.03125, 4 recent ones each with 0.125.
- The native encoder, Q/K, attention, and private/action/fusion modules are kept; each candidate opponent computes the history probability with its own encoder weights.
- In each history the two opponent seats 1/3 are fixed to the same snapshot, and our seats 0/2 are u195450. It is a controlled task with a known pool, fixed identity and opponents of the same type partnering each other, not the main line's mixed-seat distribution.
- u195450 predates this pool's u196000–u196664 snapshots. The probability reference knows the full weights of these 20 candidate policies; its performance must not be read as u195450 being supposed to have memorized the numbers of these future checkpoints in advance.

The neutral public prefix of the original [same-hand / hidden-deal experiment](filtered-identity-oracle-2026-11-15.en.md) contains no information about the type to be identified. This round regenerates histories actually produced by the corresponding opponents, and then applies the inferred results to the same independent standard questions.

## 2. Histories and test split

Main data: 20 types × 32 groups × 10 deals, **640 groups, 6,400 complete rounds**. For each type, reps 0–19 are training, 20–23 validation, 24–31 test, i.e. 400/80/160 groups. The three history lengths 1/3/10 share the prefix within a group; 0 deals is the original pool prior. Grouping is by complete history, and never puts different lengths of the same history into different sets.

Matches proceed normally, the policy samples by softmax, and tribute/return tribute continue to use the declared greedy heuristic. If a match ends naturally within 10 deals, a new match is started with the opponent identity fixed, with the game KV reset as usual. The main data had 161 match restarts. The per-token encoder encodes by actual match; the 10-deal archive diagnostics can merge the representations of several matches. This archive-reading experiment of native attention is not the main line's cross-match memory mechanism. The main 3-deal task has no cross-match restart issue.

After seeing the negative results of the general probes, the conditional-behavior supplementary plan was sealed, and then **160 groups, 1,600 deals of new test histories** with reps 32–39 were generated. The supplement reuses only the original training/validation sets; the main test 24–31 was not used to choose the supplementary model, and the new test was not used to choose hyperparameters.

In total **800 groups, 8,000 deals, 707,399 public events**. The hashes of all 800 public history files were checked. The raw private-card audit data is stored separately, used only to verify the reconstruction is correct; the probability computation and probe inputs do not read that file.

## 3. How the probability reference avoids private-card leakage

### 3.1 Why many full histories can be computed exactly

At the end of a round, the cards each seat has played, the remaining card counts and the public tribute transfers are all public information:

- If only one seat has not finished, its remaining cards are the whole deck minus all publicly played cards, and can be deduced.
- If both opponents have finished, each opponent's hand for this round can be reconstructed from the public plays and the tribute record, even if our two seats still have unknown cards.

In the latter case, with the public history fixed, an opponent's policy depends only on its own hand and the public information. All opponent action probabilities are the same under different hidden deals of our side; the probability term of our own policy is independent of the candidate opponent's identity and cancels in the identity likelihood ratio. So the identity-related factor can be computed exactly without reading the true private cards.

Among the 2,400 validation/test deals, **1,825 deals (76.04%)** satisfy the exact condition above. The audit separately rechecked with the true initial state, and the public reconstruction can reproduce the opponent's complete observation at the time. The audit ground truth did not enter the probability computation.

### 3.2 How ambiguous rounds are integrated

For the other rounds, consistent candidate allocations for the remaining hands are constructed from the publicly played cards, the remaining counts and the tribute constraints, and then the **whole action trajectory** is replayed from the start of the round. Hands are not resampled at each step. A candidate allocation must pass the rule engine's legal actions, the public card counts, the phase, the tribute and the greedy exchange behavior.

Duplicate cards from the double deck affect the prior. The proposal distribution allocates by the remaining physical cards, using the following importance correction:

`prior(initial deal) / proposal(residual allocation) ∝ prod residual_count! / prod initial_count!`.

Omitting this term overestimates partial allocations in which "a seat has already played one card and still keeps a second card of the same kind". A unit test checks this correction on a small enumerable deck.

The main analysis uses two independent groups per ambiguous round, with 32 valid candidate allocations per group. In the first version, plain rejection sampling hit the run limit on 12 groups of histories, and those histories were not scored; they were then completed with an exact hypergeometric proposal constrained by the public minimum holdings and the tribute-card rank upper bound. The new proposal's normalizing constant is independent of the identity, and the same importance ratio is still used. In the end **all 240 validation/test histories were completed, with no hard cases discarded**.

The results of the two groups are merged in raw likelihood space and then accumulated deal by deal; separately normalized identity posteriors were not averaged and passed off as a joint likelihood. All identity priors keep the original pool weights.

### 3.3 Capability and limits of the reference

The full probability reference is not a learned prediction head, and the main 3-deal result was not obtained by temperature fitting either. A separate global likelihood temperature was chosen on the validation set, including 0 (falling back to the prior); at 3 deals it chose 1, the same as the uncalibrated result.

There is also a `resolved_rounds` reference, which accumulates only the rounds without hidden-card ambiguity described above. It does not depend on hidden-card Monte Carlo at all, but ignores other public evidence and the choice patterns of the exact rounds, and **is not the full optimal posterior**. Its independent test gain being positive is enough to prove that public history carries information.

## 4. Unified questions and metrics

The 192 independent neutral standard positions of the [previous report](filtered-identity-oracle-2026-11-15.en.md) are reused, 64 for each of the three phases, with 128 hidden deals each for A/B per position. The history source and the question deals are independent; the history infers the identity, and then that identity distribution is used to mix the answer probabilities of the corresponding frozen opponents.

The main task is the 11 play types, with the full public action as an additional task. For each type the hidden hands are averaged first. The cross products of the independent A/B groups are used to estimate the ideal marginal Brier improvement, avoiding the positive bias of a finite sample of hidden deals; the actual independent-prediction improvement from predicting B with A, averaged after swapping, is also kept.

Main metric:

`recovery fraction = Brier improvement from history inference / Brier improvement from directly knowing the true identity`.

The denominators reuse the same question bank's **0.00150414** (11 types) and **0.00098696** (full action). The identity hit rate is only an auxiliary metric; confusing two similar policy ids may hardly harm action prediction.

The 3,000 bootstrap resamples resample the history source and the independent deal seeds together: histories are stratified by fixed opponent type keeping the pool weights, and questions are stratified by the three phases. The training random seeds are only used for model averaging and are not counted as additional data. 3 deals is the main length; the other lengths are curves. For the supplement, 4 feature groups × 3 lengths, with 12 Bonferroni-corrected intervals additionally reported for the main play-type task.

## 5. How much identity gain public history recovers

Independent main test of the full frozen probability reference:

| History | Identity accuracy (pool-weighted) | Play-type Brier improvement | Recovery fraction and 95% CI |
|---|---:|---:|---:|
| 0 deals | 12.50% | 0 | 0 |
| 1 deal | 38.67% | 0.000634 | 42.18% |
| **3 deals** | **60.55%** | **0.001190** [0.000680, 0.002080] | **79.13%** [73.04%, 84.42%] |
| 10 deals | 76.95% | 0.001470 [0.000855, 0.002542] | **97.75%** [96.25%, 98.85%] |

The accuracy baseline at 0 deals is 12.5%, not 5% for a uniform 20 types, because the pool prior is non-uniform.

The full-action gain at 3 deals is **0.0007865** [0.0003948, 0.0014601], recovering **79.69%**. The actual independent-prediction improvements including the finite-deal estimation penalty are: play type **0.0011140**, full action **0.0006870**.

The `resolved_rounds` reference, which does not depend on hidden-card sampling at all, has 3-deal identity accuracy **57.81%**, play-type improvement **0.0010059** [0.0005951, 0.0016782], recovery **66.88%** [57.93%, 75.12%]; at 10 deals recovery is **95.48%**.

With the history of the wrong opponent, the 3-deal play-type gain becomes **−0.0015777** [−0.0030013, −0.0007788]. With another independent history of the same identity, the average gain stays consistent. The latter, in this question bank, is a check that permutes all histories within the identity, and equal means are expected by design; it cannot be used to infer that the real current game does not need position matching.

These are recovery fractions of the very small identity gain of the previous report, and **no win rate or net level-difference improvement was measured**.

## 6. Re-check with more hidden-card samples

Before looking at the high-precision results, the first two groups of each type's main test (reps 24/25) were designated, **40 histories** in total, and each independent group was increased from 32 to 128 valid hidden deals.

| History | Same 40 groups: play-type gain with 32 per group | 128 per group | Difference 95% CI |
|---|---:|---:|---:|
| 1 deal | 0.00064421 | 0.00064406 | [−0.00001355, 0.00002097] |
| 3 deals | 0.00116962 | 0.00122708 | [−0.00000433, 0.00014200] |
| 10 deals | 0.00148443 | 0.00148110 | [−0.00000824, 0.00000024] |

The overall gain conclusion is not overturned, but **it cannot be claimed that the per-history posterior has converged**. The median ESS of the ambiguous rounds in the main analysis is about 6/32; the mean A/B posterior TV at 3 deals is about 0.0555, with a maximum of about 0.9925. In the high-precision subset the mean A/B TV at 3 deals is still about 0.0523, with a maximum of 0.8574. The likelihood of some hand explanations is very concentrated, and sampling still affects specific identity probabilities.

Therefore the full reference's "79%" is the measured prediction result of this public algorithm, not a proven optimal information ceiling; the 67% result without Monte Carlo is the key independent support. The high-precision run completed all 40 groups, in about 777 seconds.

## 7. Layer-by-layer probe results

Readout positions: raw public tokens; embedding; encoder layers 1–4; final stream norm; native attention output. The encoder encodes causally by actual match, taking the past complete rounds, with no information from the future test question.

The sequence probe applies `MLP + LeakyReLU` per token, takes mean/max first by public round × seat, then a group MLP, and finally mean/max across rounds by seat, outputting an identity posterior. The raw input has about **58,644** parameters, and each encoder position **54,932** parameters. Native attention uses the question bank's fixed own-hand queries 0–3 to read the history, and a LeakyReLU head with **68,244** parameters then predicts the identity. This readout reference is a diagnostic, not training of the actual play head.

Each group has 3 random seeds × 2 learning rates × 1,200 steps, **48 fits** in total. The same head is trained by sampling the length of 1/3/10 deals uniformly, with the number of steps and learning rate selected by the 3-deal validation identity CE, allowing step 0 to be chosen. Training-set statistics are standardized; the test does not select the model. In the end the posteriors of the three seeds are averaged.

Play-type gain on the 3-deal main test:

| Input | Brier improvement | 95% CI |
|---|---:|---:|
| raw public tokens | +0.0000000012 | [−0.0000000126, +0.0000000112] |
| embedding | +0.0000000137 | [−0.0000001561, +0.0000001377] |
| encoder 1 | −0.0000000924 | [−0.0000008380, +0.0000004954] |
| encoder 2 | −0.0000002091 | [−0.0000012197, +0.0000007791] |
| encoder 3 | +0.0000001171 | [−0.0000062889, +0.0000056262] |
| encoder 4 | −0.0000018367 | [−0.0000081434, +0.0000043617] |
| stream norm | −0.0000034015 | [−0.0000110083, +0.0000035106] |
| native attention | 0 | all three seeds chose step 0, outputting the prior |

At 10 deals these probes also establish no gain. The zero change at step 0 cannot be interpreted as an information upper bound of that representation; it only shows that this validation selection procedure gave up on using the history.

### The diagnostic heads do learn, but generalize poorly

In the **240 gradient checks** of the 48 fits, the recorded gradient norm of every parameter tensor is nonzero and finite. The three representative heads (raw, final norm, native) were also rerun with exactly the same training setup, checking only training/validation, without changing the original selection or test results:

| Representative head (seed 71, lr 0.001, 1200 steps) | Initial CE | Final training CE | Final validation CE |
|---|---:|---:|---:|
| raw token | 2.7726 | 0.2000 | 16.4319 |
| stream norm | 2.7726 | 0.7801 | 6.8704 |
| native readout | 2.7726 | 1.3531 | 4.3458 |

This shows the heads are not entirely stuck or entirely without fitting capacity, but they did not turn the patterns memorized in the training histories into stable policy identification in new deals. The result belongs to these limited-size diagnostic learners, and cannot prove that a stronger decoder could not succeed.

## 8. Control on the new test set: "what choices were available at the time"

This is a supplement designed after the negative result of the main probes, then sealed and used on **another batch of 160 new histories**. Only complete rounds in which both opponents' hands can be publicly reconstructed are used; all groups share the same available rounds, counts and length information.

Features are added level by level:

1. `choice_only`: only count the 11 play types actually played.
2. `opportunity`: by lead/response and remaining-hand bucket, count "actual action category − the category expected by the frozen u195450 over the legal choices at the time".
3. `fisher`: using the feature `h` of u195450's last action linear layer, accumulate `h(actual action) − sum_a pi(a) h(a)`. This is the direction of the action log-probability, computable in closed form, and does not update the model backward.
4. `combined`: the frequencies, conditional residuals and action features above merged.

**These inputs only call u195450 and do not query the weights of the 20 candidate opponents**. They have less prior knowledge than the full probability reference, which compares policies candidate by candidate. Only a weighted ridge diagnostic head is trained, with the regularization strength chosen on the old validation set, including a fallback to the prior.

New test, 10-deal history:

| Feature | Play-type Brier improvement | Recovery fraction | 12-comparison corrected interval (Brier) |
|---|---:|---:|---:|
| play frequency only | −0.00001497 | −1.00% | ordinary 95% interval crosses zero |
| plus conditional opportunity residual | +0.00003292 | 2.19% | [0.00000306, 0.00008161] |
| u195450 action-feature deviation | +0.00004760 | 3.16% | [0.00001747, 0.00009346] |
| combined | **+0.00006862** | **4.56%** | **[0.00002435, 0.00014458]** |

The paired improvement of combined over the frequency baseline is **0.00008359**, with a 12-comparison corrected interval of **[0.00003241, 0.00016829]**. The main 3-deal supplementary result is still very weak: the combination selects the prior, and the action feature alone recovers only about 0.35%. The small success at 10 deals must not be packaged as history reading having been fixed.

The more direct meaning is that "once played a single / a bomb" and "still tends to play this way when other choices exist" are not the same statistic. After explicitly adding the choice opportunity at the time, the small diagnostic starts to obtain a generalizable signal; this also includes the extra inductive bias of the frozen reference policy, so the gain cannot be attributed entirely to one hand-made feature.

## 9. Where this now locates the problem, and what is still unknown

Established:

- Within this set of fixed opponents and these real histories, public history carries transferable policy-identity information, and 3 deals already recover a considerable part of the identity prediction gain.
- The current general learned probes and the native readout did not extract a verifiable generalizable gain; it is not simply because the gradients of this round's diagnostic heads were entirely dead.
- Choice conditions reconstructed from public information, combined with the frozen reference policy, help a small statistical model extract a little signal; "the association between actions and the opportunities at the time" deserves priority.

Not yet established:

- It cannot be uniquely concluded that some encoder layer loses information or that attention is the only fault. The raw-token learner also failed, and there is not yet a strong, successful general raw-sequence decoder to serve as a layer-by-layer upper bound for comparison.
- It cannot be determined from this that insufficient model capacity or sparse reward is the only cause. A separate head with dense identity supervision likewise shows a generalization problem, and the credit assignment of the main-line RL was not intervened on this round.
- Recognizing a fixed, known set of 20 policy types does not represent recognizing unfamiliar or continually changing opponents. The identity reference has a stronger prior over the candidate policies than the main model.
- What is compared is predictive value on independent standard questions, not the natural current-game posterior, nor policy counter-play, win rate or net level difference. The denominators of this round's 79%/98% are still the very small identity prediction advantage of the previous report.

Suggested next research (**not run**): in an independent copy, turn the publicly reconstructible historical decisions into dense supervision of "which choices were available at the time and how far the actual action deviated from the reference", first verify that the learned representation recovers the identity prediction gain in new deals, and then check whether native attention can read this representation that has been verified useful. Main-line training stays as it is.

## 10. Verification, sources and reproduction

Implementation:

- `bench/history_identification.py`: real histories, public whole-deal replay, exact / importance-sampled likelihood.
- `bench/history_identification_probes.py`: frozen-layer features and independent sequence/readout probes.
- `bench/history_identification_score.py`: probability reference, gain on the independent question bank, double-grouped intervals and the high-precision re-check.
- `bench/history_opportunity_probe.py`: new test histories, conditional opportunity/action features and the ridge control.
- `bench/history_probe_fit_audit.py`: audit separating training and validation for the three diagnostic heads.
- `tests/test_history_identification.py`: double-deck proposal weights, hypergeometric sampling, whole-deal hidden-state consistency, public reconstruction, the Brier scoring identity, positive/negative controls, live gradients, the action-feature gradient formula, test-set isolation.

Portable results: [full JSON](data/history-identification-2026-11-15.json), including the main results, the selection records of the 48 fits, the 40-group high-precision re-check, the new-test supplement and the training-fit audit. The original negative-result report is kept.

The related tests **32 passed**. The report links, the 40-group high-precision results, the same-identity history control and the hash of the selected diagnostic checkpoints were all checked and passed. `git diff -- train cpp` is empty, and the original unrelated dirty files were preserved.

Local evidence `.work/history-identification-2026-11-15/`: the sealed protocol, `histories/*/public.pt`, the separate `audit-private.pt`, `likelihood-32/128.npz` with the task receipts, features, 48 probe directories, choices, the summaries, `fit-audit.json`. The private-card audit file is not an algorithm input. The end hashes of the original actor/pool files all equal those at the start; there was no interaction with main-line jobs.

Version note: the collection source file has been archived as `source-collect.py`, with a hash consistent with the original sealed protocol. The first-version likelihood is also archived; later changes only improved the public-constraint proposal, added one DP range guard, and added statistical audits. The source hashes of some repair tasks were read at the end, and this range guard was saved in between, so those hashes are stage-file records and not a bit-by-bit proof of the in-process code version. The current full implementation, the stage receipts, the raw probabilities and the final analysis hashes are all kept for re-checking; the original protocol was not silently rewritten.

Resource note: each task pool had at most 4 workers, with one torch thread per worker; the end of collection briefly overlapped the start of the likelihood, with at most 8 workers, after which the main tasks were allocated 2+2. All ran on the local CPU and involved no main-line training resources.

Main commands:

```sh
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification collect
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification likelihood --replicate-start 20
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification likelihood \
  --particles 128 --replicate-start 24 --replicates 26 --workers 2
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification_probes prepare
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification_probes train --workers 2
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .work/external/danlm-venv/bin/python -u -B -m bench.history_identification_score --probes
```

The source above later included the proposal repair, and cannot directly overwrite the original sealed collection protocol in the old directory. A full rerun should use a new `--root`; a statistical recomputation on the existing raw results keeps the old protocol. The supplementary experiment runs `bench.history_opportunity_probe fresh/features/score` in turn, and the separate fit check runs `bench.history_probe_fit_audit`.
