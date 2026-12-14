[中文](experiment-review-2026-10-04.md) | **English**

# Review of recent experiments: direction, evidence gaps and priorities (2026-10-04)

Scope of review: recent reports, the main-line training and evaluation implementation, and the raw results in `.work/`; the main line is u20264. The goal is understood as "raise general Guandan strength and eventually beat strong external opponents", as in the project's recent records, while the research goal of cross-round adaptation is examined separately. No training was run and no GPU was rented, and no experiment code was changed.

**Judgment: the main line is in the right direction and continuing to train is worthwhile; the value of cross-round memory and the benefit of VRPO are still unproven.** What is most worth adding now is experiments and evaluations that can tell these explanations apart, not adding several training mechanisms at the same time.

## Conclusions that already stand

| Direction | Existing evidence | Judgment this time |
|---|---|---|
| Continue training the main line | Against DanLM: u9989 −1.729 → u15094 −1.558 → u20264 −1.356; u20264 vs u15094 head to head +0.243 [0.184, 0.298] | Evidence of progress against an external baseline and within the lineage; no reason yet to declare a plateau |
| next + belief + outcome auxiliary heads | Same starting point, same night: full is 0.077 higher than control against DanLM; B11 cannot tell them apart; one training seed per arm | A candidate recipe worth keeping, not yet a stable causal conclusion; the contributions of belief and outcome are not separated |
| Learning-rate decay, weight averaging | decay vs main +0.052 [about 0, 0.109], nearly identical against DanLM; the gain from u20264's averaged weights is not significant | Reasonable as a release candidate, but it cannot be concluded that continued training needs decay, nor shown that training cannot continue after decay by restoring the learning rate |
| Test-time search | u15094 vs DanLM, same 300 deals, gain +0.298 [0.163, 0.443] | The gain is clear for this model at this compute budget; u20264 has not been measured |
| belief-weighted sampling | 120 deals, uniform − belief = +0.017 [−0.271, 0.308] | Cannot be told apart, and the interval also allows a gain of practical size; one cannot say belief is useless |
| Q-boosting | MSE of the four-seat trace is lower, advantage-correlation increment +0.013, interval crosses 0 | Postponing the expensive ensemble is reasonable; this is not a rejection of the method itself |

Sources: [strength summary](strength-summary-2026-10-04.md), [auxiliary heads](aux-heads-2026-10-02.md), [learning rate and weight averaging](lr-decay-weight-avg-2026-10-04.md), `.work/search-danlm-2026-10-03/run1/summary.json`, `.work/search-belief-2026-10-03/results.json/summary.json`.

## 1. External evaluation shows progress, but the multi-opponent evidence needs fixing first

It is not that no multi-opponent experiment was done: `.work/mini-ladder-2026-10-03/` already has several external bots. But reviewing `ladder1000/*.json` shows the following exclusion counts:

| Opponent | Deals | Excluded after mirror failure |
|---|---:|---:|
| lalala | 1,000 | 173 |
| flush-bomb | 1,000 | 175 |
| hulalala | 1,000 | 173 |
| ez | 1,000 | 236 |
| chick-squad | 1,000 | 0 |
| egg-pancake | 1,000 | 4 |

`eval/danlm/arena.py:606–610` excludes the whole deal when either leg fails; the confidence interval covers only the successful deals. Failures are related to the specific plays, so missingness cannot be assumed random. The results with the high exclusion rates in the table are not enough to support a reliable ranking of opponents or a complete generalization conclusion; the reproduction records of `their_choice_missing` and the adapter should be examined first.

The main-line DanLM situation is much milder: u20264 had 3,998/4,000 deals succeed and decay had 3,996/4,000. Even if the missing deals are filled with the extreme values of net levels per deal in [−3, 3], the shift in u20264's mean is no more than 0.003; this is not enough to explain the single-night progress of about +0.20. However, the valid set kept for each model is still different, so paired comparisons must use the common set. `our_candidate_unmatched` separately indicates that some candidates were filtered out, which must not be confused with whole-deal exclusion.

Another concrete gap: the arena holds per-game records and per-deal scores in memory, but the returned result keeps only the summary (`eval/danlm/arena.py:623–639`). So "the same 4,000 deals" has not been turned into recomputable cross-model paired differences. The deal ID, the two leg scores, the failure reason, the candidate-filtering statistics, and the model and evaluator identities should be kept.

We recommend keeping the fixed seed=20260929 for the development curve, and confirming on an independent new deal set when deciding to promote a model; do not treat the deals used repeatedly for choosing recipes as an untouched test set. The existing final held-out set does not need to be opened for this review.

## 2. The strength metrics do not yet cover "cross-round adaptation" or "cooperation with unfamiliar partners"

At present the DanLM arena calls `start_match()` for every deal, so the curve measures single-deal ability; `eval/lineage_eval.py` likewise has two agents of the same checkpoint on each side. Both metrics are useful, but neither can answer questions about cross-round identification in a full match, cooperation with an unfamiliar partner, or cooperation across policies.

The recommended evaluation matrix includes: cross play between new and old checkpoints, several external opponents with reliable adapters, a same-model partner versus a fixed different-model partner, and a small number of full matches. Report intervals separately for the single-deal net level and for the full-match win rate, and cluster full-match data by match; the games within one match cannot be treated as independent matches.

The latest conclusion on cross-round history also needs updated measurement. The archived strict FULL/ROUND/NONE/SWAP ablation mainly targeted u2623, and the auxiliary-head report also records that u9989 has no measurable dependence on earlier history; this cannot be extrapolated directly to u20264. Moreover, the belief/outcome heads read the decision state, which contains the rich current observation, so better auxiliary prediction does not automatically prove that the history encoding is useful.

First run a same-position ablation on u20264, and observe the action, the belief loss and the outcome loss separately. If the cross-round content still hardly affects behavior, a comparison of "continued training from the same starting point, FULL versus ROUND" at equal time and equal samples is worth doing; deleting the history at inference measures the current degree of dependence and cannot replace a training control.

Sources: [history ablation](history-ablation-2026-09-29.en.md), `eval/danlm/arena.py:314–316`, `eval/lineage_eval.py:34–35`, `train/history_model.py:609–641`, `train/history_aux.py`.

## 3. The "at most 12%" ceiling from the noise decomposition does not hold

Section 4 of the [VRPO design](vrpo-design-2026-10-04.md) goes from the ANOVA's own-side main effect of 11.8% and interaction term of 78.1% to "averaging only our own actions can remove at most about 12% of the noise". This confuses a fixed random stream with a conditional expectation.

Let two independent random streams X and Y give a return R=f(X,Y). Fixing X on average and continuing to draw Y, the remaining variance can include the Y main effect and the interaction term; but computing E[R|Y] integrates X out, and both the X main effect and the interaction term may vanish. Counterexample: independent uniform X,Y∈{−1,+1}, R=XY. All the variance is in the interaction term, and after fixing X the variance is still 1, while E_X[R|Y]=0 with variance 0.

So the existing ANOVA cannot give this ceiling for Q-boosting, and it cannot be used to prove that a switch to the four-seat trace is necessary. Nor does it prove that our own trace can actually remove 90%: step-by-step conditional expectations, unrecorded opponent transitions, Q error and trajectory weights are all different from integrating over the whole random stream. The corresponding estimator needs to be measured directly. Although the end of the original report notes that "a fixed random stream is not an expectation", that is still not enough to keep the earlier quantitative ceiling.

## 4. The offline screening of Q-boosting lacks a control that matches the actual PPO update

The decision process of doing offline screening first and postponing the GPU if there is no evidence of benefit is worth continuing. `tests/test_q_boost.py` was rerun this time: 11 passed. The problems below are mainly in how the experiment is interpreted, not failures of these basic formula tests.

- **Global correlation is not a sufficient metric for a PPO update.** Standardization removes only a common shift and scale, while the update also depends on the product of the advantage and `∇log π(a|o)`, how the error is distributed over positions, and clipping. "The correlation did not increase significantly" is enough to say that no benefit has been confirmed so far, and not enough to prove that the update would not improve. The valuable next diagnostics are the gradient-direction agreement and the gradient-estimate variance with the actor fixed, and only after that a small-scale training A/B.
- **The four-seat trace and our own trace use the same λ, yet have different time scales.** `eval/q_boost_offline.py:214–227` passes λ=0.95 to both; the four-seat chain decays once per action, while our own chain skips the opponents' actions. A λ control matching the actual step length or effective horizon should be added, together with GAE-four vs Q-boost-four on the same chain, to separate the algorithm, the time scale and the shrinkage effect.
- **Q received extra fitting, the V baseline did not.** `fit()` fine-tunes Q, and the comparison target is the frozen original V critic. A V refit on the same data with the same training budget should be added as a control, to separate action-conditional information from the ordinary benefit of critic adaptation.
- **Pure self-play with independent single deals is not the production population.** In the offline data all four seats are u15094, while the main line has other snapshots, full matches and longer history; even if the offline result is positive, the distribution shift needs to be verified.
- **The critic's input may be insufficient.** The current V/Q read only the observation and the hidden hands, with no history stream and no per-seat policy identity. The actor is a history policy and the population mixes several policies, so "all hands are known" does not guarantee that this critic input determines the true conditional value. This is a hypothetical source of error, worth diagnosing with a history/identity-conditioned critic control of equal capacity, rather than interpreting all the remaining error as insufficient data.

The raw `eval2.json` has 2,142 points from 600 deals, of which 588 deals contain measurement points, at most 11 points per deal. The original script bootstrapped by point. This time we resampled whole deals 2,000 times (seed=20261004), and checked point by point that the truth in the raw test/test2 pickles equals the summary rows, obtaining the following intervals for the correlation relative to GAE-own:

| estimator | Increment | 95% interval from the whole-deal bootstrap |
|---|---:|---|
| GAE-four | +0.0098 | [−0.0076, +0.0277] |
| Q-boost-own | −0.0045 | [−0.0250, +0.0168] |
| Q-boost-four | +0.0128 | [−0.0141, +0.0395] |

The reading has not flipped: the current data cannot confirm a gain in correlation. The first part of the original design document still says "design only", while the later part already has Stage 1 results and still keeps the earlier GPU Stage 2 plan; the status should be made consistent before execution.

The theoretical object of the paper is the policy-gradient term, and it requires on-policy, an accurate Q or a specific λ condition; the theoretical guarantee cannot be applied directly to the current results with finite data and a finite critic. Original: [Fan & Farina, §3.2 / Theorem 3.1](https://arxiv.org/html/2605.19235v1#S3.SS2).

## 5. The auxiliary heads and opponent diversity need clearer causal attribution

The +0.077 for full is well worth chasing, but the 4,000-deal evaluation of a single training seed does not cover training randomness. The later progress from u15094 to u20264 verified that this lineage can keep getting stronger, but control was not continued at the same time, so "the auxiliary heads improve the learning curve over the long run" has not been separately verified. First replicate full/control, and only then split belief/outcome; do not change the data distribution, the network, the loss and the learning rate all at once.

Three places in the [opponent-diversity plan](opponent-diversity-plan-2026-10-03.md) need tighter wording or controls:

- "Self-play has no habits, so next-token is ineffective" is a possible explanation, not a proven cause. Snapshots from the same lineage may have preferences, but the differences may be not large enough, not stable enough, or not worth exploiting.
- The evidence for "ORACLE did not use the given style" is insufficient. [Phase 1a](history-habit-phase1a-2026-09-30.en.md) states explicitly that the z-flip diagnostic was not done, and ORACLE/ROUND changed the context and the style input at the same time. A helpful control is the same ROUND input with and without the oracle style; first prove that knowing the style helps, then ask whether it can be identified from history.
- Requiring SWAP to affect actions cannot be a necessary condition for all strength gains. Diversity training may improve general robustness even without learning cross-round identification; that can be a valid strength gain, it just cannot be called cross-round adaptation.

## 6. The search gain is real, but the performance boundary and the transfer loop are still missing

The search for u15094 takes about 123 seconds per deal; the time for triggered searches is p50≈2.07 seconds, p95≈8.82 seconds. A curve at a fixed compute budget on u20264 should be added, and the actual per-step budget measured for the final running environment. "+0.30 net levels" can be taken as a strength result for this configuration, and cannot automatically be treated as the gain of a deployable configuration.

belief sampling has only 120 deals and a wide interval. Improved prediction of marginal holding probabilities also does not guarantee that the world distribution after constrained sampling is calibrated or that candidate ranking is better; the post-sampling marginals, the constraints and the decision gain need to be tested before deciding to scale up. The search rollout uses each seat's own policy, while real opponents differ; this is also an error source to measure during transfer.

"Search is roughly equal to an extra 450M decisions" comes from converting the slope of the historical curve; the slope changes with training and recipe, and search itself continuously consumes inference budget, so it should be kept as an illustrative approximation, not as a cost-equivalence conclusion for a training plan.

## Recommended order of execution

1. **Fix the measurement first.** Save per-deal results and failure records; isolate or fix the external adapters with high exclusion rates; verify the current main line on a new deal set, and add reliable coverage of several opponents, different-model partners and full matches.
2. **Keep ordinary continued training of u20264 as the anchor.** Compare new methods on two bases, strength/time and strength/decisions, and record learner rows at the same time; the total number of environment decisions cannot be taken directly as the number of training samples for each recipe.
3. **Pick one branch with cheap diagnostics.** The history ablation on the current checkpoint; or fix the Q diagnostics above, with a fitted-V control and a matched-horizon control. High-noise results with no difference should not be followed by repeated costly trials.
4. **Replicate the most promising change.** Add independent training seeds for full/control; formal architecture conclusions follow the project's T8 requirement of at least three seeds. Only a replicated gain becomes the conclusion that "the recipe works".

Actually verified this time: read the raw JSON and the implementation; recomputed the whole-deal bootstrap of the Q offline results; ran the 11 Q-boost core tests. The full arena was not rerun, and it has not been shown that the new controls above will raise playing strength.
