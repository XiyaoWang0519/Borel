[中文](habit-attention-ab-plan-2026-10-17.md) | **English**

# Plan: verify exploitation first, then test cross-round reading with a conditional habit (2026-10-17; revised 10-18)

Status: **design revised; the conditional opponent is not implemented, and no new training or new measurement has been started.** Correction of 2026-10-18: stages 0a and 0b are both finished; the earlier route of "lower the strength of the single-axis bias and run ORACLE / FULL / ROUND directly" is stopped. The text below replaces the October 17 strength-selection rule, the optional value recheck and the launch conditions of the three arms. Historical results stay in their own reports and are not rewritten as evidence for the new experiments.

This revision separates two things: **1a checks whether a known habit can be exploited by PPO + the current-action fusion; 1b designs and screens a sparse, high-impact conditional habit; only after both pass does 1c, the three-arm cross-round reading experiment, run.** "Fires rarely" is not treated directly as "worth remembering". This document is not authorization to rent machines, pause the main line or increase the budget. It keeps the scope of the diagnostic exception approved on September 30: fixed read-only Transformer opponent pack, continue training from u2623, ORACLE can read the true z; all weights, data and conclusions are isolated from the main line.

## Evidence and corrections

| Object measured | Result | What it can support |
|---|---|---|
| All-game pass b=4, oracle-z against the fixed 50/50-blind endgame planner | 201 deals, +8.96pp round win, 95% CI [+1.99,+15.92] | A strong habit has multi-step exploitation value; this is not the gain of oracle over a ROUND that updates its posterior |
| Stage 0a, pass b=4 | From deal 2 on, ROUND's mean true-type posterior in the first half of the deal is 0.948 | With the current instrument the evidence within one deal becomes sufficient very quickly, so it is not suited to diagnosing cross-round reading directly |
| Stage 0b, pass b=1 / bomb b=2 | 700 matches each; FULL-posterior − ROUND-posterior is −0.57pp [−2.71,+1.57] / 0.00pp [−1.43,+1.29] | The weak biases measured so far have not established a cross-round gain worth training for |

Sources: [whole-game value](history-habit-round-2026-10-17.en.md), [identifiability](habit-identifiability-2026-10-17.en.md), [cross-round value](habit-crossround-value-2026-10-18.en.md). These results reveal the frequency/strength trade-off of the **all-game single-axis biases that were measured**; they are not an impossibility theorem for all biases, all states or all models. After conditioning, the value must be measured again; the +9pp of all-game pass b=4 cannot be inherited.

### Information boundary of the current "ideal posterior"

Source check of 2026-10-18: `bench/habit_identifiability.py` and the cross-round scripts read the acting seat's actual observation and legal candidates through `bench/history_value_tasks.py:decision_probabilities`, and then compute the likelihoods of the two policies. So the existing posterior is a **privileged-likelihood diagnostic given the opponents' actual private cards/candidates**, not a pure public-history Bayesian posterior that has been implemented. The numbers of 0a/0b are kept as the historical results of that instrument; one cannot declare from them that a public ROUND would necessarily identify just as fast.

From here on, report these separately: the true-z oracle, the privileged posterior, and the publicly realizable FULL/ROUND posteriors. A public predictor may use only the public events of the corresponding view and the current public summary; it may not take opponents' hands, legal candidates, the forced flag or the true z as input. Labels are used only for offline fitting/scoring. The public predictor may be fitted and calibrated on independent matches; until that step is done, screening by the privileged posterior is only a diagnostic and is not enough to release 1c. The difference of a planner with finite candidates and finite rollouts is a measured reference value, **not a strict upper bound on the gain of a learned policy**.

## 1a: strong-habit exploitation check, training only ORACLE and ROUND

The opponents are still **all-game pass b=4**: a fixed copy of u2623, both opponents with the same z, z drawn independently once per match and kept for the whole match, balanced between signs; tribute/return tribute keep the declared heuristic. Do not run FULL first, and do not change attention, QK norm or the fusion structure in this step.

To test only whether "being given the answer is useful", the two arms must see histories of the same length:

| Arm | History and label | Purpose |
|---|---|---|
| ORACLE (1a) | This deal's events + the true z, still through the existing zero-initialized style embedding / action-fusion path | The ability to exploit a known type |
| ROUND | The same within-deal view, no label | A control that can learn on its own from this deal's public actions |

**Implementation gap:** currently `habit_view=oracle` is the whole-match history + z, while `habit_view=round` is this deal's history without z; these two existing switches cannot be called a pure label control directly. Before 1a starts, the history view and the label switch must be decoupled, covering collection, PPO recomputation, caches, resume and evaluation. The existing `style_input` embedding stays zero-initialized; the answer of this check must not be changed by a new fusion structure. If a rerun of the old-style full+z against round is done separately, it can be labeled only as a confounded control that changes the context and the label at the same time.

### ORACLE ≈ ROUND is not automatically judged a training failure

The +9pp is an advantage over a fixed 50/50-blind planner. When ROUND can infer a strong habit, equality of the two arms may well mean **both have learned to exploit it**. So a paired label intervention on a frozen ORACLE must be done as well: the same model, the same initial deal/seats/true opponent z, given the correct z and the flipped z respectively; only the learner's input changes, and the opponents' behavior must not. Save the change in the action distribution at the same position, and score the real return of the complete paired matches. Later trajectories are allowed to diverge because the actions differ, and the statistics are paired by original match-seed cluster.

- **Exploitation passes:** the correct label has a reproducible positive gain over the flipped label, the direction agrees across the two training seeds, and the pooled paired 95% CI lower bound is > 0; also report round win and PPO `seat_return`, and whether the gain is only because the wrong label degrades the policy. It proves that the label is used usefully, not that the level of a search planner is reached.
- **ORACLE > ROUND:** together with the label intervention, supports that giving the type improves the learned policy; it is not evidence of cross-round reading.
- **ORACLE ≈ ROUND, but the correct label beats the flipped label:** the known habit is exploitable; ROUND may already read it from this deal, and this does not diagnose a PPO failure.
- **No label gain:** first check z injection, gradients, collection/recomputation consistency, training curves and the value of the independent task. Only after exploitable room is established by a control with the same information and the interval is narrow enough should PPO credit assignment / action fusion be listed as a candidate bottleneck; the root cause cannot be located from the zero difference between the two arms alone. A wide interval is undecided, not equivalence.

The suggested budget is still 2 training seeds per arm, 40 million total collected decisions each time, saving every 5 million; also report the actual learner decisions. Two arms make 4 runs and 160 million total decisions in all, **a plan whose budget is yet to be settled**. Seed pairs share the paired initialization, optimizer state, opponent assignment and deals; record the actual match rate, and do not claim paired trajectories merely because the seed parameters are the same. A reduced single-seed version is only a pilot, not a structural conclusion. Learning curves that fail or are still rising are not automatically extended.

## 1b: separate trigger frequency from conditional impact

The candidate policy is defined as:

`pi_z(a | o, H) ∝ pi_base(a | o, H) * exp(z * b * g(H, seat) * f(a))`

- `b=4` is a fixed conditional impact, and `g` controls the trigger frequency on the public state; b is no longer reduced to create a need for memory.
- `g` depends only on public information before the action, and is independent of z, the hidden card pattern and the action that will be drawn.
- When `g=0`, for the same complete policy input the action distributions for the two z values must be identical to base; the tilt is added only when `g=1`, and all legal actions remain selectable.
- z is drawn once per match and shared by both opponents; it is not redrawn per deal, per trigger or per search branch. FULL keeps the public evidence across deals, and ROUND resets at the encoder/cache level. The opponent's trigger state is not a label for the learner.

### First candidate: limited endgame response (not a tilt over the whole endgame)

Fixed specification, not yet measured: `axis=pass, b=4, live_cards=10, responses_per_seat_per_round=1`.

Before each opponent seat's Play decision, `g=1` if all of the following public conditions hold:

1. At least one seat **still playing** has a public remaining card count of 1–10; a seat already finished with 0 cards is not counted in the minimum.
2. This is a response to a non-pass play by the other team that has not yet been beaten, not a lead and not beating one's own partner.
3. This seat has not yet used up a response opportunity satisfying the above conditions in this deal.

Once that public response is carried out the opportunity is consumed, **including a forced pass or another only legal action**; one may not look at the private legal candidates to decide whether to consume it. At most one per opponent per deal, and at most two activations in total for the opponent team; a new deal resets the counts but not z. The tilt changes behavior only when pass and non-pass both have positive probability; such "effective triggers" are counted only in the privileged diagnostic log and do not leak into the public predictor. The public trigger count and the number of effective information events are reported separately.

This cap avoids exposing the style for dozens of consecutive steps as soon as "someone has ≤10 cards" holds. The strength is still 4, but too few opportunities may also reduce the total exploitation value to zero, and **it is not assumed to pass the gate**. The search must be allowed to start from our preparatory actions before the opponent exposes itself; one cannot wait until the trigger action has been observed and the posterior has already updated to measure the information value.

A bomb/straight-flush (tube) response is a fallback candidate: the trigger condition may use only the patterns already public on the table, and may not use private conditions such as "the opponent has a bomb / can beat it". A frozen opponent roster (such as u2623 vs u86800) is also a fallback: each match has a fixed identity, with the same prior and paired arrangement on both sides. But differences between historical checkpoints are not a guarantee of sparsity; the existing [multi-checkpoint public prediction result](public-history-diverse-2026-10-16.en.md) shows only a small prediction gain and cannot replace decision value. Both fallbacks need a separately sealed concrete protocol and must pass 0a/0b again, not be mixed with the first candidate or enlarged without limit after seeing results.

### Pass 0a again: how much uncertainty remains before exploitation

First do a cheap screening with the conditional version extended from `bench/habit_identifiability.py`, then verify it with an independent public predictor. For the first candidate, the suggested development screen is 64 matches, at most 6 deals per match, z balanced; this is a screen, not a formal positive result. The old output directory or the old rule of "largest b in the first half of the deal" must not be reused.

The posterior before each action and the order of events must be recorded, not only the half-deal average:

- Per deal: public response opportunities, effective triggers, counts of forced/no-style-difference cases (the latter two are privileged diagnostics), and the position of the first trigger.
- From deal 2 on, the **decision point where we are first in a public 1–10-card endgame condition and no opponent trigger has yet been consumed in this deal** serves as the predefined pre-trigger anchor; matches missing an anchor are reported with their coverage separately and cannot be silently excluded.
- The FULL/ROUND true-type probability and calibration error at the anchor, and the change of the posterior before and after each opponent trigger; how many of our key decisions after the first exposure still show a gap.
- The same-input consistency of FULL/ROUND in deal 1, and a negative control with histories shuffled across matches; all predictions use pre-action information and read neither future actions nor the result of that deal.

0.75/0.95 are kept only as **screening targets at the new position**: at pre-trigger anchors from deal 2 on, averaging first within a match and then across matches, public ROUND < 0.75 and public FULL > 0.95. The privileged posterior is listed separately and does not replace the public gate. The anchor coverage and the no-trigger probability must be shown with the results; satisfying the condition at only a few selected anchors cannot bypass the full-sample value gate below. After the development screen passes, freeze the habit, the predictor and the thresholds and confirm on unseen matches; if no candidate passes, stop and do not launch the three arms.

### Pass 0b again: the information difference must change a valuable decision (mandatory)

Use an extended version of `bench/habit_crossround_batched.py` to compare planners against the same conditional opponent. The first two deals accumulate history and deal 3 is scored; 4 candidates, 64 worlds and a move-change margin of 0.02 can serve as the development starting point, and the formal budget/precision are sealed before running. The primary comparison is the **public FULL-posterior planner − public ROUND-posterior planner**; the true-z oracle and the fixed 50/50 prior are listed as references, and oracle − prior cannot replace the cross-round value.

- The opponent's true trajectory, the rollouts assuming the two z values, and the likelihood update must use the same g and the same trigger count. The search fork copies the count, and the hypothetical worlds also inherit the opportunities already consumed at the root; the habit cannot be revived at the start of each search.
- Search starts from our first public endgame decision in deal 3, including preparatory actions before the trigger; score all predefined matches, including matches with no trigger, with no anchor, and with zero difference because the two planners are identical. Do not screen the denominator by search disagreement, posterior difference or outcome.
- Formal confirmation disables the old `SKIP_GAP=0.05` approximation (set to 0): close posteriors can still cross the boundary of the best action, so skipped positions cannot be treated as having no value. The sensitivity to candidate/Q precision is settled on the development set and not tuned after looking at the confirmation results.
- Same deals, z, seat swaps, rollout worlds and on-the-spot random numbers are paired; when the choices are the same the trajectory is shared, and after a divergence each side updates its own posterior independently. Bootstrap by original match-seed cluster; decisions within one match or the seat-swapped legs cannot be treated as independent samples.
- **Predefined practical gate (a proposal, not a measured fact):** on an independent confirmation set, the point estimate of the deal-3 team win rate for FULL − ROUND is at least +2pp, with the paired 95% CI lower bound > 0; also report PPO `seat_return`, stratification by z, trigger coverage and search disagreement rate. If the gate is not met or the interval is still wide, 1c is not released. The exact confirmation sample size, seeds and resource cap must be finalized before running, and "the smoke test passed in a few minutes" does not replace statistical confirmation.

A negative result from a finite search only says that this task/planner has not established enough signal; a positive result does not guarantee that PPO can learn it either. So neither 1a nor 1b can be omitted.

## 1c: run the three arms only after the exploitation check and the conditional-task gate pass

| Arm | What it sees |
|---|---|
| ORACLE (1c) | Whole-match public history + the true z; zero-initialized label embedding |
| FULL | Whole-match public history, no label |
| ROUND | Only this deal's events, no label; the encoder and the cache do not keep earlier deals |

At this point the three arms use the **conditional opponent sealed in 1b and passed independent confirmation**, not all-game pass b=4 and not the already-failed pass b=1 / bomb b=2. All start from the same u2623 and Adam state, with the same network/PPO/return/tribute heuristic and a matched opponent distribution. The trained weights of 1a cannot serve as the starting point for just one arm; and the exploitation conclusion of 1a cannot be generalized automatically to the new conditional task.

The original proposal of 2 seeds per arm × 40 million total decisions, saving every 5 million, and 720 paired seed clusters for each final checkpoint is kept as a **candidate budget pending a check of power and resources**, not a guarantee that the sparse task already has 90% power. The development, confirmation, training and final-evaluation seeds do not overlap. The final evaluation is full matches, with the primary comparison FULL − ROUND, reporting match win rate, levels/round and PPO `seat_return`; ORACLE − FULL is the label-exploitation gap in the same context, and ORACLE − ROUND changes the context and the label at the same time, so it cannot be attributed alone. A multiple-comparison rule must be set in advance for the several formal comparisons.

Mechanism diagnostics: the same-model intervention of correct/flipped z for ORACLE; SWAP of earlier-deal history for FULL (current deal unchanged, public boundary matched, with the out-of-distribution limitation marked); the z read-out on independent data; the direction of the action change under SWAP and under z flip. Deal 1 has no cross-round content, so under the same weights/state the two views should agree; the deal-1 performance of independently trained FULL/ROUND can still differ, and equality is not forced.

| Result | Permitted interpretation |
|---|---|
| ORACLE label intervention has no gain | Exploitation on the conditional task is not yet established; check the task value, injection/gradients and optimization, and do not blame history reading |
| ORACLE has a label gain, FULL > ROUND, and SWAP also affects the gain | Cross-round content is exploited in this task; this is not proof that all attention is healthy |
| ORACLE has a label gain, FULL ≈ ROUND | Only then check reading/fusion; a failed read-out does not prove there is no information, and a successful linear probe does not prove that the information is used by the action head |
| The two seeds disagree in direction, or the interval is wide | Undecided; no automatic extension, enlargement or addition of structure arms |

QK norm, history4 or a fusion rework are subsequent separate causal experiments; one cannot declare a unique root cause merely because one gap is closed, and they certainly cannot be merged into the main line.

## Implementation and pre-execution checklist

All of the following are to-dos, and **the current scripts are not a ready implementation of the conditional protocol above**:

1. `train/history_habit.py`, `train/history_config.py`: add an independent conditional-habit specification and a public trigger state; decouple the history view from the oracle label, default off, without changing the meaning of old checkpoints.
2. `bench/habit_identifiability.py`: record the pre-trigger timing/coverage, distinguish the privileged from the public posterior explicitly, and split independently matched training/confirmation data.
3. `bench/habit_crossround_value.py`, `bench/habit_crossround_batched.py`, `bench/batched_rollout.py:SearchRequest`: pass the conditional specification and the consumption state, with the reference and batched rollouts equivalent. The existing `trigger=10` only controls when search starts, and **does not make the opponent tilt only in the endgame**.
4. Regression tests: g=0 restores base exactly; g=1 is consistent with the b=4 tilt; no repeated trigger within a deal, a forced action also consumes the opportunity, a new deal resets while z stays the same; a player with 0 cards does not trigger by mistake; fork/resume keeps the count; no leakage of opponents' private cards; no earlier-deal leakage in the ROUND encoder/cache; zero-initialized policies agree; collection/PPO recomputation agree; scalar/batched reference agree bit for bit. The test source is sealed together with the checkpoint/config SHA.
5. A fresh output directory seals the protocol, source/weights/rules identity, trigger definition, predictor, sample sizes/seeds, sampler, statistical basis and hard budget; mixing in historical single-axis results is rejected. First a small-scale correctness/throughput check, then confirmation under the sealed budget. Existing speed records are not a guarantee that the new conditional task "finishes in a few minutes".

**Current stopping point: the design is revised; the matched-context switch of 1a and the conditional opponent and public posterior of 1b are not yet implemented; there are no new exploitation, identifiability or value results.** The next item is the local implementation and testing above, then screening/confirmation of frozen models within a clear resource cap; formal PPO training is settled separately within the existing authorization for compute, seed count and budget, without re-applying for the three diagnostic exceptions already approved.
