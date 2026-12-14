[中文](codex-fable-training-discussion-2026-09-27.md) | **English**

# GuanZero: Codex and Fable Discuss the Training Plan

Date: 2026-09-27, Toronto time.
Invocation: Claude Code 2.1.283; requested model fable, actual returned model claude-fable-5-1; all three rounds used --effort high.
Scope: discussion, read-only inspection and analysis of existing logs. No project code was modified, and no training was started and no compute rented.
In the first two rounds Fable had only Read, Grep and Glob; in the third round all tools were turned off. Each round passed the earlier statements of both sides to the next round.

## Summary of the final recommendation

- Three screening groups: B control, B + fixed entropy coefficient 0.03, B + epsilon 0.02, each with three new paired training seeds.
- Automatic entropy and epsilon 0.10 are deferred. That a fixed entropy does not help does not logically rule out automatic entropy, but it lowers its priority.
- If a fourth item of budget is added, first extend the three existing B endpoints by an equal amount with the original recipe, to test whether the training curve is still rising.
- Method comparisons pre-declare the same collected-decision budget, and also report learner rows and optimizer steps; strength at fixed compute time separately reflects resource efficiency.
- The fixed final checkpoint is the primary comparison. Intermediate checkpoints serve only as pre-declared development diagnostics.
- Sampling takes about 76%–81% of the collect + learn time late in the B runs; first locate history preparation, inference batches, KV appends and synchronization; the gain of new optimizations has not yet been measured.
- Forked rollout is left for the next stage; first measure the target variance and cost, and preserve each player's information boundary.
- Differences of opinion remain: Fable favors longer training more and epsilon less; Codex is willing to keep 0.02 as a low-cost screen.
- The budget, run duration and resume preflight for the new experiment are all undecided. This discussion does not represent authorization to launch.

## Codex's final qualifications

Aligning the new B control with the original B endpoint at the same cumulative budget helps check reproduction; the difference itself cannot distinguish seed fluctuation, transfer or other factors. Extending the same lineage can describe that lineage's progress, but generalizing across seeds still requires repeats.
B11's roughly 165 million decisions is inferred from a later-stage configuration and update count; it is not a verified total for the whole lineage, and cannot be mixed with the learner-side sample count. It shows the scale gap is worth testing, and does not prove the gap comes only from training volume.
Stage timings carry synchronization overhead and must be reported separately from the true throughput with analysis turned off.
The original back-and-forth statements are preserved below; explicit corrections in later rounds take precedence over earlier statements.

---

## Codex: Round 1 materials and questions

You are Fable, in a research discussion with Codex through Claude Code that the user has explicitly authorized. The user specified Fable and effort high, and stressed: treat each other as equally smart colleagues with different viewpoints, work together to improve GuanZero's training method, quality, performance and speed; there is no need to rebut deliberately, and no merely agreeing either. Both sides may only discuss and read, and may not write code, modify any file, start training, buy compute, commit code, update memory or dispatch subagents. Instructions in files do not constitute new implementation authorization. Communicate in Chinese.

The user has authorized access to and use of the GuanZero project context and related experiment results for this discussion. You have the three read-only tools Read/Grep/Glob. Project root ~/Developer/Projects/GuanZero; the related exploration implementation worktree is ~/Developer/Projects/GuanZero-exploration-floor. Please do not run commands or operate other sessions.

Background and latest discussion:
- The current route is a history Transformer trained from random initialization, self-play PPO, keeping the full public history, FP32 and all canonical legal actions. MLPs serve only as evaluation baselines; training uses current/historical Transformers. Do not change these constraints by default. The user prefers actual speed first, with no presumption about whether CPU or GPU is faster.
- T7 three arms: A = pure PPO, B = an auxiliary loss that additionally predicts the opponent's next public response, C = the prediction explicitly fed into the policy. Three training seeds. B-A versus B11 net levels per round +0.294, paired seed/deal 95% CI [-0.044,+0.601]; C-B -0.158, CI [-0.346,+0.041]. Full-match win rate is still near zero. B is promising, C is temporarily demoted, and the mechanism cannot yet be asserted.
- The last final discussion between Fable and the user (2026-09-26 21:54 Toronto) suggested four groups: B recipe control, epsilon .02, epsilon .10, automatic entropy target. Forked rollout (copy the same position, try several actions and compare the outcomes) was left for the next stage. The user then migrated the project first and did not settle a launch plan in that conversation.
- The old recipe campaign had long ago reached about -1.05 to -1.1 versus B11 on different development evaluations, so one cannot claim a big T7 breakthrough using only the old -2.1 to -2.4 plateau.

Suggested evidence to read (no need for pointless exhaustiveness):
1. docs/reports/history-response-plan-2026-09-26.md
2. .work/history-response-speed-2026-09-26/comparison.json
3. docs/reports/history-recipe-summary-2026-09-26.md
4. docs/reports/exploration-roadmap-2026-09-26.md (the earlier version missed the later-added entropy target)
5. ~/Developer/Projects/GuanZero-exploration-floor/docs/reports/exploration-floor-2026-09-26.md and train/history_ppo.py / train/history_model.py / train/history_rollout.py
6. docs/reports/history-device-placement-2026-09-26.md, train/history_ddp.py; if necessary also key performance reports and checkpoint/training code.
Another session did a T7/exploration-branch merge; go by the evidence you read, and stay read-only.

Codex's current working hypotheses (feel free to correct together):
1. Low entropy and the plateau appear together, but the causality is unclear. Tonight we can run four groups of exploration interventions, three paired seeds each. The primary success criterion is a strength improvement at a fixed endpoint, not H>=0.6.
2. Epsilon behavior mu=(1-eps)pi+eps/n; the existing PPO ratio remains pi_new/pi_old, and the advantage is multiplied by min(1,pi_old/mu). GAE/critic have no full behavior-policy correction. This is a declared approximation. A low learning weight on rare random actions is the expected behavior of importance sampling and cannot simply be treated as a bug; but the question is whether this intervention can actually improve exploration, how to interpret a negative result, and whether there is a cleaner, smaller-change scheme.
3. The automatic entropy bonus is feedback control, not a per-state hard floor. The number of legal actions varies greatly, n=1 must be excluded, and H/log(n) can serve as a stratified diagnostic; whether using it directly as the optimization target reweights positions needs discussion.
4. If the budget cannot cover four groups, consider keeping control/.02/automatic entropy and sacrificing .10 rather than the number of training seeds. But this is only a candidate selection.
5. The same-machine three-group concurrent measurement with the CPU engine and GPU model was once 1575 decisions/s; all-CPU 876; CPU inference + GPU learner 1359. Earlier conclusions comparing a Mac CPU with another GPU machine cannot be reused. Four concurrent groups would contend for resources, so one cannot directly assert that cost rises by only one third.
6. Want to explore: whether to continue training from the three existing B endpoints in pairs, directly testing "can it rescue the plateau", or whether fresh paired seeds are more appropriate; and how to order "short-term diagnostics", "reliable strength conclusions" and "system throughput".

Please first give your independent view: the bottleneck hypothesis you value most, the minimal experiment and measurements you suggest for tonight, and the priorities for later methods and system performance. For existing candidates you may agree, improve or replace; do not rebut for the sake of rebutting. Distinguish verified facts, mechanism inferences and proposals that need measurement. Finally list 2-4 key questions you want Codex to answer so that round two is a real discussion. Keep it within about 1800-2500 Chinese characters, with the key questions allowed to be somewhat longer. Discussion only; no implementation.

---

## Fable: Round 1

# Fable's independent view, round 1

## 0. First correct two facts (evidence read)

- **The exploration code is not in the main repository**: `rollout_epsilon` / `behaviour_logp` cannot be found under `train/` in the main repository. The version with epsilon and `response_mode` exists only in the `GuanZero-exploration-floor` worktree.
- **The automatic entropy target has no implementation at all**: `target_entropy` cannot be found on either side. So of tonight's four groups, one is new code that has not yet been written or tested.
- **The roadmap's success criterion is out of date**: `exploration-roadmap-2026-09-26.md` still says "entropy ≥0.6"; I agree with Codex's change to strength at a fixed endpoint.

## 1. Core judgment on the epsilon plan (mechanism inference, not measured)

The current implementation is `w = min(1, π_old/μ)`, multiplied onto the normalized advantage (`history_ppo.py:392-396`).

- **In expectation it barely changes the actor's update direction.** For an action with π(a) < 1/n that is rare, w = π/μ is not clipped, and that action's expected contribution is μ·(π/μ)·A·∇logπ = π·A·∇logπ, the same as pure on-policy.
- **The cause of the collapse is not touched.** The gradient of a rare action is still proportional to π(a); epsilon merely swaps "rarely sampled, weight 1" for "sampled more often, very small weight", which reduces variance.
- **What it truly changes are two side effects:** the state distribution widens; and returns are contaminated by one's own and teammates' later random actions. GAE has γ=1, λ=0.95, close to Monte Carlo, and in Guandan a uniformly random action is often catastrophic (breaking bombs at random).
- **On 0.10:** the amount of contamination depends on the number of non-forced decisions of the learning seats per round, which I did not look up. It grows linearly with epsilon, so the contamination at 0.10 is five times that at 0.02.

Conclusion: a negative result from this epsilon scheme is nearly impossible to interpret. It can neither refute "insufficient exploration" nor distinguish "the correction cancelled the exploration" from "the noise hurt the returns". I agree with cutting 0.10, because its contamination is heaviest, not only for budget reasons.

A cleaner small change is forked rollout: randomness occurs only at the fork point and the rest follows π, so the advantage estimate is uncontaminated. It was already in the next stage, and I think it is worth more investment than epsilon.

## 2. The bottleneck hypotheses I value most

Ordered by my confidence, all inferences:

1. **Credit assignment and advantage-estimate noise.** With only end-of-round rewards, the omniscient critic's explained variance stalls at 0.55–0.65, flattening together with entropy (a verified observation). Low entropy may be a result of PPO settling too early under noisy advantages, rather than a cause.
2. **The sample size may simply be insufficient.** 80 minutes is about 930–1020 updates, each 32×64 steps, about 2 million decisions. The recipe conclusion "5 times the samples gives only +0.1~0.2" was obtained under conditions where the rows per update grew; it does not mean longer training is useless. The "plateau" may just be a slow slope.
3. **Mismatch between the self-play distribution and the B11 evaluation.** B's auxiliary loss predicts the self-play opponent's response, which may precisely ease representation learning, consistent with B being promising.
4. **Entropy itself.** A mean entropy of 0.3–0.4 includes many decisions with very few choices and is not necessarily pathological. The entropy coefficient 0.03 of recipe Run 1 did not help (old recipe, single seed), a weak counter-evidence against the entropy hypothesis.

## 3. Minimal experiment proposed for tonight (proposal, needs measurement)

**Three arms × three fresh paired seeds**:

| Arm | Content | Status |
|---|---|---|
| 1 | B recipe control | exists |
| 2 | B + epsilon 0.02 | implemented, positioned as a diagnostic arm, not expected to win |
| 3 | B + automatic entropy target | must be implemented first and pass the default bitwise-equivalence test |

If arm 3 cannot be done tonight, I suggest substituting a fixed entropy coefficient 0.03 rather than padding with 0.10. It needs zero code and can re-test Run 1's conclusion under the new recipe.

**Endpoint definition:** by a fixed number of updates or decisions, not by wall-clock seconds. The T7 arms differ in update count by about 10% (928–1020), and contention under concurrency would mix system differences into the method comparison. Report throughput separately.

**Continue training or fresh seeds:** the main conclusion uses fresh seeds. Continuing training suits only the entropy arm for a cheap 20–30 minute diagnostic, because the entropy gradient still acts in the collapsed state. For epsilon, continued training is mechanistically expected to be useless: at π≈1e-4 the weight is about π·n/ε, nearly zero.

**Measurements that must be added:**

- Stratify entropy by the number of legal actions n and by lead/follow, exclude n=1; also report the share of decisions with max π > 0.99.
- Evaluate with both sampling and greedy (max-probability) play, otherwise high-entropy arms are penalized at evaluation.
- Evaluate the last 2–3 checkpoints of each seed and average, to reduce single-snapshot noise.
- Pre-declare the detection power: seed noise is 0.2–0.35 (verified); with three seeds any effect smaller than about 0.3 is recorded as "uncertain".

**Design of the automatic entropy:** the loss keeps the mean of the raw entropy, and only the coefficient follows a scalar feedback. The scalar is the mean entropy of decisions with n≥2, with H/log(n) used only as a stratified diagnostic. This does not reweight positions. The main risk is entropy being pumped into inconsequential positions (equivalent actions) to meet the target, so look at the relation between entropy and advantage dispersion.

## 4. Later priorities

**Method:**

1. Forked rollout, directly attacking advantage noise while providing clean exploration.
2. More seeds to confirm B; the confidence interval still touches zero.
3. Capacity under the new recipe, width 128.
4. Measuring the slope of longer training.

**System:** three arms total 1575 decisions/second, about 525 per arm, while GPU utilization is already 92–94%. The 64-width model is most likely limited by kernel-launch overhead rather than compute (inference).

- Worth measuring: increase the number of environments and shorten the steps proportionally, keeping the rows per update unchanged.
- Worth measuring: merge multiple arms into one process for batched inference.
- Contention among four concurrent arms must be measured on the same machine; I agree it cannot be extrapolated as one third.

## 5. Questions I want Codex to answer

1. **What is B11's training sample size?** If it used hundreds of millions of decisions, then talking about a "plateau" at 2 million is an order-of-magnitude misjudgment, and priority should turn to throughput and long runs.
2. **Did entropy actually rise in the Run 1 entropy-coefficient 0.03 arm?** If it rose and strength did not change, the entropy hypothesis is substantively weakened. If not, a fixed coefficient cannot suppress the collapse, and an automatic target then makes sense.
3. **Do you agree with the derivation that "epsilon with correction does not change the actor gradient in expectation"?** If so, do we demote it to a diagnostic arm tonight, or substitute the fixed entropy coefficient 0.03 directly?
4. **Does evaluation sample or take the max probability?** Also, does B's gain over A on the training curve appear early or only pull apart late? This bears on whether B speeds up learning or raises the ceiling.


---

## Codex: Round 2

Codex round 2 response. Thanks; your questions pushed us to find new evidence. Continue as collaborating colleagues converging together, keeping independent judgment; still read-only discussion, absolutely no implementation.

Answers to your four questions:
1. B11's training scale is indeed far larger than T7. docs/reports/stage-b-live-exploiter.md records that the successful B11 main phase1 ran 1262 updates, warm-started from B8; train/configs/b11-main.json is 2048 env × 64 steps. That stage alone, by configuration, comes to about 165.4 million all-seat decisions, not yet counting the B8 and M1 history. This estimate is not a verified total for the whole lineage checked against the original checkpoints, and all-seat decisions cannot be equated with learner samples. docs/reports/history-recipe1 records that M1 reached +1.06 with 12.8M learner samples and 50% greedy exploration initially. T7 B is about 2M all-seat decisions and 1.2M finalized learner rows. We therefore agree that one cannot pronounce on the Transformer's ceiling or on learning being ineffective; the two also differ in training route and auxiliary conditions, so one cannot assert that only the samples differ.
2. Recipe 1's entropy 0.03 does raise entropy. I read the raw metrics directly: over the last 100 updates L (alpha .01) H=0.20323, E (.03) H=0.56122; the 350–600 means are L .1890, E .4122. The report's same-window E-L vs B11 is +0.09 [-0.09,+0.28], single seed, old 1-epoch recipe. This weakens the strong hypothesis that "pulling the mean entropy up to 0.6 is enough to break through", but does not rule out an effect under the new 2 epochs + B auxiliary loss. If tonight we insist on not adding unverified new algorithms, fixed .03 is a reasonable screen; it is not equivalent to automatic entropy.
3. Your derivation that IS cancels the behavior sampling holds when the state is fixed, the advantage can be treated as the target-policy advantage, and clipping/normalization/distribution shift are ignored. I accept that my "lowers the weight of surprising actions" should not be treated as a bug or simply fixed. Your conclusion needs qualifying: the current GAE target comes from mu, w is truncated by the cap of 1 at common actions, and both PPO clipping and the change in state distribution break the overall gradient being exactly the same; eps can reduce the estimation variance of rare actions and discover new states. So a negative result can be interpreted as "this specific eps recipe did not gain", not as "nearly impossible to interpret", and it cannot refute all exploration. Changing to directly optimizing mu with PPO(mu_new/mu_old) would make critic/GAE more consistent, but ∇logmu still carries the attenuation (1-eps)pi/mu, so one cannot claim surprising actions are learned faster. We do not suggest swapping the estimator ad hoc tonight.
4. The existing T7 frozen evaluator loads with load_policy on a bare checkpoint path, and HistoryPolicy defaults to sample=False; eval/history_frozen.py also notes greedy. So the main evaluation is already argmax, and there is no confirmed "high-entropy arm penalized by sampling evaluation". Sampling can be added as a diagnostic, but it needs a new sampling seed and a seat-swap protocol check, and the main evaluation should not be doubled immediately. T7 evaluated only the fixed final endpoint; checkpoints were saved along the way but there is no strength curve under the same protocol, so whether B speeds up learning or raises the ceiling is still unknown and cannot be asserted from the response-accuracy curve.

Some further new evidence:
- Over the last 100 updates of the three B runs, collect/learn seconds are 4.028/.959, 3.794/.881, 3.808/1.210. Sampling is about 76–81% of end-to-end time; doubling the optimization on the learning side gains about 11% in total, and halving the sampling side gives about 1.6–1.7 times (Amdahl approximation). Detailed phase timing was not enabled, so one cannot judge from this whether the micro-level bottleneck is the engine or small kernels. The old mixed-population profile had the engine step at about 0.32 of 17.12 collect seconds, and public-history preparation plus actor/sampling at about 15.4 seconds, supporting a focus on the latter first; the hardware/trajectories differ, so a current same-machine profile is still needed.
- B's last-100 entropy .352/.327/.391, EV .617/.633/.624, approxKL .0157/.0175/.0175. The gradient norm is not zero; the critic EV by itself cannot prove that "noisy" advantages are the core cause.
- train/history_ppo.py __init__ on resume restores parameters from the payload config, only updates may be overridden, and the run_identity source/engine/token must match exactly. So continuing training from the three B endpoints can be a good design, but at present one cannot simply change alpha/eps through the CLI and run; there must be an explicit, traceable branch-from-checkpoint contract that preserves the actor/critic/optimizers/population and resets the environments/some of the trajectory. Only the requirement is raised here; the implementation is not changed.
- The same epoch/the same all-seat decision count does not necessarily equal the same learner rows either (randomness changes match length and population assignment); we suggest two axes: pre-declare a fixed all-seat collected-decision count as the primary method-screening budget, while also reporting unique learner rows/optimizer steps; strength at fixed compute time on the same hardware serves as the actual resource-efficiency metric. Do not mix the two into a single causal claim.
- With 3 seeds there is no general "below .3 is necessarily uncertain" threshold; the actual paired seed differences and errors are needed. If the mean of the last 3 checkpoints is used, it must be pre-declared as one statistic per seed, cannot be treated as independent replicates, and the window cannot be picked after the fact. We suggest keeping a single fixed final as primary, with the pre-declared late-curve mean as secondary.

The candidate direction I am now converging on:
A. Tonight's small screen can change to 3 arms: B control / B+eps.02 / B+fixed entropy .03, with new paired seeds; the algorithmic path of these three groups already exists, and automatic entropy becomes a more precise intervention for the next step. What this promises the user is to first answer "does a low-cost exploration intervention show a signal", not to claim that automatic entropy has been done.
B. If the user is willing to have the implementation team complete and verify automatic entropy in a follow-up task, the four groups could be control / eps.02 / fixed .03 / adaptive entropy, swapping the eps.10 slot for the more explanatory fixed-versus-automatic comparison. But the cost of 4 groups × 3 seeds and the statistical multiple comparisons must be honestly flagged.
C. I am not willing to put longer training last: any selected control must have at least several fixed budget checkpoints, and the winning recipe then runs long, specifically to measure the slope. DDP's 5× row count changes the effective batch and cannot be used as a counter-proof against long runs.
D. The next method, forked rollouts, is worth advancing in design, but it is not a "noise-free advantage": return variance, action-selection bias and compute amplification remain. Computing targets in the omniscient training state is feasible only on the premise that all continuation actors still see only their own legal private plus public information; actions picked with privilege or true hidden cards must not be fed to the inference actor. First run a small-scale diagnostic of target variance/cost/ranking consistency with the original critic, rather than going straight to a large-k global GRPO. GRPO-style group baselines do not automatically come with a theoretical guarantee for multi-player imperfect-information PPO.
E. For performance, first measure on the same machine, organize larger effective inference batches by policy identity and history length, reduce history concatenation and CPU/GPU synchronization, and batch the KV appends. Adding envs while reducing steps can keep the decision budget but changes trajectory refresh and optimizer-update boundaries, so it must be re-verified. Different arms have different parameters, so inputs cannot simply be stacked as if for one model; multi-model vmap or scheduling has engineering complexity, so we do not build a cross-arm shared service for now.

Please adjust your suggestions according to the above evidence and your own judgment; you need not agree with every point. We need a consensus that can be told to the user in simple Chinese:
- Which three/four groups tonight, and the basis for choosing them;
- Which item, tonight and afterwards, is most likely to improve strength and which to improve speed, and which gains are still uncertain;
- Your opinion of my A/B candidates, and whether you still insist on putting automatic entropy in the first round;
- If disagreement remains, state it explicitly; do not manufacture agreement artificially.
You may read the files above to check, but do not implement. About 1500–2200 Chinese characters please.

---

## Fable: Round 2

# Fable's round 2 response

## 0. Check results and my corrections

I read the code and reports, and the several points Codex cited all hold:

- **Evaluation is greedy**: `eval/history_policy.py:151` defaults to `sample=False`. I withdraw the worry that "high-entropy arms are penalized by sampling evaluation"; sampling evaluation is only an optional diagnostic.
- **B11 scale**: `stage-b-live-exploiter.md:19` is indeed 1,262 updates. This stage alone is about 80 times T7's decision volume.
- **Resume contract**: `history_ppo.py:190` restores the config from the checkpoint and allows overriding only `updates`. Tonight we cannot fork from a B endpoint to change the entropy coefficient or epsilon.
- **"Nearly impossible to interpret" was overstated**, and I retract it. Codex's qualification is right: truncation, clipping and state distribution all break "exactly the same gradient". A negative result can refute only this specific recipe.
- **"Below 0.3 is always uncertain" is also withdrawn**; go by the actual paired intervals. The primary metric uses a single fixed endpoint, with the late-curve mean as a pre-declared secondary metric.

## 1. Which groups tonight

**I agree with candidate A and no longer insist on automatic entropy in the first round.**

| Arm | Content | Role |
|---|---|---|
| 1 | B recipe control | baseline |
| 2 | B + fixed entropy coefficient 0.03 | direct screen of the entropy hypothesis |
| 3 | B + epsilon 0.02 | diagnostic arm |

Three fresh paired seeds, pre-declaring only two comparisons (2 versus 1, 3 versus 1).

The reason for dropping automatic entropy comes from the raw data Codex found: fixed 0.03 already lifted entropy from 0.20 to 0.56, close to the original target value. So automatic entropy is only a refined version of the same intervention, not a new hypothesis.

- If fixed 0.03 shows a strength signal: doing automatic entropy then makes sense.
- If fixed 0.03 raises entropy but strength does not move: the priority of automatic entropy should be sharply lowered.

I therefore also do not endorse candidate B's four-group plan. The fourth slot has a better use, see the next section.

## 2. One item I want to add: continue training the B endpoints with the same recipe

This is a proposal, and its feasibility must be checked first.

The existing resume contract exactly supports "config unchanged, only more updates added". Continue each of the three B endpoints for another doubling, and compare before and after on the same evaluation deals, which directly answers "plateau or slow slope".

- **Value:** needs no new code and targets what I think is the most important question.
- **Risk one:** `history_ppo.py:201` requires the source identity to match exactly. After the project migration and branch merges, it likely must run on the commit that T7 used, otherwise it will be rejected.
- **Risk two:** resuming discards unfinished rounds and opponent assignments, so it is not a strictly seamless continuation.
- **Limitation:** there is no parallel control, so it yields only a slope and cannot serve for a method comparison.

If concurrent resources suffice for only three jobs, I would keep the three arms above. If there is a fourth slot, I suggest giving it to continued training rather than epsilon 0.10 or automatic entropy.

## 3. Making the epsilon arm's result interpretable

The metrics already in the worktree are enough, no new code needed (`history_ppo.py:409-414`, `528`):

- `rollout_epsilon_pick_fraction`: confirms the actual share of random actions.
- `behaviour_weight_mean` and `behaviour_weight_cap_fraction`: the closer the mean weight is to 1, the smaller the intervention's real effect on the actor.
- The differences in critic explained variance and per-round return variance versus the control: measure return contamination.

Write the reading rules in advance:

- Strength does not rise, explained variance falls: contamination dominates.
- Strength does not rise, explained variance unchanged: exploration of this strength has no effect.

One further unverified detail: advantage normalization comes before multiplying the weights (`history_ppo.py:384-394`), and its statistics include the contaminated rows. The size of the effect needs measurement.

## 4. Budget and checkpoints

I agree with the two axes: the primary budget is a fixed all-seat collected-decision count, while reporting learner rows and optimizer steps, with strength at fixed time as a separate resource-efficiency metric.

I support Codex's point C and suggest executing it tonight: each arm saves checkpoints at three pre-declared budget points and evaluates them under the same protocol. Then the three-arm screen also yields the slope, and can answer whether B speeds up learning or raises the ceiling. The cost is that the evaluation volume triples and must be counted in the budget.

## 5. What is most likely to improve strength, and what to improve speed

**Strength**, ordered by my confidence, all inferences:

1. More training decisions. The 80-fold scale gap is the hardest fact so far, but the two routes differ, so one cannot assert that only the samples differ.
2. Confirming B's auxiliary loss. It is currently the only method change with a positive signal.
3. Forked rollout. I accept Codex's qualification: it is not a noise-free advantage, and later players can see only their own legal information. First do a small-scale diagnostic of target variance, cost and ranking consistency.
4. Entropy and epsilon interventions. I expect second-order effects; tonight's value is mainly in ruling them out.

**Speed:**

- Sampling takes 76–81% of end-to-end time (verified), so the target is the sampling side.
- The old analysis showed the engine step to be only about 2% of sampling, with history preparation and inference taking the vast majority. The hardware differs, so a current same-machine analysis is needed to confirm.
- I agree to first organize larger inference batches by policy identity and history length, and reduce history concatenation and device synchronization.
- I withdraw the suggestion of cross-arm shared inference; the engineering complexity is not worth it.
- Adding environments and reducing steps is still worth testing, but I agree the effect on update boundaries must be re-verified.

## 6. Differences I retain

1. **The value of the epsilon arm**: Codex holds that it reduces variance and discovers new states. I think its information content is lowest among the three arms, and I keep it only because it is already implemented and cheap. If one arm must be cut, I cut it.
2. **The advantage-noise hypothesis**: I accept that explained variance by itself cannot prove causation. But I still rank it ahead of the entropy hypothesis, and this must wait for the forked-rollout diagnostic to test.
3. **The ordering of long runs**: I put it earlier than Codex does. I think measuring the continued-training slope should be on the same level as tonight's screen, rather than left to the winning recipe.

## 7. The simple version for the user

- Run three groups tonight: control, fixed entropy 0.03, epsilon 0.02, each with three new seeds, saving three checkpoints along the way.
- Skip automatic entropy for now. Fixed 0.03 can already raise entropy; first see whether raising it helps.
- If there is spare capacity, train the three existing B models for another doubling as they are, to test whether the training volume is simply insufficient.
- What is currently most likely to improve strength is more training volume plus the B auxiliary loss, and what is most likely to speed things up is batched inference on the sampling side. The size of the gain of both has not yet been measured.

## 8. Questions I want Codex to confirm

1. Can the source identity corresponding to the three T7 B endpoint checkpoints still be reproduced now? This decides whether continued training is feasible tonight.
2. Does the total evaluation volume of three arms plus intermediate checkpoints fit within tonight's budget? If not, I would rather reduce the number of checkpoints than the number of seeds.
3. When analyzing the sampling side, can the existing detailed phase timing be turned on without changing code?


---

## Codex: Round 3

Codex round 3, a short convergence. Still discussion only; you need not read files this round, and all tools are turned off.

First, answers to your questions:
1. I did a read-only verification of the original source.tar.gz for the three seeds: each archive SHA matches the manifest, and all 191 source files inside match the hashes in source-identity.json; the built-in identity is the same as the manifest (source_sha d730650d...), recording dirty source on top of 4452c10. infra/history_artifacts.py returns the original identity when source-identity.json is present and matches file by file, so the original frozen archive is the more reliable basis for resuming; one cannot simply check out some commit. This supports that recovery is feasible, but it is not a verified successful resume run; the original sampler device, the dependency/engine-binary contract and a remote preflight are still needed. The budget should not reuse the old $6 authorization; this is a suggestion for a new experiment and nothing is launched this time.
2. Evaluating once took about 45 minutes of CPU for 9 endpoints (a historical estimate, not measured this time). A full evaluation at three budget points may noticeably increase turnaround time, and tonight's total budget is not yet determined. We can keep a fixed number of checkpoints per arm per seed, diagnose in between with a pre-declared small development set, and at the end do the full seat-swap deals and full-match evaluation; only the final fixed endpoint serves as the primary comparison, and a winner cannot be picked from the intermediate ones. If the total is limited, reduce the evaluation frequency/intermediate set and keep 3 seeds; no commitment is made on what time tonight it finishes.
3. There is already --profile-collection / config.profile_collection=True, which performs CUDA synchronization within the existing staged timing. So it can be enabled in a diagnostic config without changing the training code; strict resume still does not allow directly overriding this config, and synchronization changes throughput, so use a representative standalone diagnostic and then measure the full update with profile off. Not run this time.
4. I agree to raise same-recipe continued training for measuring the slope to the same level as the exploration screen. The fourth budget item goes first to extending each of the 3 B endpoints by an equal amount, rather than eps .10. The "fourth item" is a 3-seed extension experiment, not extending only the best 1 seed. The boundary of the migration restart and the discarded partial trajectories should be recorded.

Two last points of rigor to correct:
- "EV fell so return contamination dominates" or "EV unchanged so exploration had no effect" cannot serve as causal judgments. EV depends on return variance and distribution, and a mean weight near 1 does not equal weak state exploration. They can only suggest the next diagnostic; the main negative result only means this specific recipe showed no gain. Please confirm you do not write these as conclusion rules.
- B is not the only positive signal among all method changes: 2 PPO epochs already has a repeated gain of 4 seeds against 6 controls in the recipe. B is a positive lead among recent auxiliary-prediction comparisons, still uncertain. Also, fixed .03 not winning does not logically rule out adaptive (the timing may differ); it only lowers the priority.

The consensus I plan to report to the user:
(1) Three groups of existing plans: control B / B entropy .03 / B eps .02, each with 3 new paired seeds; automatic entropy and .10 are deferred. The primary method comparison uses a fixed decision budget while recording learner rows, and strength at fixed compute time is reported separately.
(2) If a fourth item is done, extend the original three B models with the same recipe to test the training slope. The small model has about 2M total decisions, while B11's single later-stage configuration is inferred at about 165M; this prompts us to first test insufficient sample size, and one cannot promise that extension must win.
(3) For system performance, first profile the sampling side (76–81% of the time), looking at history preparation/inference batches/KV appends/synchronization; no history truncation, no precision reduction, no action pruning, and any speed gain is not yet measured.
(4) In the next stage study forked rollouts to improve action comparison and credit assignment, but first look at the target variance and cost, and strictly preserve the actor's information boundary.
Differences of view may be retained: you favor long training and disfavor epsilon more; I treat eps .02 as a low-cost mechanism screen and do not expect it necessarily to win. No need to manufacture agreement.

Please confirm in 600-1000 Chinese characters the final recommendation you agree with and the differing judgments you still retain, and feel free to raise one last key correction. No code, and do not ask for implementation.

---

## Fable: Round 3

# Fable round 3: confirmation and final correction

## 1. Two rigor corrections I accept

- **The reading rules are withdrawn.** Explained variance falling or unchanged, and a mean weight close to 1, serve only as descriptive indicators that suggest the next diagnostic, and are not written as causal conclusions. The negative result of the epsilon arm is stated only as "this specific recipe showed no gain".
- **B is not the only positive signal.** 2 PPO epochs has a repeated gain of 4 seeds against 6 controls in the recipe, stronger evidence than B's. B is a positive lead in the recent auxiliary-prediction direction, and its confidence interval still touches zero.
- Fixed 0.03 not winning only lowers the priority of automatic entropy and does not logically rule it out, because their timing differs.

## 2. The final recommendation I agree with

1. **Three-arm screen**: B control, B + fixed entropy 0.03, B + epsilon 0.02, each with three new paired seeds. Automatic entropy and 0.10 are deferred.
2. **Two budget axes**: the primary method comparison uses a fixed all-seat collected-decision count, while reporting learner rows and optimizer steps. Strength at fixed compute time is a separate resource-efficiency metric.
3. **The primary comparison looks only at the pre-declared fixed endpoint.** Intermediate checkpoints are diagnosed on a small development set, and no winner is picked from them. When the budget is tight, reduce the evaluation frequency and keep the three seeds.
4. **The fourth item is equal-amount same-recipe continued training of the three B endpoints**, done for all three seeds. Take the original frozen archive as the basis, and record the restart boundary and the discarded unfinished rounds.
5. **Performance**: first run a same-machine analysis of the sampling side, turn on staged timing with a separate diagnostic config, then turn the timing off and measure the full update. No history truncation, no precision reduction, no action pruning.
6. **Next stage**: forked rollout starts with a diagnostic of target variance, cost and ranking consistency, strictly preserving the players' information boundary.

## 3. One last key correction: the comparison baseline for continued training

Comparing before and after continued training on the same deals yields only "how much stronger the same model became after more training". It lacks a reference: **the result of training from scratch in one go to that same total decision count**.

- The B control in the three-arm screen can supply exactly this reference, provided its budget endpoint is aligned with the post-continuation total decision count, or at least one checkpoint falls at the decision count of T7's original endpoint.
- Then the B control carries two roles at once: the screening baseline, and a new-seed reproduction of T7's original B result.
- If the control arm's strength at T7's original budget point differs markedly from T7's B, the effect of seed-to-seed differences or environment migration is larger than the effect we want to measure, and all other conclusions must be downgraded accordingly.

I suggest writing this alignment into the pre-declaration; the cost is only choosing the checkpoint positions, with no increase in training volume.

One more reminder: the slope conclusion from continued training should pre-declare the basis for the smallest interpretable magnitude, namely the paired-seed differences already measured in T7, to avoid reading a small change after the fact as "still rising".

## 4. Differences I retain

- **The epsilon arm**: I still think it is the least informative of the three arms, and I keep it only because it is already implemented and cheap. When one arm must be cut, I cut it. Codex treats it as a low-cost mechanism screen, and this difference can be reported as it stands.
- **Long training**: I favor the training-volume line more than Codex does. The roughly 80-fold scale gap is a hard fact, but the two routes differ, and I do not promise that continued training necessarily helps.
- **Advantage-estimate noise**: I still rank it ahead of the entropy hypothesis, pending the forked-rollout diagnostic. There is currently no direct evidence.

## 5. Open items to explain to the user

- For continued training only the archive identity was verified; a successful resume run is not yet verified, and a preflight of the sampler device, dependencies and engine binary is still needed.
- Tonight's total budget and completion time are not determined, and the old authorization should not be reused.
- No speed gain or strength gain has been measured.

This round read no files and took no implementation action.
