[中文](history-utilization-investigation-summary-2026-10-17.md) | **English**

# GuanZero Cross-Deal History Utilization Investigation: Full Report on QK-norm, Fusion Mechanisms and Training History

Date: 2026-10-17. Covers the experiments and evidence gathering of 2026-10-16 to 17 in this conversation, plus the historical records re-examined to explain the results.

Purpose: for GPT 6 Astra Pro or other research reviewers to understand the problem, re-check the evidence and judge follow-up experiments. This document is self-contained on the main configurations, results and limits; the original itemized reports, scripts and local artifacts are listed at the end. It is a synthesis report, not a new experimental result or a training authorization.

Follow-up interpretation correction and new evidence of 2026-10-17: see the [local decision value CPU screen](history-decision-value-2026-10-17.en.md). The "value" measured in this document is limited to predictive information; the drop of the fixed linear readout across layers cannot locate harmful information loss or confirm the root cause in the fusion structure. A fixed-mean history4 can be absorbed into out_proj and does not enlarge the policy's expressible set. The subsequent 2,880 scored deal branches did not establish a decision problem with positive gain, so it does not yet enter a PPO adaptation comparison; this small-sample negative result must not be read as saying that identity is universally worthless. The original investigation record and the judgments of the time are kept below.

## 1. What can be concluded now

**Public cross-deal history carries a small amount of predictable information; this information can also be read out of the encoder and history-reader vectors of the two current model endpoints, but history content has only a weak influence on the final play, and it has not been reliably shown to raise full-match win rate.**

These results support the following layered judgments:

1. **It is not that "history never entered training".** The owning source, the 11 checkpoint configurations and a real PPO batch all support that the full-match public history enters the learning path.
2. **It is not that "play returns never reach the history".** A backward-only check gives nonzero PPO gradients on old-deal tokens, and zero gradients on future tokens.
3. **It is not that "the history encoder remembers nothing useful".** Both the frozen encoding and the actual reader can help predict independent same-card public-play problems.
4. **The later fusion and use stage is more suspect.** After the current query is added, and after normalization and subsequent layers, the fixed linear readout makes clearly weaker use of these cues. The query here contains the current player's own hand and situation information, and is not simply a "hand tensor".
5. **It cannot be concluded that the LayerNorm implementation is wrong or that model capacity is insufficient.** With the query held fixed, the original LayerNorm still lets the cues be read out; the geometric energy of most history perturbations is also not erased. The existing offline comparisons are not enough to distinguish weights that have not adapted, representation/optimization bias, insufficient training opportunity, and a capacity ceiling.
6. **The fault period did cause extra degradation, but weak history use predates the fault.** The whole process cannot be summarized as "the old architecture was broken and is now fixed".
7. **norm16 is a candidate that passed short-run numerical stability checks, not a verified effective fix.** It increases the size of Q/K directional updates, but does not automatically improve history sensitivity or cross-deal benefit.

Throughout, four things must be kept apart: **history has information, the representation retains information, the policy reacts to changes in content, and this reaction can win more.** This work has fairly clear local evidence for the first two, finds a weak reaction for the third, and the fourth remains uncertain.

## 2. Research starting point, models and authorization scope

### 2.1 Why QK-norm led to the investigation of history use

The main line earlier showed a masked efficient-SDPA backward anomaly; with identical inputs the CUDA path could produce extremely large V gradients while the math SDPA path was normal. The existing fault investigation also found that in the old model the private attention scores were extremely large, attention was nearly one-hot, query directions were highly aligned, and some Q/K mathematical gradients were zero.

This involves two related problems that must not be conflated:

- **Operator correctness:** whether backward is computed wrongly. The math fallback is the engineering remedy verified earlier.
- **Representation and learning:** even if backward is correct, whether extreme saturation and collinear directions make history reading hard to learn, so that content is present but not used.

The original checklist proposed artifact verification, mechanism probes, full-match ablation, external evaluation, opponent identification and CUDA kernel mechanism tasks. This work, under the user's step-by-step authorization, first did existing artifacts and offline diagnostics; in the middle one limited full PPO A/B was separately approved, and then it returned to frozen evaluation and offline evidence gathering. **The whole conversation must not be described as "never trained"; nor may the early short-run training authorization be extended into a later long-run authorization.**

The specific error mechanism of the internal CUDA probability/LSE reconstruction is still not proved by kernel-level evidence in this round. A CPU/FP64 attention recomputation can reveal saturation, but is not a bit-for-bit replay of the historical CUDA kernel.

### 2.2 The three-arm 500M and the later two endpoints are two different sets of names

"500M" means about 500 million new training decisions added from the common u86800 starting point, **not a model with 500 million parameters**. The matched save points of the three arms are all u94488, with 503,840,768 new decisions actually counted, 6,192,365,568 in total.

| Stage | Condition | Meaning |
|---|---|---|
| Existing three-arm 500M | control | query_norm=false, qk_norm=false |
| Existing three-arm 500M | query | query_norm=true, qk_norm=false |
| Existing three-arm 500M | both / qk-both | query_norm=true, qk_norm=true |
| Later short PPO and all history diagnostics | control | endpoint of the **original qk-both** continued for 120 updates |
| Later short PPO and all history diagnostics | norm16 | endpoint of the same qk-both parent, continued for 120 updates after Q/K norm and Adam moment migration |

Therefore the control of the two endpoints below **does not represent the unnormalized three-arm control, nor an unbranched main-line model**. Both endpoints are Transformers of width 128, 4 layers, 8 heads, from the lineage of random-initialization self-play.

### 2.3 Actual boundaries of this work

- The candidate was not adopted to change the main-line model, production training configuration or main-line checkpoints.
- The only new policy training was the isolated short PPO explicitly approved by the user: 120 updates per arm; not a new 500M long run.
- Everything afterwards was frozen-model evaluation, one-shot forward interventions, closed-form statistical calibration or gradient checks that perform no optimizer step.
- With separate user approval, three existing fault-period checkpoints were downloaded read-only from velocity and their SHA verified; no training was started and no remote job was modified for this.
- Writing this report added no new matches, model training, parameter updates or follow-up experiments. This document makes no claim about the current state of any other unrelated job.

## 3. Order of investigation and what each step resolved

| Step | Operation | Main information obtained |
|---|---|---|
| 1 | Three-arm 500M artifacts, source and mechanism verification | qk-both relieves extreme saturation, but queries are still highly collinear, and the marginal policy effect of the content read is weak |
| 2 | Offline Q/K scaling, comparison of Adam handling | Forward approximately unchanged, directional gradient preserved; m/a, v/a² is more conservative than directly clearing state |
| 3 | Isolated CUDA, full actor loss, clipping and graph | Numerical thresholds passed on a healthy L40S |
| 4 | Two-arm short full PPO | Stable over many steps, larger directional updates, no evidence of improved history sensitivity |
| 5 | Full matches FULL/ROUND against neighboring frozen opponents | Cross-deal history benefit not established |
| 6 | Public-history prediction in the neighboring pool | The fixed statistical method detected no reliable added information; the opponents may be too similar |
| 7 | Select more different older opponents, repeat prediction | Detected a small, re-checkable amount of public-history predictive information |
| 8 | Diverse-pool full-match ablation | control shows a weak positive sign, but the predeclared two-comparison threshold was not passed; norm16 did not strengthen the benefit |
| 9 | Same-situation, equal-length old-history content replacement | Content does affect the policy, but the average effect is very small and the top choice almost unchanged |
| 10 | Layered readout of encoding → reader → final state | The cues exist in the encoding and reader; the final state shows no stable gain |
| 11 | Separating query and normalization | Query mixing and centering together affect linear readability; it is not a simple LN erasure |
| 12 | Seven fusion methods at the same width | Can amplify content sensitivity, but not shown to be more useful |
| 13 | Training history, gradients, 11 checkpoints and server logs | Both history and return paths are connected; training conditions are limited; the fault had extra degradation and the recovery boundary needs correction |

Many later steps reuse the earlier FULL trajectories, fixed situations and public problems. They provide different mechanistic observations, **and must not be counted as repeated independent replications by the number of reports**.

## 4. QK-norm mechanism, norm scaling and short PPO

### 4.1 Three-arm 500M verification

The server original files, evaluation copies, local copies, in-checkpoint source identity and the actual model file were cross-checked, and the u94488 identities of the three arms are consistent. The mechanism probe used the 328 rows of the original real fixture plus 192 rows from each of three fresh sets, 904 decision rows in all; CPU FP32 math SDPA, with the actual Q/K attention distribution also reconstructed in FP64.

qk-both removes the original extreme one-hot and the zero Q/K gradients on the fixture, but queries are still highly collinear. Replacing the actual reader with an independently calibrated mean reader changes the policy TV by about 1% on average; zeroing the reader has an effect of about 20% or more. The more reasonable explanation is that the shared background part of the reader matters a lot to the policy, while the part that varies with history content matters less. A strong effect from zeroing does not mean the model strongly uses specific opponent history.

Existing single-deal internal strength results: both−control about +0.006, 95% CI [−0.0458,+0.0580]; query−control about −0.0265, [−0.0770,+0.0255]. These are not newly added matches, the intervals span zero, and they cannot prove equivalence. Evaluation that resets history within a single deal does not itself answer the cross-deal adaptation question.

The population pool of the three arms also underwent the corresponding normalization migration, so its result belongs to the full recipe and cannot be attributed only to a single learner switch. [R1]

### 4.2 Definition of the per-head norm adjustment

For each head, the corresponding weight rows and bias are flattened jointly:

`θ_h = vec(W_h, b_h)`

`a_h = min(1, target / ||θ_h||₂)`, `θ'_h = a_h θ_h`.

Q and K are scaled per head separately; for K only the first half of the joint kv_proj is handled, and the second half V stays unchanged. The weight and bias of Q/K use a consistent coefficient; query_norm, the temperature and the other weights are unchanged. The original Q joint norm is about 22.71–113.72 and K about 19.98–101.16.

Normalization makes the forward approximately the same after a positive rescaling; the RMSNorm eps and floating-point error mean it is not strictly an exact function identity. Targets 16, 8, 4 and 2.309401 were tested, four datasets and three call paths for 48 comparisons in all; the paths reuse 904 rows and must not be counted as more independent data. All comparisons passed: maximum log-prob difference about 4.01e−5, maximum TV about 4.05e−6, argmax flips 0. [R2]

The tangential gradient is defined as:

`g_tan = g − θ ⟨θ,g⟩ / ||θ||²`.

Under approximate scale invariance, `g'≈g/a`, the intrinsic directional gradient `||θ||·||g_tan||` is preserved, and the relative directional step of SGD at the same learning rate is enlarged by about `1/a²`. The measured maximum relative error of the gradient coordinate relation is about 1.91e−4. **Scaling changes the step size; it does not create useful signal or automatically increase query diversity.**

### 4.3 Why m/a, v/a² rather than resetting the joint K/V state

Original Adam: lr=3e−4, betas=(0.9,0.999), eps=1e−8, weight_decay=0. The saved projection state step=2,787,152 counts minibatch optimizer steps, not PPO updates.

After the gradient becomes g/a, use:

`m' = m/a`, `v' = v/a²`.

Migrate only the Q/K slices, keeping the shared step, lr, eps, V and the state of other parameters. This is a coordinate treatment that keeps gradient history and **does not preserve the original Adam function trajectory**. For a pure coordinate transformation that keeps the original trajectory, per-head `lr'=a·lr` and `eps'=eps/a` would also be needed; here lr/eps are fixed, precisely in order to change the subsequent dynamics. The share of eps-dominated elements also changes, so the actual step multiple need not equal the simple scale formula.

In the one-shot outcome-loss Adam counterfactual, with target16 + moment migration the median Q/K rotation multiples are 9.42×/5.68×, and the maximum policy TV after one step relative to the original native step is 3.44e−5; the V update is bit-for-bit identical. Clearing only the moments while keeping the mature clock is not equivalent to fresh Adam; the counterexample of clearing the whole K/V block of moments and step changes the V update. The shared V clock must not be reset along the way just to reset K.

target16 is a conservative engineering candidate, not an optimal norm determined by training search; the one-shot counterfactual also does not represent a full PPO trajectory. [R2]

### 4.4 CUDA full-loss verification and the limited PPO

The first CUDA job 7936 failed before model execution because of an uncorrectable ECC error; the retry 7937 on a healthy card, on one L40S with PyTorch 2.11+cu128, passed the forward, 9 groups of full actor-loss/gradient/clipping, 13 saved snapshots and private CUDA graph capture/replay. An active clipping counterfactual also checked the clipper; correctness is not claimed merely because clipping "happened not to trigger". [R3]

The user then explicitly approved an isolated full PPO A/B, and job 7939 completed:

| Item | control / original qk-both | norm16 + moment migration |
|---|---:|---:|
| PPO updates / decisions of all seats | 120 / 983,040 | 120 / 983,040 |
| Endpoint update | u94608 | u94608 |
| learner rows | 585,898 | 584,613 |
| actor/critic Adam steps | 3,604 | 3,472 |
| Maximum actor norm before clipping | 8.7519 | 5.6503 |
| Native clip=10 trigger rate | 0% | 0% |
| PPO approx KL mean | 0.01371 | 0.01267 |
| PPO ratio clip fraction mean | 8.95% | 8.41% |
| Net Q/K relative directional update median, vs. control | 1× / 1× | 7.18× / 4.76× |

Same healthy L40S, world_size=1, 128 env×64 steps, 2 epochs; the effective batch is 1/8 of the original 8-rank run. The two arms share the same parent, initial RNG and frozen snapshot pool; only the norm16 learner underwent the one-shot migration; later snapshots are generated by the original rule, and the norm is not forced back to 16 at every step. After actions diverge, the collected trajectories, samples and optimizer steps differ, so this must not be treated as row-paired training.

All 7,076 actor clipping observations and the endpoint weights/moments are finite. The TV of fixed held-out reader mean replacement:

| updates | control | norm16 |
|---|---:|---:|
| 0 | 1.1781% | 1.1781% |
| 30 | 1.1761% | 0.9937% |
| 60 | 1.2945% | 1.1584% |
| 120 | 1.2946% | 1.1614% |

norm16 enlarged the directional update but did not show a stronger dependence on history content, and the queries are still highly collinear. One continuation seed, one rank, a short budget: this does not prove long-run stability, playing-strength benefit or that the scheme is harmful. No long training was continued and the main line did not adopt it. [R4]

## 5. Does history have latent value: public-behavior prediction

### 5.1 Why first check "whether history is worth learning"

That FULL/ROUND measured no win-rate difference has at least two explanations: the current model cannot use it, or the test opponents' history itself offers no extra information. To separate the two, the actor weights are fixed and the public behavior of the first three deals is used to predict the opponents' pass/single/bomb/other from the fourth deal on.

The predictor uses a fixed statistical count table and trains no neural network. It controls for the current public situation and current-deal behavior; in real matches the opponents' private cards still cannot be fully observed, so a separate **first-lead problem from the same hand and the same public starting point** is set, using the same actual cards to control for hand differences. The predictor receives only public reference behavior and does not read opponents' hidden_counts, forced flags or private observations.

Brier is defined as the sum of squared errors of the category probabilities; the gain below is `Brier_without_history − Brier_with_history`, positive being better. A relative error reduction is not equivalent to an improvement in win rate or accuracy.

### 5.2 Neighboring opponent pool

1,024 existing FULL matches were replayed exactly, 11,601 deals, 1,029,340 public events. 512 matches for calibration, 512 for verification, 128 verification seed clusters, 178,737 opponent actions from the fourth deal on.

- History Brier gain: −1.09e−6, 95% CI [−3.95e−6,+1.85e−6].
- 256 same-card first-lead problems, gain: −1.79e−7, [−2.90e−6,+2.40e−6].
- Identifying the four opponents from history: 26.95%, CI [23.24%,30.86%], chance level 25%.
- The category disagreement rate of the opponents' public actions on the same cards is only 6.40%.

This shows only that this fixed predictor detected no reliable gain in the neighboring pool, and cannot prove that history is generally uninformative. [R6]

### 5.3 Pool of more different frozen older Transformers

From the eight existing native Transformers u675/u2623/u9989/u20264/u35588/u58528/u73780/u86800, a maximin selection using the category TV on independent 64 opening problems chose **u2623, u20264, u35588, u86800**. The selection did not use any later verification benefit or match outcomes. They are evaluation opponents only and were not added to training.

The category disagreement rate on the formal independent problems is **54.82%**, clearly higher than in the neighboring pool. 1,024 full matches, 10,351 deals, 944,584 public events; the verification covers 166,660 opponent actions.

| Metric | Neighboring pool | Diverse older-opponent pool |
|---|---:|---:|
| Brier gain on true subsequent behavior | −0.00000109 | **+0.00010981** |
| 95% CI of this gain in the diverse pool | — | [+0.00008467,+0.00013534] |
| Relative error reduction on true subsequent behavior | not established | **0.024%** |
| Brier gain on same-card first-lead problems | −0.000000179 | **+0.00212414** |
| 95% CI of the same-card gain in the diverse pool | — | [+0.00157719,+0.00272376] |
| Relative error reduction, same-card | not established | **0.706%** |
| Four-opponent identification rate | 26.95% | **41.02%**, CI [36.91%,45.12%] |

The correct history beats shuffled history. A simple residual rule that directly reuses the behavior deviations of the first few deals is still worse, showing that "there is predictable information" does not mean "any history heuristic is useful".

The scope of the conclusion is: **among these four known frozen opponents, the public behavior of the first three deals provides a small amount of extra predictive information about subsequent coarse-category plays; the same-card opening control supports that this difference is not only due to different hands.** It does not prove generalization to unfamiliar opponents, optimal counter-actions or match benefit. The internal aliases 47241–47244 in the new data refer to the four selected older models and must not be confused with the model identities of the old neighboring pool. [R7]

## 6. Full matches FULL/ROUND: does it really win more

FULL keeps the whole-match public history; ROUND rebuilds the BOS/current-deal position and this deal's history view in each deal. The learner's two partners use the chosen view, and opponents always use FULL. The intervention therefore changes history content, length, position and cache view at once, and this alone cannot isolate "history semantics".

Each opponent pool is 2 endpoints × 2 views × 512 matches = 2,048 matches; 256 paired seed clusters, with both teams' seat swap retained. Confidence intervals use bootstrap over seed clusters rather than over each action independently. The diverse pool uses a paired-seed bootstrap stratified by opponent.

| Opponent pool / endpoint | FULL wins / 512 | ROUND wins / 512 | Win-rate difference pp | Single-comparison 95% CI, pp | Predeclared two-comparison 97.5% CI, pp |
|---|---:|---:|---:|---|---|
| Neighboring / control | 150, 29.30% | 133, 25.98% | +3.32 | [−1.56,+8.01] | [−2.15,+8.59] |
| Neighboring / norm16 | 172, 33.59% | 165, 32.23% | +1.37 | [−3.52,+6.25] | [−4.30,+6.84] |
| Diverse / control | 374, 73.05% | 354, 69.14% | **+3.91** | **[+0.20,+7.62]** | **[−0.20,+8.01]** |
| Diverse / norm16 | 366, 71.48% | 372, 72.66% | −1.17 | [−5.27,+2.93] | [−5.86,+3.52] |

The neighboring pool has 23,196 deals and the diverse pool 20,593 deals. The neighboring pool is u94482/94484/94486/94488 near the common parent; the diverse pool is the four older models of the previous section. The absolute win rates of the two pools cannot be compared directly as model progress.

The diverse-pool control has a weak positive sign of 20 net wins, so one cannot say there is "no benefit signal at all"; but the single-comparison 95% positive interval did not pass the predeclared two-comparison threshold, so a benefit cannot be declared established. norm16's negative point estimate is also not enough to prove harm. The difference of history benefit between the two endpoints is about −5.08 pp, 95% CI [−10.16,0], 97.5% CI [−10.94,+0.78]; an improvement from norm16 is not established. [R5,R8]

In the diverse pool, the public paths of all 512/512 paired full matches diverge at each endpoint, and the paired hashes of all first deals agree. A single small action difference can make the whole subsequent match trajectory diverge, so **100% path divergence is not 100% of decisions depending on history, nor does it mean opponent identification has been learned**.

All 1,024 FULL matches in the public prediction analysis are exact replays of these corresponding FULL matches, not additional independent samples. The FULL/ROUND of the two pools totals 4,096 conditional matches, and the prediction collection, layered analysis and replay counts must not be accumulated again as independent strength samples.

## 7. Same-situation equal-length replacement: does the model actually respond to history content

To rule out factors such as the length difference between FULL/ROUND, one's own obs/hand, seat, legal candidates and their order, current-deal tokens, prefix length and positions are fixed, and only the public tokens of earlier deals are swapped.

256 existing FULL matches were replayed, 128 matches per endpoint, 64 seed clusters, taking the first nontrivial learner decision in deals 2/4/8. Matches that ended early do not get fabricated later deals, so control has 357 rows and norm16 350 rows in all. Donors come from stored public records of non-overlapping seeds; a complete old-deal window is chosen by available length and an equal-length suffix is cut. The records of the first two failures from donor length limits are kept; after widening the donor range it completed, and no target row was deleted.

There are two kinds of swap: a natural swap that remaps the donor round/phase; and a stricter swap that keeps all of the target's round/phase metadata and replaces only the content of the old public tokens. The core conclusion takes the latter:

| Endpoint | Mean TV of equal-length content replacement | argmax flips |
|---|---:|---:|
| control | **0.4011%** | **2/357, 0.560%** |
| norm16 | **0.4461%** | **2/350, 0.571%** |

`TV(p,q)=0.5·Σ_a |p_a−q_a|`; the table gives TV×100 and must not be read as a win-rate drop. A repeated forward on the original history is exactly identical, and the maximum logp difference between fresh encode and the actual cache is <3.82e−5; all flips are in decisions of deal 2 where the original probability gap was small.

So the answer is: **specific history content does affect the model's play probabilities, but the average influence is weak and the top choice rarely changes.** The spliced old history may not be fully compatible with the current level and so on, so there is an out-of-distribution problem; it does not prove the model recognized the right style, chose a better counter-play or won more. [R9]

### Correction of "history used not to affect play, and the architecture is now fixed"

Re-examining the old report of 2026-09-29 on u2623 against a single B11, its original table already had an argmax change of about 0.82% for FULL/ROUND, about 0.08% for SWAP and about 1.1–1.5% for NONE. If the original wording "no measurable dependence" is read as strictly zero reaction, it overstates; more precisely, no strength benefit was established, and content dependence is very weak.

The old experiment's opponent, checkpoint, sampling position and metrics all differ, so the difference between the old 0.08% and the new about 0.56% cannot be directly interpreted as the effect of an architecture repair. The history operator fix and qknorm do have numerical evidence, but **no causal chain of "history was completely cut off in the past, and is now fixed and used effectively" has been established**. [R14]

## 8. Did the encoder not remember it, or was it not used later

### 8.1 Frozen layered readout

All 1,024 FULL matches of the diverse pool were replayed exactly, taking in each the learner's first decision with at least two legal actions in deal 4. 512 rows per endpoint, 256 for calibration, 256 for verification; the verification has 128 seed clusters. The same fixed closed-form ridge is applied to the following activations:

- The mean of the encoder memory of old tokens / old-opponent tokens.
- The reader after the actual attention and out_proj.
- The final decision state sent to the candidate action head.

Fixed standardization floor .01, ridge regularization N×1, prior intercept, probability floor 1e−4; no hyperparameter search, no actor update. Calibration uses the four-opponent labels, and the verification identities are used only for scoring. A conditional baseline containing the current query, the ROUND reader and history length is also set, plus a shuffled control grouped by the same seed.

"Useful" uses independent 256 same-card first-lead problems: infer opponent probabilities from the activations, mix with the four opponents' public reference behavior distribution, and compute the Brier against the independent public answers. This is not feeding the actor true identities or private cards online, nor an evaluation of action optimality.

| Readout | control | norm16 |
|---|---:|---:|
| Old-opponent memory, independent identity recognition rate | 48.83% | 45.70% |
| Reader, independent identity recognition rate | 42.19% | 39.84% |
| Final state, independent identity recognition rate | 28.91% | 26.56% |
| Memory same-card gain, relative to a uniform prior | +0.018035 | +0.015811 |
| Reader same-card FULL−ROUND gain | **+0.009649** | **+0.008167** |
| 95% CI of reader gain | [+0.005379,+0.014153] | [+0.003687,+0.012969] |
| Final state same-card FULL−ROUND gain | −0.000116 | −0.000131 |
| 95% CI of state gain | [−0.000510,+0.000282] | [−0.000470,+0.000208] |

These results argue against "the encoder retained no style information at all". The cues in the memory and the real reader can predict public behavior; the fixed readout of the final state detected no stable extra gain. The latter does not mean there is information-theoretically no information left; nonlinear representations, noise and finite samples can all affect a linear readout. [R10]

### 8.2 Separating query, centering and scaling

The actual fusion path is summarized as:

`x=q+r → attention_norm(x) → feed_forward residual → output_norm → decision state → action head`.

A post-hoc layer-by-layer breakdown finds that the same-card gain drops from about .00965/.00817 at the reader to .00358/.00355 at q+r, and then to near zero or negative after centering/normalization. The query's variation across situations has RMS about 31, while the reader's is about .38/.46; a difference in magnitude and scale can only suggest a mixing problem and cannot prove causation on its own.

Then, with factors fixed in advance, the query at the fusion point was replaced by the calibration-set mean, **while the upstream reader is still computed from the true query**, testing separately no normalization, mean subtraction only, mean subtraction and scaling, and adding a learned affine:

- With the true query, mean subtraction alone already weakens the remaining linear gain; extra scaling/affine shows no major independent effect.
- With the query fluctuation fixed and the original LayerNorm retained, there is still positive predictive gain: about .00620/.00518 at standardization floor=.01; about .00920/.00798 in the predeclared floor=1e−6 sensitivity check.
- Therefore "as long as LayerNorm exists, the history cues are necessarily destroyed" does not hold.

Geometric decomposition of the reader delta over 707 equal-length content replacements: the mean direction takes 7.32%/7.96% of the squared energy, the radial .58%/.64%, the tangential 92.10%/91.39%; after removing the overall unit scaling from the actual finite change, about 92.03%/91.33% of the perturbation energy is still retained. **This does not mean 92% of the useful information is retained.** A few directions may carry readable cues, and most of the energy may also be useless; but it does not support that LN geometrically erased the vast majority of the content perturbation. [R11]

A more cautious mechanistic statement: **variation of the current query together with fusion/centering makes the history cues hard for the existing later stages to use**; there is no evidence yet to confirm an LN bug, total information loss, or that removing normalization would raise win rate.

## 9. Without enlarging the model, can changing the fusion help

All weights are frozen, the width stays 128, no layers or trainable parameters are added. Let the calibration means be q̄, r̄, δ=r−r̄, σ the per-row standard deviation of q+r̄, and γ the original LN weight. Compared:

| Scheme | Fusion output |
|---|---|
| native | LN(q+r) |
| history2 / history4 | LN(q+r̄+gδ), g=2/4 |
| restore_mean | LN(q+r)+γ·mean(δ)/σ |
| postnorm1 / postnorm4 | LN(q+r̄)+gγ·δ/σ, g=1/4 |
| query_half | LN(q̄+0.5(q−q̄)+r) |

All continue through the original FF/output_norm/action head; the means are computed only from the original calibration set, and the verification labels are not used to choose a rule.

| Scheme | History-replacement TV, control / norm16 | History flip count, control / norm16 | Policy TV relative to native on the original history |
|---|---|---|---|
| native | 0.401% / 0.446% | 2 / 2 | 0 / 0 |
| history2 | 0.797% / 0.897% | 4 / 4 | 0.221% / 0.275% |
| history4 | **1.576% / 1.802%** | **8 / 9** | **0.662% / 0.828%** |
| restore_mean | 0.412% / 0.477% | 3 / 2 | 0.043% / 0.061% |
| postnorm1 | 0.418% / 0.484% | 3 / 2 | 0.045% / 0.064% |
| postnorm4 | 1.649% / 1.924% | 7 / 8 | 0.669% / 0.859% |
| query_half | 0.495% / 0.547% | 2 / 5 | **52.312% / 49.918%** |

Conclusion: with a network of the same size, changing the fusion can amplify the influence of history content, **so weak sensitivity cannot be taken directly as evidence that the model must be enlarged**. But no scheme produced a stable positive FULL−ROUND same-card gain in the final state of both endpoints. query_half severely changes the overall policy and is not a low-perturbation candidate.

Old weights that have not adapted to the new fusion may limit the test, and amplifying unrelated changes may also raise TV. None of the above measured match strength; it cannot be claimed that the fusion fix is effective or that same-width model capacity is sufficient. The existing verification samples have been analyzed repeatedly, so the results are exploratory diagnostics, not a fresh confirmation set. [R12]

## 10. Are the training history and return signal complete

### 10.1 Evidence that whole-match history enters the learner

The owning source of the main line and of the matching qknorm branch was checked:

- MatchEventStore keeps raw public tokens per match, and does not clear the whole-match history when a new deal begins.
- Collected rows save their own prefix; training_batch trims the future suffix after the largest referenced prefix, and does not trim old deals.
- minibatch_loss re-encodes the raw stream, and does not take the rollout's detached KV as an untrainable learner representation.
- All 11 checkpoints have window=0, habit_view=full. max_rounds=16 is the upper limit of the deal-number embedding, not that only 16 deals are stored; the fixed deal-4 comparison here does not test aliasing of later deal numbers.

The real isolated full PPO fixture: 328 rows, 8 streams, prefix 0–852; **296/328 rows can be confirmed to contain old-deal tokens**, at most 781, and the mean share of confirmed-old tokens in each row's visible prefix is 80.64%. The fixture does not store the current round per row, so the round of the last seen event is used as a conservative lower bound, with no reading of inferred labels from the future.

The mean prefix learned in the short PPO logs averages 524.40/542.34, with learn_max_prefix up to 2,049/1,973. Log length alone does not prove the content is correct, but together with the raw fixture and the code, it does not support "the system sends only the current deal into training". This is not a complete recording of all the billions of decisions. [R13]

### 10.2 Practice opponents and reward boundary

The configuration examined: snapshot cadence=2, recent=4, snapshot probability=.5, archive_every=0. New matches sample from the most recent four snapshots; old models are resident/pinned because their matches have not ended, which does not mean they can still be assigned to new matches.

Actual short PPO assignment: control 1,334 matches assigned, norm16 1,262; the share with all four seats the current learner is about 11.02%/11.09%. At assignment time the frozen snapshots lag only 0–7 updates, mean 3.49/3.50. Each match's identities are fixed and frozen snapshots are pinned; the current learner in identity 0 still updates with training, so it cannot be said that all opponents are frozen for the whole match.

This supports the explanation that "the practice conditions of different and persistent opponents are limited", but update distance is not a substitute for behavioral difference, nor a per-match population statistic of the whole training history.

The reward is the per-deal seat_return, and GAE terminates at the deal's end:

- The current PPO loss of later deals **can** teach the old-token representation through the history read.
- For actions in earlier deals that probe the opponents for later deals, **there is no credit from later-deal rewards flowing directly back across deals**.

So the per-deal GAE truncation must not be interpreted as "history can learn nothing"; it mainly limits the direct learning target of actively probing across deals. [R13]

### 10.3 Gradient only, no parameter update

torch.autograd.grad was used, with no optimizer created and no step; parameter values are bit-for-bit unchanged and `.grad` is not accumulated. The original fixture keeps the original stored action/logp/behaviour_logp/advantage and advantage moments, using the owning PPO formula, clip fraction 4.88%. Inputs are only the actor's own obs, the public stream and existing training labels; the critic is not called and the belief hidden labels are not read. This section is not an audit of all components of the full actor loss.

| Objective | Encoder parameter gradient norm |
|---|---:|
| Pure PPO play return | **0.004615** |
| next ×0.1 | **0.246111** |
| outcome ×0.1 | 0.007266 |
| response ×0.1 | 0.000191 |

Within the same encoder parameter group the next-weighted norm is about 53.3× that of PPO; this is an order-of-magnitude observation from one batch, **not proof that auxiliary objectives dominated throughout, and the angle between gradients must not be ignored**.

For the 7 late rows confirmed to contain old deals: the old-deal encoded gradient norm is 0.02151 and the public projection gradient about 0.000366, accounting for about 76.98%/83.90% of the squared gradient over visible tokens; the future-suffix gradient is 0. In the original fixture the Q/K weight gradients are about 4.14e−9/2.16e−8 and V about .0275; the scale coordinates differ, so learning ability cannot be asserted from the small raw Q/K norm alone.

The current endpoints also have nonzero PPO gradients on the encoder, Q/K and old tokens, but they re-anchor logp/behaviour to the current policy and keep only the old advantages, so this is a **connectivity check, not a true on-policy update or verification of return direction**. The current encoder gradients of .02031/.03318 must not be compared directly with the original fixture as a learning improvement. [R13]

## 11. Fault-period checkpoints, recovery boundary and degradation

### 11.1 The velocity files were found and downloaded

With the user's authorization, u75516, u77500 and u77748 were fetched read-only, about 318.5 MB in total, with local/remote SHA256, size and embedded update all consistent. The existing rank0 u73800–82000 8,285 compact scalars were also extracted. No remote source, weights or jobs were modified.

**Correction of 2026-10-17: after the fix, the run did not start continuously from u77585.** The file order actually returns from u77584 to u77501, with 84 repeated update numbers; the source_changes anchor of u77748 is also u77500. Recovery used the most recently saved **u77500 checkpoint**, not u77584 in memory, and not a return to the m7 milestone. The original report's "not rolled back" and the statement of the fix starting point must carry this qualification; an explicitly dated correction was appended to the original fault report, preserving the historical text.

In the old record, u74484 is the start of a statistical bin; the first recorded norm>100 is u74155, and the bin start must not be taken as the exact fault start. [R13,R15]

### 11.2 Offline timeline of 11 weights on the same inputs

The same batch of 256 deal-4 situations was used, 128 for calibration and 128 for verification per checkpoint, with verification covering only 32 seed clusters; 11×256=2,816 checkpoint-context checks. The same donors and same-card public problems were used, with no new matches. The old models face situations generated by later endpoints, so there is a distribution shift; the table below is a fixed-input capability metric, not an on-policy win rate of that time.

| checkpoint | Public next pattern / seat accuracy | Equal-length replacement TV | Memory same-card gain | Reader FULL−ROUND gain | Final state FULL−ROUND gain |
|---|---:|---:|---:|---:|---:|
| m6 u66092 | 74.22% / 99.58% | 0.598% | +0.012909 | −0.002654 | −0.000037 |
| m7 u73780 | 74.18% / 99.57% | 0.586% | +0.013985 | −0.003624 | −0.000467 |
| pre u74028 | 74.20% / 99.60% | 0.556% | +0.013614 | −0.002420 | −0.000629 |
| fault u74648 | 73.74% / 99.57% | 0.637% | +0.011259 | −0.004463 | +0.000235 |
| fault u75516 | 68.87% / 96.59% | 0.593% | +0.008600 | −0.000631 | −0.000756 |
| fault u77500 | **52.74% / 90.82%** | **0.097%** | **+0.005954** | −0.005470 | +0.000786 |
| early u77748 | 58.41% / 91.57% | 0.187% | +0.008562 | −0.004634 | +0.000710 |
| post u81344 | 72.83% / 99.52% | 0.357% | +0.013315 | +0.001809 | +0.000133 |
| recover u86800 | **74.09% / 99.58%** | 0.370% | +0.010109 | +0.000085 | +0.000307 |
| current control | 75.28% / 99.57% | 0.345% | +0.016803 | +0.010442 | −0.000098 |
| current norm16 | 75.01% / 99.61% | 0.374% | +0.015646 | +0.007880 | +0.000121 |

The TV of the current endpoints here comes only from this deal-4 subset, and is not inconsistent with 0.401%/0.446% over 707 rows; the sample split for the readouts also differs from section 8, so the numerical differences must not be treated as extra change.

u74028→u77500:

- Next pattern dropped 21.46 pp, 95% CI [−21.86,−21.06].
- Content replacement TV changed −0.458 pp, [−0.559,−0.364].
- Memory gain changed −0.007660, [−0.012303,−0.003200].

After the fix, next pattern/seat clearly recovered; the memory gain from u77500→u86800 rose by a point estimate of +0.004156, but the CI [−0.000291,+0.008744] spans zero, so it cannot be declared that all history ability has fully recovered. In the real training logs the median actor norm at the end of the fault was about 2.01e9 and about .586 early after the fix; the public next-pattern accuracy was about 49.5% at the end and about 73–74% afterwards, consistent in direction.

**A counterexample must be kept:** the final-state same-card FULL−ROUND gain of u77500/77748 had small positive values of about +.000786/+.000710, with a positive paired interval; not all metrics fell monotonically. It must not be deleted to tell a tidy story of "the fault destroyed history ability", nor interpreted as winning more.

m6/m7/u74028 already had positive memory information before the fault, but the reader/state showed no reliable positive gain in this test, and attention saturation also predates the first recorded anomaly. The evidence therefore supports: **weak use originally existed, the numerical fault caused extra degradation, the fix and subsequent training restored some abilities; current later-stage use is still weak.** The timeline is not a randomized intervention, and all differences must not be independently attributed to the fault or to qknorm. [R13]

## 12. Which explanations are weakened and which remain to be distinguished

| Explanation | Current judgment from evidence | What is still missing |
|---|---|---|
| Cross-deal public history has no value at all | Does not hold in the tested diverse four-opponent pool; the value is small and limited to coarse behavior prediction | Unfamiliar/mixed opponents, complex decisions and counter-play benefit |
| History was not sent into the learner | Code, configuration and the real batch do not support a systematic omission | Longer-span sampling; not the current priority cause |
| PPO cannot teach history at all | Refuted by the local backward-only check | Cannot guarantee from this that gradients are large enough, in the right direction, or that optimization succeeds |
| The encoder remembered nothing | Refuted by the independent public-problem gain in memory and reader | Richer tasks, nonlinearity and decision relevance |
| LN erased all history | Opposed by the query-factor and geometry controls | Causal benefit after learning, not only representation scale |
| Current fusion / later-stage use is insufficient | Supported by several exploratory pieces of evidence, priority for investigation | A controlled comparison of weight adaptation versus architecture change |
| Model capacity is too small | Not proved; the same width can already encode information and amplify sensitivity | A capacity control under the same training conditions/budget |
| Training did not sufficiently practice cross-deal use | Neighboring opponents, round-terminal GAE and the single-batch signal ratio support its plausibility | A causal control that directly manipulates training history and return objective |
| The fault is the only cause | Opposed by weak use before the fault and non-monotonic results | The fault-free training that did not happen cannot be reconstructed from the timeline |
| norm16 has fixed history utilization | Passed numerics and short-run stability; history/strength benefit not passed | Independent multi-seed benefit verification; currently not authorized |

## 13. Completion of the original checklist and follow-up questions

### Scope completed

Three-arm matched 500M artifact verification; mechanism and norm plasticity; Adam slice migration; healthy CUDA / full actor loss; limited full PPO A/B; FULL/ROUND full matches in two pools; public prediction, same-card control and diverse-opponent selection; equal-length content replacement; layered and fusion offline controls; training history, no-step gradients and the fault-period timeline.

### Scope not completed in this work

The original checklist's 100M/250M/500M full mechanism time curves, new DanLM external strength evaluation of the two current endpoints, internal localization of CUDA kernel LSE/probability reconstruction, new planted-habit ORACLE training, from-scratch reduced-history controls, multiple training seeds, larger-model capacity controls and any long training cannot be written as completed. Related experiments from older projects do not mean they were completed for the current endpoints in this work.

### Questions suggested for the reviewer to judge (proposals only)

1. **First define a history task worth exploiting at the decision level.** Currently the same-card coarse-category prediction shows style information exists, but small in size; how can a stable task with counter-play benefit be built from strictly public inputs, avoiding treating "identifying four models" as a policy ability?
2. **How to distinguish weight adaptation from fusion structure?** The frozen-weight amplification control has reached the boundary of interpretation. If limited training is approved in the future, a same-width original-fusion continued-training group and a same-width candidate-fusion adaptation group should both be kept, with comparable data/objective/budget and evaluation rules.
3. **How to distinguish insufficient practice from insufficient capacity?** The training-opponent difference, the objective's credit boundary and model capacity need to be manipulated separately; at least one must not change to a larger model, a different population pool and a different reward at once and then claim capacity is the root cause. A staged design can come first, to avoid too many factors at once with too few samples.
4. **Is it worth changing cross-deal credit?** Passive use of history and active probing are different tasks. Round-terminal GAE does not block the former, but for the latter to hold, the training boundary, return evaluation and compute budget must be defined first.
5. **How to avoid reusing the verification set?** The existing data already support mechanism exploration; any acceptance of a fix should have new seeds/new opponents and a primary metric fixed in advance, with uncertainty handled at the correct levels of training seed and match seed.

None of the above authorizes running training, adding compute, changing the main line or automatic continuation. The report review and experiment design that can continue at present do not mean these training experiments have been approved.

## 14. Re-check identities, artifacts and limits

### 14.1 Key identities

| File / source | SHA256 |
|---|---|
| qk-both u94488 parent | `a4bed2bfb4c3b8c1382a8ed5604e8e797307a37ea2088523dffb1243de6a58bd` |
| Short PPO control endpoint | `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7` |
| Short PPO norm16 endpoint | `64d3fbd56bb7ea6968a4a54b3b7fd06f9d505c844920b2aa7c8636e4bcb22bdb` |
| Matching history_model.py | `8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4` |
| Real rank1 fixture | `9c3d1018ac52453852536ff5ef497eb1dbcbd553f02e199b30c9570e6c152cd8` |
| Downloaded u75516 | `42398f7a7486d067385e11909f118df63f3e64aae88177799eb07257cb679782` |
| Downloaded u77500 | `58ae0ef03ec7fcc6395a15fe856b869fd4be3e1184868d6e01341093b997dab9` |
| Downloaded u77748 | `d607a68e3698958e232d257aadba055e4da0a4979200f3e8c8510f470f47bea5` |

Common parent: `.work/qknorm-mechanism-2026-10-16/remote/qk-both/500M-update-094488.pt`.
Two endpoints: `.work/qknorm-short-ppo-2026-10-16/remote/runs/{control,norm16}/endpoint.pt`.
Downloaded weights: `.work/history-training-audit-2026-10-17/remote-checkpoints/`.

The mechanism model imports the matching branch `.claude/worktrees/heuristic-kirch-e482e8`; it is not assumed that the main line's current implementation equals the branch. Local CPU uses PyTorch 2.14.0/math SDPA; the CUDA gate and short PPO use the corresponding frozen Linux kits. Results across devices and different PyTorch versions cannot be taken as evidence of bit-for-bit kernel equivalence.

### 14.2 Code and verification

| Purpose | Repository entry |
|---|---|
| Mechanism and plasticity | [qknorm_mechanism.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_mechanism.py), [qknorm_plasticity.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_plasticity.py) |
| CUDA and short PPO | [qknorm_cuda_gate.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_cuda_gate.py), [qknorm_short_ppo.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_short_ppo.py) |
| Match ablation | [qknorm_match_ablation.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_match_ablation.py), [qknorm_diverse_match.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_diverse_match.py) |
| Public prediction and opponent pools | [public_history_probe.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_probe.py), [public_history_analysis.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_analysis.py), [public_history_diverse.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_diverse.py) |
| Content replacement and layering | [qknorm_history_swap.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_history_swap.py), [qknorm_history_stages.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_history_stages.py), [qknorm_history_stage_readouts.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_history_stage_readouts.py) |
| Fusion | [qknorm_fusion_isolation.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_fusion_isolation.py), [qknorm_fusion_geometry.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_fusion_geometry.py), [qknorm_fusion_variants.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_fusion_variants.py) |
| Training forensics | [history_training_signal.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_training_signal.py), [history_checkpoint_timeline.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_checkpoint_timeline.py) |

The itemized reports record the test scope at the time: plasticity 6 items, short-PPO numerical instrumentation 9, public prediction 10, diverse prediction 11, diverse match 14, content replacement 14, layering 18, fusion isolation 12, fusion candidates 15, and the latest no-step audit 4, all passed. Some test sets overlap and cannot be added into a count of independent tests. Unit tests are instrument and numerical safeguards, and do not replace experimental power or playing-strength evidence. This time only the documents were organized; tests involving training/step were not rerun.

Each stage's `.work/<topic>-<date>/` holds the protocol, source/evidence manifests, validation, per-row records and summary; they are ignored local evidence, **and will not automatically be provided to a reviewer when this document is forwarded alone**. This document writes the decisive numbers, identities and limits into the body, but independent recomputation still needs the raw files. That a directory exists and passes identity checks also does not mean all experiments were re-executed this time.

### 14.3 Limits to retain in review

- The two endpoints come from a single training lineage and a single continuation seed, and do not support multi-seed causal inference.
- The diverse pool is four known models of the same lineage; prediction with known identities cannot replace adaptation to unknown real opponents.
- The same-card problem controls only the actual cards at the first-lead starting point; it does not mean that all potential confounders are excluded in arbitrary situations throughout.
- Public prediction looks at only four coarse categories; information content, prediction error, optimal action and match benefit are different metrics.
- Content replacement, a fixed query and the new fusion may be out of distribution; strong activations or high TV cannot automatically be counted as a beneficial reaction.
- No gain in a linear readout cannot prove the information vanished; a gain also cannot prove the original actor's action head will use it.
- The fault timeline includes continued training and population changes; the fix, learning and sample distribution effects cannot be fully separated.
- The later fusion analysis reuses samples many times, and the intervals are mainly for exploratory description; strength experiments use their originally predeclared thresholds.
- The private-card boundary must be distinguished by experiment: public history prediction, layered readouts and the latest training audit do not read opponents' private cards; the early full actor-loss gate includes the training labels of the existing belief auxiliary loss, but the labels are not used as actor observations/cache inputs. "The actor did not peek" must not be misstated as all auxiliary losses having no private supervision labels at all.

## 15. Index of raw evidence

- **[R1]** [QK-norm three-arm 500M artifact verification and mechanism probe](qknorm-mechanism-2026-10-16.en.md)
- **[R2]** [Offline plasticity and Adam verification of the Q/K norm adjustment](qknorm-plasticity-2026-10-16.en.md)
- **[R3]** [Q/K norm 16: isolated CUDA and full actor loss verification](qknorm-cuda-gate-2026-10-16.en.md)
- **[R4]** [Norm 16: isolated short full PPO A/B](qknorm-short-ppo-2026-10-16.en.md)
- **[R5]** [Full-match FULL/ROUND ablation of the two-arm endpoints](qknorm-match-ablation-2026-10-16.en.md)
- **[R6]** [Predictive information of the first three deals' public plays for later play](public-history-predictability-2026-10-16.en.md)
- **[R7]** [Re-check of public history prediction with frozen older models of larger style difference](public-history-diverse-2026-10-16.en.md)
- **[R8]** [Diverse older-opponent pool: full-match FULL/ROUND ablation](qknorm-diverse-match-2026-10-16.en.md)
- **[R9]** [Equal-length cross-deal public history replacement for the two endpoints](qknorm-history-swap-2026-10-16.en.md)
- **[R10]** [Layered diagnosis of frozen history encoding, reading and the play state](qknorm-history-stages-2026-10-16.en.md)
- **[R11]** [Separation verification of hand fusion and normalization](qknorm-fusion-isolation-2026-10-16.en.md)
- **[R12]** [Offline comparison of different fusion methods](qknorm-fusion-variants-2026-10-17.en.md)
- **[R13]** [Audit of history training experience, return signal and fault-period checkpoints](history-training-audit-2026-10-17.en.md)
- **[R14]** [Raw record of the 2026-09-29 history-stream input ablation](history-ablation-2026-09-29.en.md)
- **[R15]** [Main-line gradient explosion incident and the 2026-10-17 recovery-point correction](main-gradient-blowup-2026-10-15.en.md)
- Background: [Main-line SDPA anomaly trigger investigation](training-sdpa-trigger-2026-10-15.en.md), [private attention diagnosis](private-attention-diagnosis-2026-10-15.en.md).
