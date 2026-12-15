[中文](counterfactual-rollout-plan-2026-12-06.md) | **English**

# Plan (v2 final, incorporating both reviews): In-Training Four-Way Real-Play Counterfactual Policy Gradient with the True Hidden Cards at One Level, and Stage 0 Offline Validation (2026-12-06)

> **Status: `〔negative result〕` (Stage 0 was run on Modal 1× L40S and did not pass the gate; per the criterion in §4.2 the direction is stopped immediately, and the online implementation of stages 1/2 and the cloud two-arm comparison are not entered).**
>
> **Stage 0 measurements added on the evening of 2026-12-06 (Modal 1× L40S, total time 40.3 minutes, data [stage0-u6448-35k.json](data/counterfactual-rollout-plan-2026-12-06/stage0-u6448-35k.json))**:
> - **Data collection**: on the latest `router4` archive `u6448`, 5,000 deals × 7 positions = **35,000 positions** were run uniformly at random over the whole deal (123,746 branches, 4,216,490 inferences; top-choice reproduction rate **99.97%** = 34,988/35,000; step-0 verification KL = `1.47e-8`). The overall mean remaining length is **33.0 steps** (steps 1–20: 55.3, steps 21–40: 37.4, steps 41–60: 22.1, steps 61+: 9.2), and the share where an alternative is better under the true cards is **28.9%** (still **22.9%** among `>=99%` high-confidence positions). Strictly split by deal into 28,000 training / 3,500 validation / 3,500 held-out test.
> - **PG (fixed-scale probability-weighted, 4 hyperparameter sets × 4 epochs)**: the best on validation is `lr=2e-4, beta=0.05` (ep4, `val_dv_cf = +0.0222`, `kl = 0.24`). On the **held-out test set (3,500 positions)** there is almost no generalization gain: `dv_cf = +0.0031 [−0.0087, +0.0148]`, `dv_greedy = +0.0040 [−0.0169, +0.0251]`, with the flip rate in `>=90%` high-confidence positions only `2.3%` and gain `0.000`; the data-scaling held-out results at 7k / 14k / 28k are `+0.0105 / +0.0074 / +0.0031` (not growing with more samples). In direct play against the original `u6448` on **4,000 brand-new independent duplicate deals (8,000 rounds, search off, greedy)**: **`−0.1338 levels [−0.1689, −0.0991]`, win rate 47.48%** (double-down rate 20.55% vs 24.73%), significantly weaker.
> - **NeuRD (probability weight removed, 4 hyperparameter sets × 4 epochs)**: all 4 sets (including the lowest `lr=1e-5` and the highest `beta=0.5`) blew the KL up to `3.45–19.1` already in epoch 1 (reaching `24.3–44.8` by epoch 4), collapsed the policy entropy to `0.04–0.18`, and `val_dv_greedy` on validation was negative across the board (`−0.0291` to `−0.0011`); all were blocked by the KL safety gate and reverted to the original `u6448` (4,000 deals against the original `+0.0001`, in effect same-weight play).
> - **Conclusion and stop-loss**: single-step four-way true-hidden-card counterfactual fine-tuning, consuming 4.22 million inferences, still cannot beat the original model in real play with search off (PG damaged the original policy by fitting the noise of a single true deal and lost 0.13 levels; NeuRD blew up the distribution directly). Per the gate in §4.2 this direction is formally terminated, `cpp/` is not changed, nothing is connected to online training, and compute is concentrated back on the `router4` main line, the speed-up / Route A, and the subsequent card-structure upgrade.
>
> This file records the offline preliminary measurement data, the algorithm and engineering specification revised after the two reviews, and the Stage 0 offline validation plan. This file **does not constitute** authorization to start online long training or to modify the running job 23810; any change merged into the official main-line training must, after Stage 0 passes, be approved by the owner and update [DESIGN.md §1.3](../DESIGN.md#13-scope).
>
> **v1 → v2 summary of revisions from the two reviews (2026-12-06)**:
> 1. **Added a low-cost "Stage 0" offline validation (adopting Claude's core finding; the owner decided to run `router4`'s latest archive `u6448` on Modal GPU)**: Claude, recomputing from this machine's per-position data, pointed out that under v1's probability-weighted policy-gradient formula one four-way position is equivalent to only about `7.0–7.5` rows of ordinary PPO data (160 positions ≈ +3% information while slowing training by ~20%–40%), and positions with top-choice probability `>90%` get only a `0.7%–0.8%` share of the gradient, so they can never fix "high-confidence mistakes". Therefore **the direct 12–16 dual-GPU-hour Stage 2 online comparison is cancelled**, and Stage 0 is run first: randomly sample 30–40 thousand positions over the whole deal (covering the first half of the deal), play all four ways to the end offline, and directly compare the two strictly linear unbiased formulas **PG (fixed-scale probability-weighted)** and **NeuRD (probability weight removed, aimed at high-confidence mistakes)**.
> 2. **Corrected the unbiasedness formula, numerical boundaries, and unit-test criteria (adopting GPT P1-1 / P1-2)**: same-batch RMS normalization is removed and division by `old_sub_probs` is removed (a `[1, 0, 0, 0]` probability was measured at line 402 of `u36000`, and direct division would give `0/0`); the first version uses a fixed constant scale $c=1.5$ and a strictly linear loss with no clipping, and monitors the full-action KL; the statement "total probability of unmeasured candidates is strictly conserved" is corrected to "the direct partial derivative with respect to the raw logits of unmeasured candidates is zero", and "root output unchanged bit for bit when swapping the hidden cards" is listed separately as a no-leakage unit test.
> 3. **Corrected cross-update row reordering, the resume whitelist, and path details (adopting GPT P1-3 / P1-4 and the two reviews' corrections)**: the online integration (if Stage 0 passes) uses an **independent counterfactual mini-batch (M2)** consumed before the reordering in `next_iteration()`; all new parameters are added to `RESUME_OVERRIDES` and verified to take effect on resume with `--resume-set`; sampling of pure self-play tables is made the default (`selfplay_only`, about 1/8 of new tables); the `VecEnv` paths are corrected to `cpp/include/gd/env.h` and `cpp/src/env.cpp`; the remaining steps under uniform sampling over the whole deal are corrected to about 40 steps (160 positions are about 40% of the main sampling); the wording of §2.3 is softened, the `u6448` uniform column is filled in, and `pg_cos` is renamed "probability-weighted advantage cosine".

---

## 1. Background and the direction set by the owner

### 1.1 Why do this
On 2026-12-05 the owner and a friend played `u36000` ([December 5 evaluation](greedy-fresh-u33728-2026-12-05.en.md), +0.200 levels against DanLM) in real play and found that the model is still clearly weaker than human experts in deep hand splitting and key leads. Plain PPO learns only from "the hand actually played" and the total win/loss score of the whole deal each time, and never compares laterally, on the same deal, "what would happen if the other few plays were made"; under high deal variance the credit-assignment efficiency is very low.

### 1.2 Boundaries and decisions set explicitly by the owner
1. **Pure-lineage self-play RL**: never introduce human games, DanLM, the old MLP, or hand-written play strategies (following [DESIGN.md §1.1](../DESIGN.md#11-training-boundary)).
2. **Both sides turn search off at evaluation**: the sole criterion for in-training rollouts is that **the model itself gets stronger with search off**.
3. **Random sampling over the whole deal (no hardcoded mechanical stage rules)**: the measurements ([November 29 review](decision-replay-review-2026-11-29.en.md)) agree with real human play in showing that the cost of a high-confidence (>70%) mistake is higher than in low-confidence positions; the whole deal must be covered (including the first half and high-confidence positions).
4. **One level, four ways, played to the end with the true hidden cards (no guessed fake hidden cards, no truncation, no multi-level tree)**: see §2 for the preliminary measurements and the risk analysis of hidden cards becoming open cards.
5. **Run Stage 0 first (Modal GPU, `router4` latest archive `u6448`)**: after obtaining the real score gain of offline fine-tuning and the best formula, decide whether to go to online training.

---

## 2. Preliminary measurement basis (2026-12-06 offline probe on this machine's CPU)

The script `.work/cf-rollout-probe-2026-12-06/probe.py` ran 256 pure self-play deals with random levels (seed `2026120601`, no tribute) for each of `u36000` (`512×3` critic) and `u6448` (`router4`, `1024×3` critic), collecting **907 / 913** decisions at second-half leads and key endgame steps, measuring the first 4 candidates at each position. The summary JSONs are stored in [data/counterfactual-rollout-plan-2026-12-06/](data/counterfactual-rollout-plan-2026-12-06/) ([u36000-256.json](data/counterfactual-rollout-plan-2026-12-06/u36000-256.json) · [u6448-256.json](data/counterfactual-rollout-plan-2026-12-06/u6448-256.json)); the breakdown by number of players and the probability buckets were recomputed from this machine's per-position `.jsonl` (`.work/cf-rollout-probe-2026-12-06/`).

**Self-check**: the first-choice branch reproduces the original game score in **100.00%** of cases (907/907 and 913/913); the root-position critic's `R² = 0.54–0.64` against the terminal return.

### 2.1 True-hidden-card four-candidate space (by number of players remaining, from this machine's per-position records)

| Players remaining on the table | Positions (`u36000` / `u6448`) | Mean steps played to the end | Level spread across the 4 candidates | Share where an alternative beats the first choice (95% interval) |
|---|---:|---:|---:|---|
| **4 players** | 738 / 720 | 24.0 / 22.5 steps | 1.74 / 1.93 levels | **29.4% `[25.7%, 33.4%]` / 29.0% `[25.5%, 32.6%]`** |
| **3 players** | 120 / 150 | 9.5 / 10.0 steps | 0.58 / 0.66 levels | 15.0% / 15.3% |
| **2 players** | 49 / 43 | 3.7 / 3.9 steps | 0.16 / 0.33 levels | 0.0% / 0.0% |

*Note: all of the above were taken after step 40 or at endgame hot spots and cannot be extrapolated to uniform sampling over the whole deal; the remaining steps and space under uniform sampling over the whole deal will be filled in by Stage 0 measurement.*

### 2.2 Critic truncation accuracy (why the first version does not truncate)

| Slice and model | Truncation steps | Advantage correlation `adv_corr` | Pairwise ordering accuracy (non-tied) | Probability-weighted advantage cosine | Off-policy bias `bias(top1 / alt)` |
|---|---|---:|---:|---:|---:|
| `u36000` leads (`step>=50`) | `H=0` | 0.482 | 64.1% | 0.104 | +0.023 / −0.004 |
| `u36000` leads (`step>=50`) | `H=4` | 0.587 | 73.0% | 0.341 | +0.039 / +0.055 |
| `u36000` leads (`step>=50`) | `H=8` | 0.734 | 79.0% | 0.526 | +0.026 / +0.015 |
| `u6448` leads (`step>=50`) | `H=0` | 0.475 | 63.7% | 0.081 | −0.065 / −0.026 |
| `u6448` leads (`step>=50`) | `H=4` | 0.637 | 72.5% | 0.461 | −0.060 / −0.101 |
| `u6448` leads (`step>=50`) | `H=8` | 0.710 | 81.3% | 0.633 | −0.005 / −0.042 |
| `u36000` endgame follows | `H=4` | 0.364 | 63.5% | 0.142 | −0.009 / +0.017 |
| `u6448` endgame follows | `H=4` | 0.390 | 68.8% | 0.344 | **−0.138 / +0.065** |

`H=0` has almost no discriminating power; the ordering accuracy in the following phase is low and `u6448` shows a clear off-policy bias; moreover, early in training from scratch the critic has not yet converged, so the first version does not truncate and plays directly to the end.

### 2.3 Independent hidden-card re-check (58 / 61 hot positions, played to the end on 16 brand-new independent hidden-card deals)

| Move selection | `u36000` (16 new uniform deals) | `u36000` (16 new guessed deals) | `u6448` (16 new uniform deals) | `u6448` (16 new guessed deals) |
|---|---:|---:|---:|---:|
| `true_H0` (single true deal argmax) | −0.081 `[−0.230, +0.033]` | −0.141 `[−0.260, −0.046]` | −0.052 `[−0.168, +0.058]` | +0.005 `[−0.095, +0.106]` |
| `true_H4` (single true deal argmax) | −0.037 `[−0.151, +0.069]` | −0.101 `[−0.202, −0.013]` | −0.114 `[−0.268, +0.027]` | −0.077 `[−0.213, +0.059]` |
| `true_full` (single true deal argmax) | −0.045 `[−0.127, +0.030]` | −0.063 `[−0.139, −0.004]` | −0.049 `[−0.110, +0.009]` | −0.045 `[−0.123, +0.027]` |
| `u_H4` (8 uniform deals + 4 steps ahead) | +0.044 `[−0.021, +0.119]` | −0.031 `[−0.108, +0.040]` | +0.005 `[−0.090, +0.108]` | +0.002 `[−0.097, +0.106]` |
| `u_full` (8 uniform deals + played to the end) | −0.015 `[−0.111, +0.087]` | −0.054 `[−0.112, +0.007]` | +0.013 `[−0.083, +0.118]` | +0.092 `[+0.012, +0.181]` |
| `b_H4` (8 guessed deals + 4 steps ahead) | +0.035 `[−0.038, +0.107]` | −0.081 `[−0.188, +0.017]` | −0.026 `[−0.092, +0.064]` | −0.001 `[−0.101, +0.102]` |
| `b_full` (8 guessed deals + played to the end) | +0.024 `[−0.071, +0.117]` | −0.080 `[−0.173, −0.002]` | +0.018 `[−0.066, +0.111]` | +0.086 `[−0.034, +0.199]` |

**Objective reading**: the single-true-deal `argmax` is negative in 11 of the 12 test cells (in 3 of which, in the `u36000` new-guessed column, the interval excludes 0, and the rest straddle 0); the 8-deal fake-hidden-card search measured no positive gain in any configuration on `u36000` (only `+0.092` in the guessed column of the weaker `u6448` played to the end). This check compares the rescoring of a single-step hard change of move selection; it did not directly train and compare a linear loss against soft labels. Based on the theoretical unbiasedness and the measured direction above, the first version still strictly forbids single-true-deal hard labels and goes directly into Stage 0 to compare two strictly linear losses.

### 2.4 Additional finding from the two reviews: vanishing gradient in high-confidence positions (from Claude's recomputation)
On the 907 / 913 per-position records, computing the gradient share of each confidence segment under the v1 probability-weighted formula:

| Top-choice probability segment | Share of positions (`u36000` / `u6448`) | Push share obtained by the v1 probability-weighted formula |
|---|---:|---:|
| `< 70%` | 52% / 54% | **81% / 81%** |
| `70% – 90%` | 23% / 21% | 19% / 19% |
| `> 90%` | **25% / 25%** | **0.7% / 0.8%** |

Positions with top-choice probability `>99%` are 15%–17%, of which about 17% have a better alternative under the true cards, yet the probability-weighted formula receives almost no update signal there. This is the direct reason Stage 0 must also compare **NeuRD (probability weight removed)**.

---

## 3. Two strictly unbiased linear counterfactual losses (both with zero hidden-card leakage and no 0/0 hazard)

Given a visible information set $I$ and the first $K = \min(4, |A(I)|)$ legal candidates $S(I) = \{a_1, \dots, a_K\}$ deterministically selected by the frozen old policy $\pi_{\text{old}}(\cdot \mid I)$, under the current true hidden cards $h \sim P(h \mid I, \pi)$ the four branches are played greedily to the end with the current weights, giving the true net level differences $R_1, \dots, R_K \in [-3, +3]$. Let the fixed scale constant be $c = 1.5$ and the subset mean be $\bar{R}_S = \frac{1}{K}\sum_{j \in S} R_j$.

### 3.1 Formula A: PG (fixed-scale probability-weighted linear loss, GPT-corrected version)
Let $\tilde{\pi}_\theta(a_k \mid I, S) = \operatorname{softmax}_{j \in S}(z_\theta(I, a_j))_k$:
$$L_{\text{PG}}(\theta) = -\frac{1}{c} \sum_{k \in S} \tilde{\pi}_\theta(a_k \mid I, S) \cdot (R_k - \bar{R}_S) + \beta \cdot \mathrm{KL}\!\big(\pi_{\text{old}}(\cdot \mid I) \,\|\, \pi_\theta(\cdot \mid I)\big)$$
- **Unbiasedness**: because $c$ is a fixed constant, there is no same-batch RMS division, and no `min/clip` branch switching on the sign of a single deal, the first-order gradient is strictly linear in $R_k$ at all $\theta$; and since there is no division by $\tilde{\pi}_{\text{old}}$, the `0/0` numerical error under `[1, 0, 0, 0]` is eliminated entirely.
- **Characteristics**: low variance and stable, but pushes very slowly on `>90%` high-confidence mistaken positions.

### 3.2 Formula B: NeuRD (probability-weight-free linear logit loss, proposed by Claude)
Let $\bar{z}_\theta(I, S) = \frac{1}{K}\sum_{j \in S} z_\theta(I, a_j)$:
$$L_{\text{NeuRD}}(\theta) = -\frac{1}{c} \sum_{k \in S} \big(z_\theta(I, a_k) - \bar{z}_\theta(I, S)\big) \cdot \big(R_k - \bar{R}_S\big) + \beta \cdot \mathrm{KL}\!\big(\pi_{\text{old}}(\cdot \mid I) \,\|\, \pi_\theta(\cdot \mid I)\big)$$
- **Unbiasedness and boundary properties**:
  1. It is likewise **strictly linear** in $R_k$, and its large-sample expectation over $h \mid I$ is exactly $\frac{1}{c}\sum_{k \in S} \nabla_\theta z_\theta(I, a_k) \cdot (Q(I, a_k) - \bar{Q}_S)$, with **zero hidden-card leakage**;
  2. Since $\sum_{k \in S}(R_k - \bar{R}_S) \equiv 0$, the direct partial derivative with respect to the raw logits of unmeasured candidates outside $S$ is identically `0` (the same holds for Formula A);
  3. **Aimed at high-confidence mistakes**: even if a mistaken move currently has probability 99.9%, its logit is still pushed down hard by the full gap $(R_0 - \bar{R}_S)$ and good moves are pushed up hard;
  4. **Anti-drift guardrail**: $\beta \cdot \mathrm{KL}(\pi_{\text{old}} \| \pi_\theta)$ over the full action set prevents unbounded logit drift, and the experiments sweep a small range of learning rates and $\beta$ (and optional logit step clipping).

---

## 4. Stage 0: Modal GPU offline validation plan (execute immediately)

**Goal**: without touching `cpp/` or 23810, on a single Modal GPU (`L40S`, expected 10–20 minutes, very low cost), answer three core questions on `router4`'s latest archive **`u6448`** (`.work/velocity-router4-2026-12-05/eval/u6448.slim.pt`):
1. Under **uniform sampling over the whole deal** (including the first half), how large are the real remaining steps, the speed, and the space of true-hidden-card four-way play to the end?
2. Fine-tuning `u6448` offline on 30–40 thousand four-way positions with only **PG** or **NeuRD**, how many levels can it actually win more, **with search off**, on held-out independent exam deals?
3. How many positions are needed for a clear score gain? Is it enough to cover the time cost of online integration, or is it better suited as an offline/asynchronous reinforcement step?

### 4.1 Experimental design (strictly split by deal, zero data leakage)
1. **Data collection (pure self-play, uniformly random over the whole deal)**:
   - With `u6448` in four-seat greedy self-play, run **`N_deals = 6,000`** brand-new random-level deals (seed `2026120610`);
   - In each deal, among **all Play steps with `>= 2` legal candidates (no limit on step count, lead/follow, uniform over the whole deal)**, randomly draw **6 positions** (total **~36,000 positions**, four-way expansion ~140,000 branches, all played to the end);
   - Strictly split by `deal_id`:
     - **Training set**: the first 4,800 deals (~28,800 positions);
     - **Validation set (to select hyperparameters)**: the middle 600 deals (~3,600 positions);
     - **Held-out test set (unbiased counterfactual valuation)**: the last 600 deals (~3,600 positions).
   - Record the remaining steps, the alternative-better rate, and the level spread by step segment over the whole deal (1–20, 21–40, 41–60, 61+) and by confidence segment (<70%, 70–90%, >90%).
2. **Offline fine-tuning comparison (update only the Actor, initial weights fixed to `u6448`, record metrics every epoch)**:
   - **Arm PG**: Formula A, testing `lr ∈ {3e-5, 1e-4}` × `beta ∈ {0.05, 0.2}`;
   - **Arm NeuRD**: Formula B, testing `lr ∈ {1e-5, 3e-5}` × `beta ∈ {0.1, 0.5}`;
   - **Control checks**: monitor on the validation set the **change in unbiased counterfactual expected return** $\Delta V_{\text{cf}} = \mathbb{E}\big[\sum_{k \in S} (\tilde{\pi}_\theta(a_k) - \tilde{\pi}_{\text{old}}(a_k)) R_k\big]$, the full-action KL, the policy entropy, the total probability of the top 4 candidates, and the separate change in return for `>90%` high-confidence positions.
   - **Model selection rule**: PG and NeuRD each select 1 best archive by **highest validation $\Delta V_{\text{cf}}$ (with KL < 0.15 and entropy not collapsed)**, without picking parameters by looking at the test set or real-play results.
3. **Final real-play evaluation (all with search off, greedy play, independent new deal set)**:
   - On Modal GPU use `eval.batched` (`kv_cache=True`, `batch_size=256`) to run **4,000 brand-new independent duplicate deals** (seed `2026120620`, entirely unrelated to the 6,000 deals above, 8,000 rounds in all):
     - `PG-best` vs `u6448` (seat-swapped duplicate direct play);
     - `NeuRD-best` vs `u6448` (seat-swapped duplicate direct play);
     - if both are positive, additionally `NeuRD-best` vs `PG-best`.
   - Also report the unbiased $\Delta V_{\text{cf}}$ on the held-out test set (600 deals) (95% whole-deal resampling interval), and the learning curve by training position count 7k / 14k / 28k, directly computing "how many positions are needed to be worth the price".

### 4.2 Stage 0 criterion (decides whether to enter online integration)
- **Pass**: the best formula **beats `u6448` directly with search off, with the 95% interval entirely above 0**, in 4,000 brand-new duplicate deals (and the held-out test $\Delta V_{\text{cf}}$ is positive and the high-confidence segment really improves). Then, by the measured sample efficiency, decide the online `N_cf` (or asynchronous refresh frequency), and enter Stage 1 to write the online code and `VecEnv.snapshot`.
- **Fail**: if feeding nearly 30 thousand unbiased four-way played-to-the-end positions still cannot stably beat the original model on 4,000 new deals, it shows that one-level flattened true-deal rollout yields too little for `router4`; stop the loss directly, with **zero changes to main-line code and zero extra cloud-GPU comparison cost**.

---

## 5. Stage 1 & Stage 2 (enabled only after Stage 0 passes, incorporating all engineering corrections from the two reviews)

If Stage 0 passes, the online integration lands strictly per the following spec finalized by the two reviews:
1. **Read-only engine snapshot**: on a separate branch, add a read-only `VecEnv.snapshot(env_ids)` in [cpp/include/gd/env.h](../../cpp/include/gd/env.h), [cpp/src/env.cpp](../../cpp/src/env.cpp), and [python/bindings.cpp](../../python/bindings.cpp); it is not merged into the 23810 running tree, the Modal comparison explicitly passes `--allow-engine-change` and passes the full C++ / oracle tests.
2. **Pure self-play table sampling**: default `--cf-seat-filter selfplay_only` (all four seats at the current weights, about 1/8 of new tables, about 8,000 eligible steps per round), eliminating the posterior and continuation mismatch of old-archive tables.
3. **Independent counterfactual mini-batch (M2)**: consume all roots drawn this round before the reordering in `SequenceRolloutBuffer.next_iteration()`, with history strictly truncated to the root's `prefix`, avoiding lost samples or row misalignment for main deals across updates; DDP reduces weighted by the global actual root count, compatible with the boundary case of a rank drawing 0 roots.
4. **Resume switch whitelist**: all new configuration items are added to `RESUME_OVERRIDES`, and the Stage 2 experimental arm turns them on explicitly via `--resume-set`; both the 45-step speed test and the long run verify that they take effect from both the launch configuration and the number of actually consumed branches.
5. **Route A cache compatibility**: since `ForkedHistoryCache` explicitly rejects `round_summary_tokens > 0`, online branches uniformly use `BatchedHistoryCache` (which supports Route A) and measure the real end-to-end seconds including prefix rebuilding in the 45-step speed test.
6. **Unit-test gates**:
   - with the default off, bit-for-bit unchanged under the same seed;
   - loss and gradient are finite under the extreme probability `[1, 0, 0, 0]`;
   - the direct partial derivative with respect to the raw logits of unmeasured candidates is strictly 0;
   - keeping the root observation unchanged and swapping the hidden cards, the root logits and the top 4 candidates are bit-for-bit identical;
   - in the scenario of a main deal across updates + 2 candidates with different follow-up histories, the number drawn = the number consumed and the history prefix is strictly aligned;
   - on a synthetic 2-world hidden-card toy environment, the single-true-deal `argmax` learns wrongly while this plan's linear loss converges to the true expected optimum.

---

## 6. References and data pointers

- Offline preliminary measurement data: [u36000-256.json](data/counterfactual-rollout-plan-2026-12-06/u36000-256.json) · [u6448-256.json](data/counterfactual-rollout-plan-2026-12-06/u6448-256.json) (the raw per-position `.jsonl` and scripts are on this machine in `.work/cf-rollout-probe-2026-12-06/`)
- Related documents and code: [DESIGN.md](../DESIGN.md) · [TRAINING.md](../TRAINING.md) · [PY_API.md](../PY_API.md) · [November 29 card reading and replay](decision-replay-review-2026-11-29.en.md) · [November 30 endgame coverage and open-card solving](endgame-coverage-2026-11-30.en.md) · [train/history_ppo.py](../../train/history_ppo.py) · [train/history_rollout.py](../../train/history_rollout.py) · [train/history_population.py](../../train/history_population.py) · [train/history_inference.py](../../train/history_inference.py) · [cpp/include/gd/env.h](../../cpp/include/gd/env.h) · [cpp/src/env.cpp](../../cpp/src/env.cpp)
