[中文](filter-diagnosis-2026-09-24.md) | **English**

# Diagnosis of the advantage-filtering experiment (2026-09-24)

## Conclusion and limits of the evidence

This is a read-only review of the locally archived configurations, `metrics.jsonl`, the fixed development-set evaluation, and `train/ppo.py` / `train/rollout_buffer.py`; there was no retraining or new evaluation. Comparing the control and filter configurations field by field, only `advantage_filter_quantile` (0→0.8) and `advantage_filter_min_magnitude` (0→0.05) differ. Both arms share the same random seed, warm start, opponent pool, PPO learning rate and training time limit. The control arm completed 1,153 updates and the filter arm 1,137; the training metrics below are compared over the common updates 1–1,137.

The fixed development set is DanLM duplicate, 1000 deals, seed `2026092401`, tribute fraction 0.5. The shared starting point B11 is −2.1101 levels/round (999 scored, 95% bootstrap CI [−2.1727, −2.0475]); the control endpoint is −2.0395 (999 scored, CI [−2.1026, −1.9780]); the filter arm's two intermediate checkpoints are −2.2540 (1000 scored) and −2.2795 (1000 scored, CI [−2.3370, −2.2245]). The development set has been viewed repeatedly, and this is not a per-deal paired-difference confidence interval between the two arms; it suggests the filter arm degraded, and the final judgment should rest on an independent same-deals held-out comparison of the frozen models.

## Actual filtered amount and training dynamics

`policy_filter_pass_kept` counts **all** passes in that update, and all of them are kept when filtering is enabled; passes include forced passes that may carry no policy gradient, so the share of samples is not the share of gradient. `policy_filter_positive_kept` / `negative_kept` count by the raw GAE sign. Aggregation is weighted by `update_samples`; the other continuous metrics are per-update means.

| Update range | Arm | pass / all | policy kept / all | pass / kept | Non-pass keep rate | Raw positive/negative advantage share of kept | Mean threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–1,137 | control | 34.55% | 100% | 34.55% | 100% | 52.52% / 47.48% | 0 |
| 1–1,137 | filter | 31.28% | 45.01% | 69.51% | 19.97% | 53.66% / 46.34% | 1.112 |
| 1–200 | filter | 33.84% | 46.92% | 72.13% | 19.77% | 51.91% / 48.09% | 1.104 |
| 201–500 | filter | 30.80% | 44.59% | 69.08% | 19.93% | 53.16% / 46.84% | 1.136 |
| 501–800 | filter | 30.45% | 44.39% | 68.60% | 20.05% | 54.28% / 45.72% | 1.115 |
| 801–1,137 | filter | 30.89% | 44.75% | 69.01% | 20.07% | 54.67% / 45.33% | 1.092 |

Over updates 1–1,137, the control used 72.716M and the filter 70.254M completed-round samples; global decisions were 149.029M and 149.006M respectively. Because the behavior trajectories differ, the numbers of completed-round samples are not equal. The filter arm's actual keep rate for non-pass actions is stable at about 20%, consistent with the 0.8 quantile selection; almost all of its extra kept samples are passes.

| Per-update mean over updates 1–1,137 | Control | Filter |
| --- | ---: | ---: |
| policy gradient norm (before clipping) | 1.730 | 3.532 |
| approximate KL | 0.0049 | 0.0068 |
| clip fraction | 0.0312 | 0.0387 |
| entropy | 0.1987 | 0.2218 |
| reference KL (coefficient 0) | 3.997 | 4.793 |
| critic gradient norm | 1.146 | 1.157 |
| value loss | 0.743 | 0.751 |
| explained variance | 0.785 | 0.783 |

The later segment, updates 801–1,137, shows differences in the same direction: policy gradient 1.768→3.615, approximate KL 0.0050→0.0069, entropy 0.1940→0.2215, reference KL 4.000→5.199, while value loss 0.749→0.731 and explained variance 0.783→0.793. The `policy_loss` objective and denominator differ between the two arms (full-sample mean versus kept-sample mean), so the values −0.0044 and −0.0307 cannot be read on the same scale. The in-training league win rate also mixes in opponent sampling that adapts with each arm's behavior, so it should not be treated directly as a fixed-opponent strength test.

## Implementation review: confirmed facts and mechanisms to test

No indexing, mask or gradient-routing error that clearly explains the result was found in the reviewed paths. `assign_advantage_filter` aggregates the raw `|GAE|` over completed-trajectory samples and takes one update-level threshold; `cand_start + chosen` corresponds to the stored candidate, and `PASS_FEATURE` agrees with the policy module's definition. The mask enters the minibatch through `RolloutBuffer.gather` and is multiplied only onto the clipped PPO surrogate; the critic MSE, entropy, reference KL and hidden/finish auxiliaries still use all samples. The cases of no samples and all samples filtered out are handled in a defined way; configuration validation, checkpoint/resume, and the existing unit and tiny integration tests cover the feature. The current evidence therefore favors an **adverse effect of the changed objective**, and it cannot yet be attributed to a confirmed code bug.

The following are testable hypotheses, none of which is proven by the current metrics alone:

1. **Forcing all passes to be kept changed the composition of policy samples.** Passes went from 34.55% of control samples to 69.51% of filtered samples; non-pass actions were kept at only 19.97%. If many passes are the only legal action, their policy gradient is near zero but they still enter the denominator of the kept samples; if they are optional passes, they are strongly reweighted. We need to record "forced / optional pass" and the effective gradient of each separately to tell which one is at work. The smallest follow-up control can limit the keep rate of optional passes in a new training run, instead of modifying the run archive directly.
2. **Selecting large-magnitude GAE changed the update scale.** The surrogate is divided by the number kept, and the chosen samples are the tail of `|GAE|`; meanwhile the policy gradient is about 2.0 times, approximate KL about 1.4 times, and clip fraction higher, with critic metrics staying about the same. A larger policy step, or chasing high-variance returns, may hurt performance on the fixed DanLM. A new equal-budget control can lower the filter arm's policy LR, or use the full sample count as the surrogate denominator, to separate the selection effect from the step-size effect; this is not a confirmed fix for this run.
3. **Selection and normalization use different bases.** Selection uses the update-level raw `|GAE|`, but the minibatch mean/standard deviation are computed over **all** samples before the mask is applied. Unkept samples therefore still affect the standardized values of kept samples, and the sign of a few kept samples may even flip relative to the raw GAE. This is indeed how the code behaves; this round has no raw GAE distribution, so the flip frequency cannot be quantified and the degradation cannot be attributed. The smallest diagnostic test is to make the filtered samples change the mean in a synthetic minibatch and assert that the current kept surrogate changes with it; if a change is wanted, first decide whether the target is a full-sample baseline or a kept-sample baseline, then run a separate ablation.

Data sources: `../experiments-results/cfg/{control,filter}.json`, `../experiments-results/runs/{control,filter}/run/metrics.jsonl`, `../evals/{control,filter}/*/development.json` (all archived under `.work/overnight-20260924/` in the main checkout); the implementation sources are this worktree's `train/ppo.py`, `train/rollout_buffer.py` and `tests/test_ppo.py`. This report did not modify them.


## Main-agent supplement: independent endpoint evaluation

The filter arm's final checkpoint is confirmed to have completed 4,501.02 seconds and 1,137 updates; the control arm
completed 4,500.98 seconds and 1,153 updates. The development-set result of the filter arm's true endpoint is −2.3033;
the −2.2795 above is an intermediate snapshot and cannot be called the training endpoint.

With both arms frozen, 4,000 DanLM same-deal pairs were evaluated with seed `2026092477`, which took no part in selection. The filter arm alone has 3,997 scorable pairs and the control 3,998; keeping only the 3,995 pairs valid for both, filter minus control is **−0.24894 levels/round**,
with a 95% interval of **[−0.28761, −0.21164]** from 5,000 whole-pair resamples.
The paired-deal win rate falls by **3.529 percentage points**, 95% interval
[−4.355, −2.728] percentage points. The raw legs and exclusions are saved in the main checkout at
`.work/overnight-20260924/final/filter-final.raw.json.gz`,
`control-best.raw.json.gz` and `filter-v-control-paired.json`.

This independent result confirms that this set of strength-filter parameters is worse than the equal-budget control. The default remains off,
this filter weighting is not recommended as a stronger model, and no further training budget is added.
The mechanism explanations remain the hypotheses to be tested listed above, and this failure cannot be generalized to all advantage-weighting methods being ineffective.
