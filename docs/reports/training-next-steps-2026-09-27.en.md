[中文](training-next-steps-2026-09-27.md) | **English**

# Training Plan After T7: Conclusions of the Codex and Fable Discussion

Recorded: 2026-09-27, Toronto time.

Status: the user asked to save the discussion and state the next steps; this change only updates documents. The experiments below are not yet prepared or started, and the budget and duration are not yet decided.

Update: steps 1 and 2 are done, and step 3 is ready but not executed; see the [frozen protocol](history-budget-protocol-2026-09-27.en.md).

How the discussion was held: Codex and Claude Code's `claude-fable-5-1` exchanged three rounds, all with `--effort high`. Both sides read materials and analyzed existing results read-only, and implemented no training changes.

The [full three-round discussion](codex-fable-training-discussion-2026-09-27.en.md) keeps both sides' original text and later corrections. This file is a summary for execution preparation and updates the [earlier exploration roadmap](exploration-roadmap-2026-09-26.md).

## Three comparisons recommended to keep

All arms keep T7's B recipe: start from random initialization, PPO plus an auxiliary loss for predicting opponents' public responses, two PPO epochs. Apart from the listed variables, the model, learning rate, reward, GAE, training population, and action set stay identical.

| Arm | Entropy coefficient | Random-exploration epsilon | Question to answer |
|---|---:|---:|---|
| Control | 0.01 | 0 | How the current B recipe performs at the same budget |
| Stronger exploration bonus | 0.03 | 0 | Whether raising policy entropy improves playing strength |
| Small random exploration | 0.01 | 0.02 | Whether widening the actual sampling coverage improves playing strength |

Three new paired training seeds per arm, nine training runs in all. The seed numbers, the per-run collected-decision budget, and the checkpoint positions should be explicitly frozen in the preparation phase; these specific values have not been chosen at present.

- Automatic entropy targets and epsilon 0.10 are deferred. That fixed entropy gives no gain does not rule out automatic entropy; it only lowers its priority.
- If a fourth experiment is added, the priority is to extend the three existing B endpoints by equal amounts with the original recipe, testing whether they are still improving slowly. It is a continued-training experiment of three lineages, not extending only the best model.
- Forked rollouts are left to the next stage, first comparing the variance of the training target, action ordering, and compute cost. All policies that continue playing may still only access their own legal information.

## Immediate next steps

**First prepare and verify an executable experiment list.** The existing implementation and archives provide a basis for preparation, but they do not prove that the new nine training runs can be launched directly.

1. **Verify the code and resume conditions.** At the time of recording, the main workspace was at `14d146e` and the exploration worktree at `9f16759` with a clean tree; the epsilon implementation is still on the exploration branch. Decide the single source version for the formal runs and check whether integration is needed. The three original B endpoints should each bind their own checkpoint, source archive, configuration, optimizer, population, and sampling-device records. The source archive verification has passed; actual resumed running has not been verified.
2. **Freeze the experiment protocol.** Make explicit the seeds of the nine training runs, the sole variable, the collected-decision budget, the final checkpoints, the development deals, and the full-match seeds. With the control as the reference, declare two primary comparisons in advance; the multiple-comparison issue and the limit of only three training seeds should be reported. Keep the fixed endpoint as the main result, with mid-run checkpoints only as pre-declared diagnostics.
3. **Complete short validation and compute measurement.** In the later implementation stage, verify default behavior, the combination of the auxiliary loss with epsilon, probability recording, and checkpoint resume. Short cloud tests must count against the new budget, measuring full-update throughput, GPU memory, and CPU quota under actual concurrency. The existing `--profile-collection` can be used for separate diagnosis; synchronous timing changes the speed, so formal throughput should be measured with diagnostics off.
4. **Decide cost, duration, and stopping conditions.** From measured throughput, estimate the cost of training, evaluation, startup, and wrap-up, and list whether continued training of the three original B lineages is included. The old T7 budget of $6 belongs to a finished experiment and is not authorization for the new experiments.
5. **Train and evaluate under the frozen protocol.** Later execution keeps the full public history, FP32, and all legal actions. The MLP continues to serve only as an evaluation baseline. Download and verify the models and logs, finish resource wrap-up, then report the paired results at the fixed endpoints.

This archive did not execute any of the above implementation steps, and did not change code, merge branches, run tests, or start cloud resources.

## How to compare and read results

- The method screen uses the same all-seat collected-decision budget, and also reports independent learning rows and optimizer steps. Playing strength at fixed compute time is a separate resource-efficiency result; the two answer different questions.
- The four-seat total decisions and the learner-side sample count must not be mixed. Three seeds, two seat-swapped deals, and multiple checkpoints must not be merged and counted as more independent training seeds.
- The primary metrics are net levels on the same seat-swapped deals and full-match win rate, with the main evaluation still using argmax. Extra random exploration is off; sampled evaluation is only a separately declared diagnostic.
- Low entropy appearing together with a plateau is not causal proof. A rise in entropy, a change in critic explained variance, or a change in importance weights cannot alone prove that exploration works or that returns are damaged.
- Extending the three B endpoints with the same recipe can only describe the training slope of those lineages. The new B control's checkpoint at a similar cumulative budget can help judge reproduction, but the difference itself cannot separate seed fluctuation from environment change.
- The final test set stays sealed; one must not pick endpoints from mid-run development results and then call it independent final validation.

## Evidence supporting these arrangements

| Observation | Effect on the arrangement | Evidence and limitation |
|---|---|---|
| T7's B−A is +0.294 levels/round, interval about [−0.044, +0.601]; C−B is −0.158, interval about [−0.346, +0.041] | Use B as the base for now; lower the priority of explicitly connecting C | [T7 results](history-response-results-2026-09-27.md); only three training seeds, not yet a definitive mechanism conclusion |
| In the last 100 updates of the old recipe1, entropy coefficient 0.01 gave mean entropy about 0.203 and 0.03 about 0.561; the playing-strength gain is unclear | Recheck the fixed-entropy intervention first, then decide whether to invest in automatic entropy | [Recipe1 report](history-recipe1-2026-09-26.md) and its `arm-L/train/metrics.jsonl`, `arm-E/train/metrics.jsonl`; old single-epoch, single-seed recipe |
| Mean collect/learn seconds over the last 100 updates of the three T7 B runs are 4.028/0.959, 3.794/0.881, 3.808/1.210 | Sampling takes about 76%–81% of the sum of the two, so analyze the sampling side first | `.work/history-response-speed-2026-09-26/seed-*/local/results/arm-B/train/metrics.jsonl`; no detailed stage analysis was run this time |
| T7 has about 2 million total decisions; one later stage of B11 is estimated at about 165 million decisions as 1,262×2,048×64 | Raise the priority of measuring the slope of longer training | [B11 report](stage-b-live-exploiter.md) and `train/configs/b11-main.json`; the estimate is not the full lineage total, and the training routes differ, so one cannot assert that only the training amount differs |
| All three T7 source archives pass the archive SHA and the internal hash check of 191 source files, and the identities match their manifests | Continued training with the original recipe has a traceable source basis | Source identity `d730650da1edd3ad360e1d9bb1babc798772fcf4296e6726b81c01875b8700dd`; an actual resume preflight is still needed |

Performance work should first locate history assembly, inference batches organized by policy identity, KV append, and device synchronization. The size of any new speedup has not been measured; the [same-machine measurement](history-device-placement-2026-09-26.md) of existing CPU/GPU combinations applies only to the hardware and concurrent load of that time.

## Disagreements kept

- Fable favors extending training more, considers the epsilon arm to have the lowest information value, and leans toward cutting it first when the budget is tight.
- Codex is willing to keep epsilon 0.02 as a low-cost screen on the existing implementation, while accepting raising the original-recipe extension experiment to equal priority.
- Both agree that the lower learning weight of rare random actions caused by importance correction cannot be treated directly as a bug; the failure of the existing epsilon recipe only negates the benefit of that specific recipe.
