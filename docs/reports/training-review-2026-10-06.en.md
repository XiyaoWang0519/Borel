[中文](training-review-2026-10-06.md) | **English**

# Main-line long-run metrics review (2026-10-06)

Read-only check; no training or evaluation job was adjusted, restarted or added. The observation time is about Toronto time
2026-10-06 01:23. The run status is a snapshot at that moment.

## Current run

- Max-Velocity's `gz-main`, SLURM job 4611, RUNNING; this segment uses 2 GPUs and 8 ranks,
  128 tables per rank, 1,024 tables globally, 65,536 decisions per update.
- The metric extraction endpoint is u33244: 2,178,678,784 decisions. The u20264 starting point is 1,328,021,504;
  this segment added about 850.7M. During the check u33222 → u33244, so the task was indeed advancing.
- The wall-clock average of the last 100 updates is about 4.82 seconds/update, i.e. 13.6k decisions/s.
  u31900–32000 took about 3.61 seconds/update; the current two-card configuration is slower, and one cannot infer from this that model learning has degraded.
- At sampling time the checkpoint had been written about 67 seconds earlier; sampled GPU memory is about 8.3–10.0 GiB per card,
  with utilization fluctuating between the sampling and learning phases; remaining disk is about 1.06 TB.
- The current segment stops training at about 03:22, reserving save time for the job time limit at 03:47 (Toronto time).
  The script is designed to resubmit according to available GPUs after finishing the segment; this is the configured intent and does not guarantee that the next segment is allocated immediately.
- The next 500M milestone target is about 2.328B, which at the current speed needs about 3.05 more hours of effective training,
  not counting queueing and save delays when switching segments. `gz-watch` is currently PENDING, and an evaluation not yet produced cannot be treated as a result.

Current configuration: 4 layers, width 128, 8 heads, full history; PPO 2 epochs, constant learning rate 3e-4,
entropy coefficient 0.03, epsilon=0; three auxiliary heads next/belief/outcome, coefficient 0.1.
The training pool keeps the 4 most recent snapshots, snapshot_updates=2, archive_every=0.
This is a recent self-play pool, not a broad opponent archive covering the whole training history.

## Strength curve

The DanLM metric is the average net levels gained per deal with the two sides swapping seats; the closer to 0 the stronger, and it is not a win rate.
The early points come from the indexed strength-summary; for m1 the local raw JSON was rechecked.

| Checkpoint | Cumulative decisions | Net levels per deal vs DanLM | 95% CI |
|---|---:|---:|---|
| u2623 | 171.9M | -2.045 | [-2.077, -2.012] |
| u4902 | 321.3M | -1.957 | [-1.989, -1.924] |
| u9989 | 654.6M | -1.729 | [-1.765, -1.694] |
| u15094 | 989.2M | -1.558 | [-1.594, -1.521] |
| u20264 / m0 | 1,328.0M | -1.356 | [-1.393, -1.317] |
| u27900 / m1 | 1,828.5M | -1.151 | [-1.189, -1.113] |
| u33244 / current | 2,178.7M | not evaluated | — |

The win rate of m1 for the team that finishes first against DanLM is 27.68%, and m0 is about 24.1%, an increase of about 3.6 percentage points.
3,998/4,000 deals were actually scored, 2 deals with mirror failures were excluded; candidate mapping differences remain.
So the curve is a result under the current adapter, and one cannot claim the adapter is completely error-free; there is no deal-by-deal paired difference,
so no paired confidence interval for m1-minus-m0 is fabricated here.

Independent cross-validation: the server's existing evaluation shows m1 against m0 +0.278 [0.217, 0.336];
against V1T-linux it improved from m0's -0.9445 to m1's -0.733 [-0.775, -0.693],
both points on 4,000 deals. m1 against B11 +1.166 [1.016, 1.316].
The progress is not reflected against just one opponent, but it is still clearly behind DanLM and V1T-linux.

Marginal returns: u9989→u15094 about +0.051/100M, u15094→u20264 about +0.060/100M,
u20264→m1 about +0.041/100M. The last stretch slowed down, with a clear gain still; the three intervals
include recipe/platform changes, so they should not be fitted into a stable scaling law or extrapolated to a catch-up date.

**2026-10-06 correction of the basis:** search-distillation-plan-2026-10-06.md writes the training amount near m1
as 2.1B; according to milestone.py and the global count, m1/u27900 is 1.8285B,
and 2.1B is closer to the online progress after that. Estimates in that plan such as "train one more day" should be recomputed and must not be cited directly.
The original plan is kept as a historical record and is not silently rewritten in this read-only review.

## Training diagnostics

Each column is the arithmetic mean of the 100 updates before the endpoint. Loss/gradient metrics of multiple ranks come from rank 0,
not a weighted summary over all ranks; the global decision count is the merged count. The sampling distribution changes with self-play,
and these numbers are not scores on a fixed validation set.

| Metric | u9989 | u15094 | u20264 | m1/u27900 | u33244 |
|---|---:|---:|---:|---:|---:|
| Policy entropy | 0.445 | 0.432 | 0.419 | 0.403 | 0.385 |
| Critic explained variance | 0.683 | 0.697 | 0.707 | 0.710 | 0.724 |
| Value loss | 1.127 | 1.100 | 1.100 | 1.098 | 1.052 |
| PPO approximate KL | 0.00494 | 0.00586 | 0.00485 | 0.00641 | 0.00654 |
| Clip fraction | 4.73% | 5.26% | 4.67% | 5.58% | 5.73% |
| Actor grad norm | 0.249 | 0.376 | 0.385 | 0.425 | 0.434 |
| Encoder grad norm | 0.00193 | 0.0611 | 0.0596 | 0.0604 | 0.0567 |
| Critic grad norm | 3.08 | 3.83 | 4.57 | 5.94 | 6.53 |
| Response accuracy | 76.0% | 76.3% | 76.4% | 75.9% | 76.3% |
| Next type accuracy | — | 74.5% | 75.1% | 74.8% | 74.9% |
| Next cards exact | — | 53.6% | 53.5% | 52.9% | 53.0% |
| Belief loss | — | 0.923 | 0.909 | 0.892 | 0.876 |
| Belief baseline | — | 1.039 | 1.041 | 1.041 | 1.037 |
| Outcome MSE | — | 3.758 | 3.681 | 3.653 | 3.598 |
| Outcome baseline | — | 5.333 | 5.345 | 5.223 | 5.199 |

- **The optimization process is stable.** KL/clip show no sudden change and entropy falls slowly; no NaN/Inf was found in the numeric top-level
  fields of the 13k online history entries. This supports only that the logs read are normal, and cannot prove that all tensors / all ranks are free of anomalies.
  The entropy decline says the policy is becoming more concentrated, which does not directly prove the actions are better; the strength evaluation currently provides another piece of positive evidence.
- **The critic is keeping up.** Explained variance goes from about 0.68 to 0.72; this is not a "72% win rate" or
  "prediction accuracy". The continuing rise of the gradient norm is worth watching, but the value loss has not worsened. The current clip threshold
  is 10, and only 1 of the last 100 updates has an update-average critic norm above 10; one cannot infer from this average
  how often gradient clipping actually happens on minibatches.
- **The auxiliary heads are indeed learning predictable signal.** Relative to the baseline that guesses from the number of remaining hand cards, the belief advantage rose from
  0.116 to 0.160 nats per hidden card, and the current loss is about 15.5% lower. This is an improvement in probability mass,
  not an 84.5% card-guessing accuracy. The outcome error reduction relative to a constant prediction is about 31%, essentially flat recently.
- **The heads that predict plays have flattened.** Next type about 75%, full cards bits about 53%, response about 76%;
  the distribution of play types and passes may affect these averages, and they cannot be taken as "accuracy of predicting all complex plays".
- **The encoder's learning signal has clearly strengthened.** After adding the auxiliary heads the grad norm went from 0.0019 to about 0.06,
  consistent with adding auxiliary training objectives; a larger gradient by itself does not prove that the policy uses opponent habits across deals.
- **The self-play mean is not a strength yardstick.** mean_return near zero fits the zero-sum structure of both sides learning;
  round_gain summarizes the winner's level-up amount, not our net levels gained against an external opponent.
- **Throughput basis.** The denominator of history_ddp's global_decisions_per_sec is only the collect time.
  This report estimates the full update speed from the real wall-clock difference of update-epochs; it also has a timestamp quantization error from the
  roughly 10-second polling, so it is computed over a 100-update window.

## Judgment and next steps

The existing evidence supports continuing the long run already in progress; there is no reason to adjust the learning rate, add entropy or change the recipe immediately on these metrics alone.
What most needs supplementing is the fixed external evaluation at the next milestone, to confirm whether the roughly 350M decisions added after m1 translate into strength.
Next, watch whether the critic gradient keeps rising together with a fall in EV, a rise in value loss/KL, or a regression in strength.
Use of cross-deal history and long-term opponent diversity are still not resolved by these logs; a pool of the four most recent snapshots cannot replace those verifications.

## Sources and reproduction artifacts

- Current server: `~/guanzero/runs/main/segments/lr-main/{metrics.jsonl,manifest.json,latest.pt}`,
  `update-epochs.jsonl`, `milestones/*.json`, `gpu-4611.jsonl`.
- Locally reviewable snapshots and statistics: `.work/training-review-2026-10-06/`
  (`read_remote.py`, `remote.json`, `analyze.py`, `scalar-history.json`, `summary.json`, `plot.py`, `training-trends.png`).
- The three early segments read directly from `.work/longrun-u4902-2026-10-02/download/results/segments/main-u4902/metrics.jsonl`,
  `.work/aux-heads-2026-10-02/kits/full/download/results/segments/aux-full/metrics.jsonl`,
  `.work/lr-decay-2026-10-03/kits/main/download/results/segments/lr-main/metrics.jsonl`.
- m1 DanLM: `.work/velocity-milestones/m1-vs-danlm.json`; milestone counting rule:
  `.work/velocity-2026-10-02/bench/milestone.py`.
- [Historical strength curve](strength-summary-2026-10-04.md), [auxiliary head comparison](aux-heads-2026-10-02.md),
  [learning rate comparison](lr-decay-weight-avg-2026-10-04.md).
- Metric semantics check: `train/history_ppo.py`, `train/history_ddp.py`, `train/history_aux.py`, `train/history_rollout.py`.
  This checks the current local definitions and the remote manifest, and has not re-certified hash consistency against all the remote frozen source.

`.work/` artifacts are not committed and are not a portable dependency; this report does not claim a new causal training experiment or the latest model's strength.
