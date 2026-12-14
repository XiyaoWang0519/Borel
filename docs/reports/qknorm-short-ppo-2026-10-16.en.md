[中文](qknorm-short-ppo-2026-10-16.md) | **English**

# Q/K norm 16: isolated short full-PPO A/B (2026-10-16)

Status: **isolated job 7939 has finished: both arms ran 120 full updates and were numerically stable; no improvement in history sensitivity was seen.**
The scope of this test is the multi-step stability and history sensitivity of the original qk-both versus norm 16 / Adam moment migration;
it does not change the main line, start long training, or auto-resume. It follows the [CUDA full actor loss gate](qknorm-cuda-gate-2026-10-16.en.md).

## Design fixed in advance

- The same qk-both u94488 / 6,192,365,568 decisions parent, SHA256
  `a4bed2bfb4c3b8c1382a8ed5604e8e797307a37ea2088523dffb1243de6a58bd`.
- control: original weights, original Adam state; norm16: only the learner's per-head Q/K weight+bias
  joint norm is rescaled once to 16 at the fork, with Adam `m/a`, `v/a²`; the shared step, lr, eps, V and critic are kept.
  No per-step renormalization, and no separate hard cap on later norms or temperature.
- The initial history snapshot pools of the two arms are bit-identical, with no separate migration of the resident opponents/partners; new snapshots continue to be generated from each learner under the
  original snapshot_updates=2. This avoids mixing in extra surgery on the initial opponent pool.
- Two independent processes resume from the parent with the same RNG, population RNG, sampler and environment seeds.
  After the actions diverge, the rollouts diverge; we do not claim identical trajectories throughout or strictly paired deals.
- **Each arm has at most 120 full PPO updates**, run in sequence on the same healthy L40S. world_size=1,
  with the original per-rank configuration of 128 env × 64 steps, 2 epochs, 8 minibatch matches; the nominal count per arm is
  983,040 decisions, and the report uses the actual counts. The effective batch is 1/8 of the original 8-rank run,
  so this is a single-rank short-horizon stability screen and cannot replace production multi-rank validation.
- The original FP32, math fallback, page-span, paged cache, merged snapshot inference,
  auxiliary heads, reward/GAE, learning rate, entropy and population rules are kept. No new imitation, old MLP
  training data, extra supervision, or reference-policy regularization.
- At most 2 GPU × 40 minutes are reserved; after per-GPU health checks only the same healthy GPU is used; each arm has a 900-second hard
  timeout and the whole job 40 minutes, with no requeue and no resubmit. On timeout/non-finite values, the failure evidence is kept as is.

## Checks and stop conditions

Entry point: [bench/qknorm_short_ppo.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_short_ppo.py), which calls the real
`HistoryTrainer.update()` (collect, full actor/critic loss, GAE, PPO epochs,
Adam, snapshot, prune), without using the long-run orchestrator.

For each minibatch, the native actor norm before and after clipping is recorded and checked against the FP64 norm; after each full update
the actor/critic parameters and Adam state are checked to be finite, and the PPO KL, clip fraction, entropy, each
auxiliary loss, memory, Q/K norm, temperature and net tangential update are recorded. Stop on non-finite values, a clipped result that does not meet the threshold,
a source-identity mismatch or any other anomaly, without relaxing the gates and continuing.

At updates **0 / 30 / 60 / 120**, on a frozen CPU copy, the original fixture and the three previously fixed
new sample groups (328+576 rows) are measured. The independent calibration rows of the same fresh-control give the
history-output mean at each time point; the remaining environment rows measure the KL, TV, argmax and fusion changes under mean/zero replacement,
as well as each head's entropy, BOS/deal-level mass, query similarity and Q/K spectrum.
These samples and labels do not enter the PPO buffer; the probes do not update weights. They measure the history-output
sensitivity on fixed inputs, not the full-match FULL/ROUND or the cross-deal adaptation gain.

A single continuation seed, with no significance/equivalence or playing-strength conclusion. An increase in sensitivity may also be
noise or degradation, and must be judged together with loss/KL/numerical stability. The hard stability gates are whether all 120 updates complete and
whether all weights/moments/gradients are finite; the other metrics report the actual trajectory, without picking
a peak afterwards to declare the fix a success.

## Isolation and evidence

The server path is `experiments/qknorm-short-ppo-2026-10-16/`, separate from main, the three-arm qknorm
long training and the CUDA gate. The source is copied file by file according to the parent's frozen identity and
its SHA verified; the extra runner/probe scripts are recorded with SHA in a separate kit.
No source implementation was changed and no source/engine identity was bypassed; a verified copy of the same compiled engine extension was used.

Only endpoint checkpoints are saved in that directory, marked `isolated_diagnostic`, with the parent SHA, migration
and hard-budget markers; the main-line latest is not updated, and nothing is automatically adopted as an entry point for later long training.
The local `.work/qknorm-short-ppo-2026-10-16/` keeps the kit, submission/source records, raw results and analysis.
`.work` is ignored local evidence, not a portable dependency.

Local numerical tests of the migration and the clipping observer: 9 passed; this is protection-scope and instrument validation,
and does not replace the full PPO run results.

<!-- SHORT_PPO_RESULT_BEGIN -->
## Measured results and conclusion

**Job 7939 finished with exit code 0; both arms passed the short-horizon numerical stability checks, but there is no evidence of improved history sensitivity.** The norm adjustment increased the size of the actual parameter-direction updates, but has not made the query show more state dependence; this is no basis for merging into the main line or starting long training.

### Run integrity

Both arms went from u94488 to u94608, each completing 120 full PPO updates and 983,040 all-seat decisions. The initial config, parent/source identity, Torch/sampler/population RNG digests and the post-resume snapshot pool are identical. Of the original checkpoint's 13 resident snapshots, the native resume/prune discards the old match assignments and keeps only 4 eligible snapshots; the acting-weight SHAs of these 4 initial snapshots match one by one across the two arms, and norm16 did no surgery on them. Later snapshots were generated naturally under the original rules.

The two arms' actual trajectories differ, so learner rows, samples and optimizer steps are not exactly the same; this is not a fixed replay batch, and the two training trajectories should not be treated as paired row by row.

| Metric | control | norm16 |
|---|---:|---:|
| Full updates | 120 | 120 |
| All-seat decisions | 983,040 | 983,040 |
| learner rows | 585,898 | 584,613 |
| Completed-trajectory training samples | 583,396 | 582,017 |
| actor/critic Adam steps | 3,604 | 3,472 |
| actor pre-clip global norm, mean | 1.1806 | 1.1649 |
| actor pre-clip global norm, max | 8.7519 | 5.6503 |
| Native gradient-clip trigger rate (threshold 10) | 0% | 0% |
| PPO approx KL, mean / max | 0.01371 / 0.03794 | 0.01267 / 0.03149 |
| PPO ratio clip fraction, mean | 8.95% | 8.41% |
| action entropy, mean | 0.43816 | 0.45046 |
| Reconstructed full actor loss, mean | 0.50612 | 0.51069 |
| CUDA peak allocated | 1.756 GiB | 1.818 GiB |
| CUDA peak reserved | 4.631 GiB | 4.967 GiB |
| allocation retries | 0 | 0 |

The weight and Adam-state checks over 240 updates and the 7,076 actor-minibatch clipping observations all passed; the FP64 raw norms agree with the native returned norms to the preset tolerance, and the clipped norms all meet the threshold. The full loss mean is reconstructed linearly from each update's native component means and fixed coefficients, not a separately written training objective. The data of the two arms differ, so a lower loss/KL does not mean better playing strength or training benefit. After reloading the endpoints locally, the actor, critic and Adam tensors are all finite, and carry the isolated_diagnostic / not_mainline / no_automatic_continuation markers.

### Direction updates and representation

Median over updates, per head, of the net tangential parameter update / current joint parameter norm: for Q, control 0.00039901 and norm16 0.00286654 (about 7.18×); for K, 0.000610023 and 0.00290638 (about 4.76×). These are the net changes over multiple optimizer steps within each update, and cannot be taken as a single-step gradient or a causal multiple on the same data.

At the norm16 endpoint, each head's joint Q norm is 16.009-16.146 and K is 16.005-16.043. They did not quickly climb back to the original about 20-114; the maximum effective logit scale over the whole run is 10.373 for control and 10.327 for norm16. On fresh-control, the median per-head query cosine at the norm16 endpoint is still about 0.998908-0.999982, with no obvious breaking of collinearity. The change in the global Q/K SVD at update 0 includes the mechanical effect of per-head rescaling, and cannot be taken as recovery through learning.

### Fixed-sample history sensitivity

The table below is the mean-replacement TV over the independent test environments of three fresh data groups, 144 rows per group, 432 rows in total; the mean at each time point is calibrated only from another 48 rows of fresh-control. All time points are shown as planned, with percentages being action-distribution TV × 100. It measures the content sensitivity of the history-read output, and a higher TV by itself does not mean more correct decisions.

| Full updates | control mean-replacement TV | norm16 mean-replacement TV |
|---|---:|---:|
| 0 | 1.1781% | 1.1781% |
| 30 | 1.1761% | 0.9937% |
| 60 | 1.2945% | 1.1584% |
| 120 | 1.2946% | 1.1614% |

At the endpoint control is 1.2946% and norm16 is 1.1614%; the changes from their respective starts are +0.1165 and -0.0167 percentage points. The descriptive difference in change is -0.1332 percentage points, a direction that does not support increased sensitivity; no training-seed inference or equivalence test was done, so it cannot be used to declare the method harmful.

Mean KL under mean replacement: control 0.002048 → 0.002378; norm16 0.002048 → 0.001712. The endpoint argmax change rate is about 0.926% for control and 0.463% for norm16.

The endpoint mean TV with the history-read output zeroed is still much larger: control 21.85%, norm16 19.07%. This is consistent with the earlier view that the shared part/bias carries more of the policy's role; it cannot be pinned to the root cause in any one module, nor does it prove that cross-deal history has no value.

The original fixture and each fresh group's per-head entropy, query cosine, mean/zero-replacement KL/TV/flip rate, branch scale and fusion change are all saved in the four-time-point probe JSON; no temporary peak was taken as the endpoint result.

### Limits of the conclusion and follow-up

This round completed a single-rank short-horizon stability screen, and also confirmed that parameters that turn more easily did not automatically bring a stronger dependence on history content. It did not prove long-horizon gains, production 8-rank stability, cross-deal adaptation or a change in playing strength. The recommendation is to keep it for now as an isolated candidate; the next evidence should turn to the history value in full-match FULL/ROUND and to localizing the read/fusion content signal, rather than continuing to long training just because it is numerically stable; none of this follow-up work was started this time.

The main-line source, the parent checkpoint and the existing jobs were not changed; at the end the existing 7925/7935 were still PENDING, and the short-horizon 7939 had exited with no successor.

### Endpoints and raw evidence

- control endpoint SHA256: `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7`.

- norm16 endpoint SHA256: `64d3fbd56bb7ea6968a4a54b3b7fd06f9d505c844920b2aa7c8636e4bcb22bdb`.

- runner SHA256: `7515f22ff88390851ed1ee0fa9bbb7ae72cff85fa057838773acc22ed2f1d2a1`.

The local `.work/qknorm-short-ppo-2026-10-16/remote/` keeps the full raw metrics, diagnostics, four-time-point probes, source preparation/kit identity, health checks, job exit and the two endpoints; `summary.json`, `validation.json` and `evidence-manifest.json` keep the independent summary and validation. The mere existence of `.work` files was not used in place of the key numbers and identities in this portable report.

Recomputation entry point: [bench/qknorm_short_summary.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_short_summary.py):

```sh
python3 bench/qknorm_short_summary.py \
  --root .work/qknorm-short-ppo-2026-10-16/remote \
  --output .work/qknorm-short-ppo-2026-10-16/summary.json
```
<!-- SHORT_PPO_RESULT_END -->
