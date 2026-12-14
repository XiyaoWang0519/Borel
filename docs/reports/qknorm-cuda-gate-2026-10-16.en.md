[中文](qknorm-cuda-gate-2026-10-16.md) | **English**

# Q/K norm 16: isolated CUDA and full actor loss validation (2026-10-16)

Status: **CPU and L40S CUDA validation both passed; isolated job 7937 has completed.**
The user authorized isolated validation and explicitly did not authorize starting training. No training entry point or resume script was run, and no migrated
checkpoint was written; the independent Adam step acts only on a throwaway in-memory copy.

## Identity and scope

This reuses the qk-both u94488 from the [offline norm and Adam check](qknorm-plasticity-2026-10-16.en.md):
checkpoint SHA256 `a4bed2bfb4c3b8c1382a8ed5604e8e797307a37ea2088523dffb1243de6a58bd`;
the target is a per-head joint weight/bias norm of 16, Q/K scaled together, V kept; Adam `m/a`, `v/a²`,
with step/lr/eps kept. Actual model source SHA256
`8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`.

Entry point: [bench/qknorm_cuda_gate.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_cuda_gate.py). Both locally and on the server,
the source identity of the actual model/loss/auxiliary heads/merged-snapshot implementation was checked. The server uses a separate source copy,
taken from the verified qknorm implementation; neither the production source nor runs/main was changed.

## How the full actor loss is validated

It calls the owning implementation `HistoryTrainer.minibatch_loss`, with a fixed batch adapter supplying the inputs, actions, hidden-card training labels, returns, advantages and response/outcome
labels of the original rank1 fixture. **It does not call the HistoryTrainer constructor, run, learn or environment sampling.** The critic uses
checkpoint weights but is frozen; backward runs only on the actor's policy_total.

The actor total loss is checked term by term as PPO surrogate − entropy coefficient × entropy + response
coefficient × response_loss + aux coefficient × (next + belief + outcome).
Each of three scenarios is tested with grouped-default, grouped-math and scalar-default, giving 9 original/migrated comparisons:

- stored: keeps the old fixture's behaviour logp; this is historical off-policy input and cannot be treated as a current on-policy batch.
- ratio_one: replaces the old logp/behaviour logp with the current original model's logp on the fixed actions,
  to test the numerical path at ratio≈1; actions, advantages and labels still come from the historical fixture.
- ratio_clipped: on top of the previous one, applies a ±.3 log-ratio according to the advantage sign, explicitly covering the
  PPO clipping branch; it is a synthetic numerical diagnostic, not a new training sample or target.

Each comparison checks that loss/gradients are finite, the total-loss decomposition, gradient consistency after the coordinate transform across the before/after scaling, and the
default/math/scalar comparison. The full actor's native grad_clip=10 is compared with an FP64 full-gradient-norm
reference; the same gradient vector is also scaled to norm 20 to verify that clipping actually triggers and converges to 10.
After restoring the normally clipped gradient, one Adam step is run independently on each original in-memory copy, checking that parameters/moments
are finite and the step increases by exactly one; these steps are not chained and the updated weights are not saved.

The forward thresholds stay at max log-prob difference 1e-4, max TV 1e-4 and 0 argmax flips; the full-loss difference
threshold is 1e-4 + 1e-5 × |reference total loss|, and the global relative gradient error threshold after the coordinate mapping is 1e-3.

## CPU pre-checks completed

PyTorch 2.14.0 / CPU: forward on the 328 rows of the original fixture and the 576 new rows saved earlier;
the full-loss, gradient, clipping and one-shot Adam checks for 3 ratios × 3 paths all passed.
The historical fixture's ratio deviation is large: the maximum deviation from 1 is about 11.68 and the clip fraction about .457;
ratio_one gives 0 and ratio_clipped gives 1, showing the tests really cover different PPO branches.

The original full gradient norms for grouped-default are about 3.08706, 2.63628 and 1.56660; the normal
threshold of 10 does not trigger clipping. The deliberate norm-20 stress check verifies the clipping path separately, and it must not
be described as large gradients arising spontaneously in the original batch.

The learner plus the **13 resident historical snapshots** in the checkpoint were also checked with the actual weights; each snapshot
is scaled by its own per-head norms, without modifying the checkpoint population. The maximum log-prob difference between merged and per-identity
inference is 4.58e-5 before scaling and 6.10e-5 after; the difference of the merged path before versus after scaling
is 4.58e-5; all pass the 1e-4 threshold. The snapshots have no optimizer state, only independent weight scaling;
this is not a migration procedure wired into the production population. The snapshot/graph tests use fixed-seed synthetic tensor inputs and real checkpoint weights, and cannot be taken as evidence on real games or a production cache migration.

CPU does not run CUDA graphs; CPU results do not substitute for CUDA results.

## GPU jobs and limitations

7936: a single-card diagnostic with a 15-minute cap hit an uncorrectable ECC error in the matrix-multiply stage of the health check, and
no model validation ran. This failure is an allocated-card health problem, not evidence that the model passed or failed.

7937: a bounded retry reserving at most 2 GPUs × 15 minutes; each allocated device is checked in turn, and only one
healthy card runs the diagnostic (600-second timeout on the model script). The first failure's artifacts are archived separately.
At the 2026-10-16 19:05 America/Toronto check it was queued for Resources, and the scheduler's estimate was a start at
20:29; that was the scheduling estimate at the time. The job then got resources earlier, completed, and exited with code 0. Of the two allocated cards, one was healthy and one had an ECC fault, and the model ran only on the healthy card. No existing main-line or monitoring job was cancelled, resumed or changed.

CUDA completed the full-loss comparison above, default and math, scalar-private, the actual historical
snapshot merge, and private CUDA graph capture/replay. The grouped learner's private attention keeps the math fallback; for scalar-default, the backward node confirmed it actually went through efficient SDPA. On the finite inputs above both gradients are normal, which is no basis for removing the math fallback.

DDP, multiple PPO updates, GAE/labels from real
new rollouts, a production cache migration, long-run stability and playing strength are outside the scope of this evidence.

<!-- CUDA_RESULT_BEGIN -->
**Job 7937 CUDA validation passed.** This conclusion rests on a cross-check of the complete gate.json, exit code 0, the script SHA, finite values and the 9 full-loss records.

Environment: 2.11.0+cu128 / NVIDIA L40S; only one allocated card that passed the health check was actually used.

- 904-row forward: max log-prob difference 3.05e-05; zero flips of the preferred action.

- 9 full actor loss comparisons: max total-loss difference 4.77e-07; max relative global gradient error after the coordinate mapping 3.24e-06.

- default/math/scalar gradient comparison: max global relative error 7.62e-06.

- Native norm computation, normal clipping and the deliberate norm 20→10 stress clipping all passed.

- The one-shot Adam check on each of 18 independent in-memory copies passed: parameters/moments finite, step increased by exactly one; no chained updates and no new checkpoint saved.

- learner + 13 historical snapshots: after migration, the max merged/reference log-prob difference is 6.1e-05; the merged path's difference before versus after migration is 4.58e-05.

- private CUDA graph: capture 1, hit 1, max log-prob difference 0.

- The original checkpoint SHA and the base actor weights were preserved; this passing conclusion still does not represent DDP, full PPO training stability or a playing-strength gain.

- stored full gradient norm: original 3.08707 → migrated 3.08707; normal clipping coefficient 1.

- ratio_one full gradient norm: original 2.63628 → migrated 2.63628; normal clipping coefficient 1.

- ratio_clipped full gradient norm: original 1.5666 → migrated 1.5666; normal clipping coefficient 1.
<!-- CUDA_RESULT_END -->

## Local artifacts and retrieval

`.work/qknorm-cuda-gate-2026-10-16/` holds the CPU `gate.json`, log, diagnostic script bundle,
submission records and the original source SHA. The actual results of 7937 were downloaded by a bounded retriever, which exited normally after confirming a pass by checking the gate, exit code, script SHA, finite values, record counts and graph capture/hit;
the retriever does not submit, restart or cancel any job.
The Slurm accounting database was unavailable at the time, so no sacct runtime statistics were obtained, and actual GPU hours are not inferred from them.
`.work` is ignored local evidence, not a portable dependency.
