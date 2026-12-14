[中文](training-gradient-diagnosis-2026-10-13.md) | **English**

# Locating the non-finite gradient and diagnosing reduction waits (2026-10-13)

Status (wrap-up on October 14): job 7220 reproduced the FP32 gradient-norm overflow and exited; the operator-level root cause of the huge gradient is still undetermined.
The user asked to first locate the non-finite gradient, then continue optimizing the public history cache and the gradient-reduction wait;
use the existing cluster, no extra payment, no change to the mainline configuration.

## Existing evidence

[7215](training-stack-next-2026-10-13.en.md) exited at update 98 on the packed arm.
But the actor's large gradient norms already existed before packed was enabled:
warmup index 0 about 1.73e7, index 1 about 1.53e9, index 10 about 1.12e10; index 96 about 1.22e11.
In the same period the critic norm was around ten or so, and the loss, KL and other records do not directly expose a corresponding non-finite term.
These are per-update summaries; they cannot stand in for evidence from the failing minibatch, and they cannot prove that packed is unrelated.

The original exit condition checks the finiteness of the actor/critic norms returned by `clip_grad_norm_`,
so this one anomaly cannot distinguish a raw gradient NaN/Inf, a reduction overflow, or an FP32 norm overflow.

## Isolated diagnosis

- Reuse the existing frozen source / checkpoint and the page-span + packed AB/BA schedule of 7215,
  8 ranks / 1,024 environments; do not change the PPO objective, precision or training configuration.
- After the raw backward and before the reduction, and again after the reduction and before clipping, record gradient finiteness,
  actor/critic FP32 and FP64 norms, the maximum absolute value, and the parameter gradient with the largest magnitude.
- All ranks synchronize the fault signal through an extra collective; on an anomaly they stop and do not run the optimizer step.
- On the first local norm above 1e8 or the first non-finite value, recompute the same minibatch on the original parameters,
  recording the sources (policy, entropy, next, belief, outcome, critic, etc.) with autograd anomaly detection and per-loss autograd.grad; keep an isolated diagnostic fixture and restore the RNG from before the recomputation.
  The fixture is not a checkpoint from which mainline training can resume, and writes no mainline files.
- The reduction keeps the original arithmetic: gloo host-copy, sum, average by the number of real ranks; an extra barrier
  separates arrival waiting from the actual all-reduce, and records pack/D2H, wait, all-reduce, H2D/unpack.
  These synchronizations and diagnostics change timing, so no throughput improvement can be claimed from this instrumented run,
  and the wait breakdown is conditioned on the diagnostic overhead and is not the same as the share of pure communication in production.
- This round enables no new cache optimization and relaxes no existing numerical gate. Any later fix/optimization must be validated separately
  once the root cause has evidence; the existing negative result that packed gives no speed-up stays on record.

## Local verification

- Single-rank and two-rank CPU full-PPO-schedule smoke tests, 7 updates each, passed.
- Manually injected a finite 1e20 gradient: FP32 norm is Inf, FP64 norm is finite, classified correctly.
  After injecting NaN, a non-finite raw gradient is flagged on its own; not every anomaly is classified as numerical overflow.
- Python compilation and shell syntax checks passed. None of these checks proves that the GPU root cause has been reproduced.

## Job and evidence

Job 7220 requested the normal partition with 4 GPUs / 96 CPUs, a 35-minute hard limit, and a workload
timeout of 1,980 seconds. It checks each CUDA card first and uses only at least two passing cards and a job-private MPS.
After submission it was expected to start at 2026-10-14 03:47:06 UTC (Toronto October 13, 23:47:06),
and that time varies with scheduling. It does not reset GPUs, restart nodes or globally kill other processes.

Locally, `.work/stack-gradient-2026-10-13/` holds the diagnostic scripts, the CPU smoke tests and the commit SHA;
on the cluster, `experiments/stack-gradient-2026-10-13/` holds the per-rank
`gradient-diagnostics.jsonl`, `loss-attribution.jsonl` and fixtures named by cause.
The source SHA is `ea07296baf000b83a0b0d4a858f07be8be0799280c122b6dbd14e27f0b70e438`,
and the checkpoint is the previously frozen `72837de605ce1a49aeaee0ebf55ab7b12ee22d2fa5862edcd456820ac93fae26`.
The full production source_identity passed before submission; after the results were collected, it was verified again that the mainline is unchanged.

## October 14: 7220 diagnosis results

The job ended with exit_code=1; 3 of the 4 allocated cards passed the health check, so this was a three-card / 8-rank
diagnosis. Each rank completed 94 updates (index 0–93) and stopped at the 2715th reduction,
in update index 94, base arm, block 4 / within 6; there is no completion receipt for the full 120 updates.
This failure happened on the page-span baseline, which is not enough to attribute the earlier failure to packed.

Across the 2715 diagnostic records from all 8 ranks, the gradient elements were finite both before and after the reduction.
On the failing minibatch, rank 1's local actor gradient had an FP64 norm of about 2.6581e24,
and its FP32 norm was already Inf; the other ranks' local norms were about 1e10–1e12.
After the reduction, the actor FP64 norm was about 3.3226e23 and the FP32 norm was Inf; the critic was about 10.26.
So the direct exit mechanism this time was a finite huge gradient overflowing the FP32 norm,
not the reduction creating a NaN/Inf for the first time; the huge gradient already existed on rank 1 after its local backward.

The per-loss recomputation on the same minibatch on rank 1 also kept the gradients finite, and the outcome_loss gradient on
kv_proj.weight had an FP64 norm of about 2.2017e25, far above next_loss and the critic.
The belief_loss, policy_loss and entropy paths also had huge gradients. This evidence places the problem on the actor
backward path and singles out the outcome auxiliary loss, but does not yet prove a specific operator or a single loss as the root cause.
The values from per-term autograd.grad and from the original combined backward cannot be treated as a bitwise-identical causal decomposition.
Merely switching the norm to FP64 might get around the exit condition, but that neither explains nor fixes the huge gradient.

67 text/script files were collected, and their per-file sizes and SHA256 were verified locally; they are in
`.work/stack-gradient-2026-10-13/remote-results`; the full local diagnostic check is saved as
`diagnosis-analysis.json` in the parent of that directory. The fixtures stay on the remote; no model or source was downloaded.
The full production source_identity matches the frozen source, and the mainline manifest is byte-identical.
The added synchronization, FP64 statistics and anomaly recomputation make this run's timing unsuitable as an optimization gain.

The automatic check is now PAUSED, no new job has been submitted, and the mainline is unchanged. The next step is a minimal replay of the
rank 1 failing fixture and layer-by-layer backward localization to confirm the specific numerical bug and then validate a fix,
after which the full-PPO speed test of the public history cache / reduction wait, without diagnostic overhead, can continue.
