[中文](training-stack-next-2026-10-13.md) | **English**

# Projection optimization on the page-span baseline (2026-10-13)

Status: job 7215 has ended (exit 1). packed passed the CUDA numerical gate, but the full PPO
stopped at the non-finite gradient-norm check at update 98; the planned comparison was not completed, and there is no new speed-up conclusion.
The user authorized continuing the optimization; the constraints of no extra spending and no change to the main-line configuration are kept.

## Purpose and candidates

The full-PPO gain of page-span was already measured earlier on two and three GPUs; folding the full key/value
gave a speed gain, but the real CUDA log-prob difference exceeded 1e-4, so it cannot be counted as a passed optimization.
In this round all warmup, profile and comparison arms have page-span on, and the added gain is measured.

1. `packed`: call the original `kv_proj` only on the valid encodings with `position <= prefix` in each stream,
   then fill the results back into the original attention tensor layout. The attention shape, mask and computation path are kept;
   the change in GEMM row count still needs CUDA numerical verification. The extra gather/nonzero/scatter cost may
   cancel the gain from projecting less padding, so CPU consistency does not imply a speed-up.
2. `value_fold`: keep the explicit key projection and move only the value linear projection to after the attention
   weighted sum; the head-depth scale and value bias are kept. It is a candidate to be numerically verified,
   not a corrected conclusion about the earlier failure of the full fold.

The candidate order is fixed in advance: if packed passes, measure its speed; otherwise check value_fold; if both fail,
keep only the profile and the negative result, and do not run speed arms for candidates that failed the gate. This round does not try every candidate.
The instance-level wrapper applies only to the learner rollout's no_grad / one-decision-per-stream
path; the PPO gradient path and the snapshot actor are not replaced. There is no change to model precision, legal actions or history truncation.

## Numerical gate and local verification

- The absolute log-prob difference between the actual original path and the candidate stays at 1e-4, and the sampled choice and RNG must match;
  with gradients on, the log-prob and kv_proj gradients must be bitwise identical; on 256 sampled rows of real trajectories,
  the error of recomputing with the full public history must not exceed 1e-4.
- FP64 attention is the reference for error diagnosis; the extra gate that the "candidate be within 1e-4 of FP64"
  is no longer used, and the parity gate on the actual path was not loosened. The record of the earlier full-fold failure is kept.
- CPU synthetic inputs cover 1–64 rows and 1–2,049 tokens. On a real randomly initialized fixture,
  256 calls, 42,343 candidates and 3,980 selections: packed has a log-prob difference of 0 and
  value_fold a maximum difference of 4.7684e-7; both have matching selections/RNG and pass the gradient-path check, and the
  behavior recomputation error for both is 4.7684e-7.
- The packed CPU full-PPO alternating smoke test passed 13 updates in total. The CPU results only verify the script and
  do not represent CUDA parity or GPU speed-up on a mature checkpoint.
- The first packed CPU gate output carried over the old script's `initial_2e-5_gate_failed` field,
  which is a historical marker of the old full fold, not a failure of this candidate; the committed version changed it to an explicit `variant` field,
  and the original output was kept, so the evidence was not silently rewritten.

## Frozen and measurement plan

The previously frozen source SHA256
`ea07296baf000b83a0b0d4a858f07be8be0799280c122b6dbd14e27f0b70e438`
and checkpoint SHA256
`72837de605ce1a49aeaee0ebf55ab7b12ee22d2fa5862edcd456820ac93fae26` are reused.
The source and checkpoint refer to isolated copies and do not write to the main line.

Job 7215 requested 4 GPUs / 96 CPUs on the normal partition, with a 25-minute limit and a separate
1,380-second timeout for the workload. Each GPU is first checked under CUDA, only at least two passing allocated GPUs are used,
with a private MPS daemon; with fewer than two it exits. The actual number of GPUs must be confirmed from the health/hardware receipts.

First 24 full PPO warmup updates, then 8 synchronous profile updates (the first two excluded). Then the candidate gate is run on the trained
checkpoint; after it passes, an independent trainer is rebuilt, with 24 warmup updates + 6 AB/BA block pairs, 8 updates per block, the first two excluded,
so each arm keeps 36. All arms have page-span=true, 8 ranks / 1,024 environments, FP32, original PPO and snapshot configuration.
Timing wraps the full trainer.update, taking the maximum wall clock over ranks; checkpoint saving is not included.

The original script's output stage is still named `projection`, while the actual candidate is
specified by `candidate-decision.json`; its `base` is explicitly the page-span baseline, which must not be called the main-line default configuration, and this gain must not
be added directly to the previous round's page-span result.

## GPU result: partial parity passed, but the full PPO did not finish

Three healthy L40S GPUs / 8 ranks were actually used; one of the four allocated GPUs failed the per-GPU check.
The job started at 2026-10-14 01:07:36 UTC (Toronto October 13, 21:07:36),
and failed at around 01:17:05 UTC, with exit receipt 1.

The packed CUDA gate passed: over 256 real calls and 308,695 candidates, the maximum log-prob
difference was 4.577637e-5, below 1e-4; 19,656 selections showed no difference, and the sampler RNG was consistent.
With gradients on, the log-prob / kv_proj gradients were bitwise unchanged; the behavior recomputation error on 256 rows of full history was
2.861023e-5. By the fixed candidate order packed was chosen, so value_fold did not run a CUDA gate
or full PPO, and no GPU conclusion about it can be given.

In the profile stage all 8 ranks completed 32 updates, and the last 6 synchronous breakdowns were kept:

| Item | Mean seconds | Interpretation |
|---|---:|---|
| public cache / collation | 0.924 | still the main sampling cost |
| learner prefill | 0.098 | together with cache about 54% of the sampling items |
| actor / sampling | 0.342 | this round's page-span baseline |
| gradient reduce | 0.667 | about 30% of the learner items, including rank waiting |
| backward | 0.608 | learner compute cost |
| forward | 0.503 | learner compute cost |

The above are synchronous profile breakdowns, not non-profile update wall clock, and they cannot be divided by the earlier two-GPU configuration
to attribute a gain to a particular optimization. The next evidence target is a further split of cache collation and reduce/waiting.

In the full PPO stage each rank completed only **97/120** updates (indices 0–96). At index 97,
packed block 4 / within 1, rank 0 raised `FloatingPointError: non-finite gradient; stopping before the step`
at the finiteness check in train.history_ppo.learn. The object checked was the norm returned by the actor / critic clip_grad_norm;
the existing log cannot distinguish an original gradient NaN/Inf from an overflow in the norm computation, nor prove that packed caused it. That optimizer step
was not executed, the other ranks were terminated, and no resume checkpoint was saved.

The incomplete data cannot be treated as a completed speed measurement. To keep the negative result, only the first four complete AB/BA
pairs before the failure (24 retained samples per arm) are used, excluding the unpaired fifth group: page-span baseline 4.0590 seconds,
page-span + packed 4.1034 seconds, diagnostic throughput change **−1.08%**, paired block bootstrap
interval **−2.44%～+0.31%**. No speed-up is shown; these describe the completed part of a failed run
and are not a performance conclusion that passed stability verification. packed cannot be adopted, no new trial was started, and the gate was not loosened.

## Artifacts and verification

Local `.work/stack-next-2026-10-13/` holds the scripts, CPU results and the commit SHA manifest;
remote `experiments/stack-next-2026-10-13/` holds the GPU artifacts. They were retrieved to local
`remote-results/`, and all 100 files were checked one by one for size/SHA256. The profile completion receipts are complete;
the projection stage/rank completion receipts are missing, consistent with the failure, and the remote summary was not generated.
The local `failure-analysis.json` records the per-rank sample counts, the complete-pair diagnostics and the profile recomputation,
and does not pretend to align with a remote summary that does not exist. `final-verification.json` confirms that the production full
source_identity passes, the SHA equals the frozen value, and the main-line manifest is unchanged.
The main-line configuration, source and checkpoint were not changed; no paid instance was used.
