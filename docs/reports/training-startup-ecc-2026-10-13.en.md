[中文](training-startup-ecc-2026-10-13.md) | **English**

# Main-Line Startup Failure and the page-span Retest (2026-10-13)

Status: job 7174 has finished (exit 0). Of the four allocated cards, three passed the CUDA check,
and GPU 1 reproduced the uncorrectable ECC error; with three healthy L40S, full-PPO throughput with page-span rose 8.50%. The main-line configuration, source and checkpoints were not modified,
the main-line training was not restarted, and no paid GPU was rented.

## Current evidence

- Main-line job 6922 started at 2026-10-13 08:24:25 UTC and ended at 08:43:40 UTC.
  The first attempt reported an MPS 805 connection error at CUDA initialization; after MPS was turned off,
  the log tails of attempts 2–7 all contain `uncorrectable ECC error encountered`.
- rank 1 / rank 5 failed at `torch.cuda.set_device()`, before reaching the trainer's
  PPO computation. By the round-robin mapping of 8 ranks / 4 visible GPUs, both correspond to logical GPU 1;
  the physical card identity and its current health must be confirmed by a per-card check after allocation.
- Automatic recovery first turned off MPS and then fell back on the cache and other runtime options, and still failed at the same initialization stage;
  after 6 restarts were used up it ended. The watcher exited at 08:58:36 UTC when it found no follow-up job.
- The attempt logs are appended across jobs, so the earlier source-manifest error cannot be taken as the root cause this time.
  This time the full `source_identity()` check was rerun, and the 256 files and the file set both passed,
  with source SHA256 `ea07296baf000b83a0b0d4a858f07be8be0799280c122b6dbd14e27f0b70e438`;
  the main-line manifest agrees with the earlier frozen experiment record.

These logs support "a GPU/CUDA health fault blocked startup" and do not support attributing it to PPO, page-span
or model convergence. Whether MPS 805 was caused by the same ECC fault has not been separately confirmed.
Further handling of the uncorrectable ECC should be judged by an administrator using Xid, ECC and recovery-action information;
this task does not perform a GPU reset, reboot or global process kill on the shared node.
See [NVIDIA GPU Node Triage](https://docs.nvidia.com/deploy/gpu-debug-guidelines/gpu-node-triage.html).

## Submitted isolated verification

- Job 7174, normal partition, 4 GPUs / 96 CPUs, 20 minute limit;
  the workload has a separate 1,080 second timeout. The four-card request on the short partition was rejected because of the QoS limit,
  and no duplicate job was created.
- Only for the GPUs allocated by Slurm, an independent CUDA process is launched for each, running a small matrix multiply and synchronization,
  and ECC / page retirement / row remapper information is saved.
- If at least two cards pass, only the passing cards are exposed to this job's private MPS daemon;
  if fewer than two, it stops, and the faulty card is not retried repeatedly. The number of cards that actually took part is written into the result.
- It uses the same previously frozen source/checkpoint, 8 ranks, 1,024 environments, FP32,
  full public history and the original PPO settings. First a real-rollout parity run of page-span,
  then 24 updates of warmup + 6 AB/BA pair blocks, 8 updates per block,
  excluding the first 2 after each switch, 36 full PPO updates kept per arm.
- If only three cards are healthy, the result must be labeled a three-card retest and cannot be called a
  four-card production-layout verification. The projection keeps its earlier numerical-gate failure conclusion, and this time it is not added to the combined arm.

The earlier estimated start time of 15:28 UTC was 16:21:56 UTC; the actual start was earlier, at 15:42:31 UTC,
and an exit 0 receipt was saved on completion. No training was resubmitted or added.

## Measured results and verification

Per-card independent CUDA small matrix multiply and synchronization check: allocated indices 0, 2 and 3 passed, and 1 failed, reproducing
`uncorrectable ECC error encountered`. The corresponding ECC record shows DRAM uncorrectable
volatile 2 / aggregate 4, row remapper uncorrectable 2, pending Yes.
This confirms that the faulty card still blocks CUDA; no reset was performed and the shared node was not changed. Passing the small check and finishing
this workload is not a guarantee of the three cards' future reliability.

The layout actually run is **3 L40S / 8 ranks**, with rank round-robin assignment 3/3/2 and 96 allocated CPUs.
This is not the 4-GPU production layout. The two arms have the same hardware and PPO settings, both starting from the given checkpoint on the same
alternating trial trajectory, keeping 1,024 environments, FP32 and full public history.

| Metric | Original configuration | page-span |
|---|---:|---:|
| Mean seconds per full PPO update | 4.4350 | 4.0875 |
| Environment decisions/second (including learn) | 14,777 | 16,033 |
| Mean collect seconds of the slowest rank | 2.2790 | 1.9181 |
| Mean learn seconds of the slowest rank | 2.5481 | 2.4239 |
| rank 0 mean prefix | 584.1 | 569.0 |
| Single-rank maximum allocated GiB | 2.056 | 2.003 |

Throughput **+8.50%**, update time **−7.84%**; the 95% interval of the throughput improvement from a bootstrap over the six AB/BA pair blocks
is **+6.65% to +10.16%**, and the point estimates of all six pairs improved.
This is a block-fluctuation interval of a single run, not a population confidence interval across training seeds or multiple jobs.
collect and learn each take the slowest rank, so they cannot be added to substitute for the full update wall-clock time.

Real-rollout parity passed: among 19,656 compact buffer records, the hashes of non-log-prob fields
and the sampler RNG are identical, and the maximum difference of both kinds of log-prob is 0; the full public-history
recomputation error on 256 sampled rows is 2.8610e-5 in each case, below the given 1e-4 gate.

**79 artifacts** were retrieved and verified file by file for size and SHA256; each of the 8 ranks completed
120 updates (24 warmup + 96 comparison), 36 updates kept per arm per rank; the rank and
stage completion receipts are all present. The locally recomputed summary agrees exactly with the remote summary. The production full
source_identity passed and its SHA agrees with the frozen record, and the main-line manifest is unchanged.

Conclusion: besides the earlier two-card +10.28%, page-span also reproduced a full-PPO speedup on three cards this time.
The production layout with four healthy cards is still unverified; checkpoint-saving overhead is not included, and this is not a playing-strength result.
The main line did not resume or enable page-span, and the hardware fault needs separate handling. The projection still has not passed the earlier numerical gate.

## Evidence paths

Local `.work/stack-health-2026-10-13/` holds the scripts, submission receipts and the tails of the failure logs;
the cluster's `experiments/stack-health-2026-10-13/` holds the diagnostic and verification artifacts of the same run.
The source and checkpoint refer to the earlier frozen `stack-ab-2026-10-13` experiment copy,
and do not depend on files the main line keeps writing. For the earlier speed evidence see
the [training stack A/B report](training-stack-ab-2026-10-13.en.md).

The final artifacts are in the local `.work/stack-health-2026-10-13/remote-results/`,
including `artifact-manifest.json`, `summary.json`, `health.json`, `ecc-before.txt`,
`final-verification.json`, per-rank timings and the gate/exit receipts.
