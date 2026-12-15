[中文](velocity-rollout-optimizations-2026-11-18.md) | **English**

# Implementation and verification of three Velocity sampling optimizations (2026-11-18)

Replayed with the initialization weights of 22087, 128 tables and the actual snapshot pool. With the learner decoder incremental K/V and the snapshot compact projection both on, CPU sampling throughput rose **19.0%**. Triton public paged attention has been wired into the training entry point. The full PPO throughput and peak GPU memory of this version on Velocity's dual L40S are yet to be measured. [Raw timings and replay results](data/velocity-rollout-optimizations-2026-11-18.json)

## Training path

| Option | Implementation |
|---|---|
| `rollout_triton_paged_attention` | The learner and the snapshot public encoder can run the existing FP32 Triton attention directly from the page table. CUDA, Triton and head depth are checked when the collector is created. Sampling metrics record the number of kernel executions actually run. |
| `rollout_decoder_kv_cache` | Only in the learner page pool, saves for each layer's decoder the normalized K and V of the final public encoding. Prefill and append project only the new rows; weight changes, stream resets, page reuse and PPO learning reuse the page pool's invalidation logic. Each play still computes this time's private query and position bias. |
| `rollout_compact_snapshot_kv` | When decoding merged snapshots, selects the respective weights according to the streams actually occupied and computes K/V in batch. Used when the time dimension is at least 64 and there are empty slots. Short sequences and fully packed layouts keep the original projection. |

All three options are off by default and support the training CLI, DDP and checkpoint resume. Checkpoints save only the configuration, and training gradients come from re-encoding the original tokens. The current model uses 192 KiB more per learner page, and sampling needs extra staging for the projections of the selected streams. The snapshot path picks projection weights temporarily per active stream. When four ranks share one GPU, the total GPU memory must be measured on that same GPU. [Training guide and A/B commands](../archive/TRAINING_EVIDENCE.md#rollout-speed-options-november-18-2026)

## Timing with fixed weights

Mac ARM64 CPU, PyTorch 2.14.0, FP32, one Torch thread and two environment threads. The SHA-256 of the initialization file is `3931c4ca835fdba5b462e615b0197181ed5c1afc8f8abb40f785b0519cc6c613`. Each run starts from the same weights and seed 2026111701 and samples two consecutive segments of 64 steps each, clearing the learner page pool in between and keeping the snapshot pool. Each segment has 128 tables, 16,384 environment decisions in total. After warm-up the four configurations were interleaved, four runs each. Timing covers the environment, encoding, all plays, sampling and buffer writes. The digests of every run's plays, the two saved log probabilities and the final sampler state are identical.

| Configuration | Median time | Range over four runs | Change in sampling throughput |
|---|---:|---:|---:|
| 22087 sampling baseline | 8.499 s | 8.386-8.559 s | baseline |
| Learner decoder incremental K/V | 7.973 s | 7.920-8.231 s | +6.6% |
| Compact snapshot K/V projection | 7.488 s | 7.471-7.555 s | +13.5% |
| Both on | 7.143 s | 7.041-7.187 s | +19.0% |

## Numerics and resume

Each CPU optimization and the combination of both were compared with the baseline. A 128-table short-deal replay and an 8-table long-deal replay covered the legal candidates below. The long deal was first warmed up for 768 steps and then 128 steps were recorded. In both replays, all candidate log probabilities, saved learner log probabilities, actual actions and sampler states matched the corresponding baseline exactly.

| Replay | Learner candidates | Snapshot candidates | Rows spot-checked for PPO recomputation | Max absolute difference, recomputed vs stored |
|---|---:|---:|---:|---:|
| 128-table short deal | 163,401 | 102,874 | 128 | 7.15 × 10⁻⁷ |
| 8-table long deal | 10,408 | 5,642 | 128 | 2.44 × 10⁻⁵ |

Within the same group, the baseline and all optimizations gave exactly identical PPO recomputation results. The snapshot projection passes the original candidate log-probability tolerance of `2e-5`, and PPO recomputation uses a tolerance of `1e-4`. The regression tests also cover page growth, reclamation, weight invalidation, snapshot slots with holes, multiple rows in one stream, resuming an old configuration, backpropagation and saving again then resuming. The full local Python suite passes 1,807 tests with 400 skipped, and C++ passes 87. [The initial frozen prototype and its numerical deviation](velocity-sequence-throughput-2026-11-18.en.md)

## Velocity verification scope

The standalone package was uploaded to `~/guanzero/rollout-speed-763fadd88283/` on Velocity, with source identity `763fadd882835961f5ecf2e93318b19545199daf151138e24113bfd783e7d784`, and the remote SHA-256 was checked. Job 22090, on that cluster's CPU allocation, verified all 393 source files, compiled the extension and passed four targeted tests on PyTorch 2.11.0+cu128. The working directory `.work/velocity-rollout-implementation-2026-11-18/` holds the source package, checksums, verification scripts and raw logs. Machine-readable per-run timings and replay results are saved with this report.

22090 then ran frozen replays with the same weights for two lengths and three optimization configurations; Slurm recorded `COMPLETED`, taking 5 minutes 41 seconds. For short deals, all candidate log probabilities matched the baseline. For long deals, the snapshot candidates also all matched; with the learner K/V cache enabled, the maximum difference for learner candidates was `6.10e-5` and for saved learner log probabilities `5.32e-5`, both below `1e-4`. In all six replays, the actual actions, sampler states and spot-checked PPO recomputation results matched their respective baselines. The test XML, replay JSON and logs are in `cpu-22090/` of the remote package.

At the time of this check, 22087 was still `PENDING (Resources)`, with all three L40S allocated. A standalone single-GPU verification request with immediate allocation (22089) exited because resources were busy. 22087 and its source package remain the baseline.

The comparison entry point for full PPO, `bench.history_arms`, supports a two-GPU, eight-rank allocation, switching the three optimizations within a process, the global number of decisions per update, and the wall clock of the slowest rank. GPU memory statistics take the maximum over ranks. A two-GPU measurement should read both the total device usage and allocator retries. The October Triton measurement of the old architecture on a single L40S, and this CPU sampling timing, cannot give the measured full-PPO gain of the new configuration. [Early Triton measurement](paged-attention-prototype-2026-10-18.md)

## Job 22092 replaces 22087

On November 18, at the user's choice, formal two-GPU training was switched to the optimized package. 22092 was first held and the script, training directory, time limit and resources saved by Slurm were checked; then 22087, still queued, was cancelled; finally 22092 was released. Slurm records 22087 as `CANCELLED`, taking `00:00:00`, with no resources allocated. 22092 was `PENDING` when released.

- The launch script is `~/guanzero/rollout-speed-763fadd88283/train-auto.sbatch`, and the SHA-256 of the copy saved by Slurm is `44b7d28c7892b5d2de80a4be05261d555098de23dcf3d12d92cdf7d5990ef18b`. The source package and the initial checkpoint digest were re-verified before submission.
- The target is still 40,000 updates. Each slice requests two L40S, 32 CPUs, 160 GiB and 12 hours, with 8 ranks of 128 tables each, and the training directory is `~/guanzero/runs/seq-cc-trick-np-u234993/`.
- After the GPUs are assigned, their health is checked first. Once the optimized version passes the frozen CUDA replay and two eight-rank PPO updates in a separate directory, all three switches are turned on from the first formal training step. If the optimization pre-check fails, this slice uses the baseline settings. `speed-checks/22092/selected.txt` records the actual choice, and `slurm-22092.out` records the job output. No GPU measurements were available at submission.
