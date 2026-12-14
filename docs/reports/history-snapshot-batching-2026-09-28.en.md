[中文](history-snapshot-batching-2026-09-28.md) | **English**

# Faster Collection: Merged Snapshot Inference and GPU Memory Trimming (2026-09-28)

Status: done. All three diagnostic segments ran on Vast RTX 4090 machines, every instance was destroyed, and the API confirms none exists. Costs come from each kit's `teardown-summary.json` (run time × quoted price, excluding traffic): profiling $0.19 (machine 20082), A/B $0.25 (machine 67872), trim check $0.04 + $0.14 (67872; the first launch aborted at the gate), about $0.63 in total.
This report covers only throughput and GPU memory. All three segments are diagnostic branches continued from main-w4 `latest.pt` (update 844, 55.31 million decisions); they are not part of the main line and no strength evaluation was done.

## Method

1. **Profiling** (commit `8303769`): the collection phase is timed split by "learner calls / snapshot calls", and the distribution of rows per policy call is recorded. 4 ranks, 25 unprofiled warmup updates first, then 15 profiled updates (updates 870–884). Profiling mode synchronizes CUDA at every phase boundary, so the seconds are used only for apportioning and do not represent absolute speed; speed is taken from the 5 updates before profiling (865–869).
2. **Merged snapshot inference** (commit `e7ef4cc`, `--batch-snapshot-policies`, off by default): all rows of resident snapshot identities in one vector step are merged into a single actor call, with each identity's decision-head weights stacked and applied as a batched matrix multiply. The shared KV cache is still encoded per identity; the learner's call is unchanged; snapshot seats no longer use a private CUDA Graph. Within one process the setting was switched as `35:off,10:on,10:off,10:on,5:off,5:on`, discarding the first 2 updates of each block; speed is taken only from unprofiled blocks.
3. **GPU memory trimming** (commits `0b73d2c`, `06b5f0b`, `5b7078e`, `rollout_trim_cuda_cache`, default `auto` following the merge switch): `torch.cuda.empty_cache()` is called once after collection and once after learning. In one process, 10 updates off and then 30 on (`10:off,30:on`).

All commits are on `main`.

## Result 1: Where Collection Time Goes (machine 20082, updates 870–884)

| | Learner calls | Snapshot calls |
|---|---:|---:|
| Calls per step (mean over 4 ranks) | 1.00 | 11.57 |
| Rows per call (mean) | 155.1 | 8.1 |
| Share of rows (4 ranks combined) | 62.5% | **37.5%** |
| Share of collection time (cache + actor stages, seconds/update) | 3.64 s (26%) | **9.47 s (68.6%)** |
| Time per actor call (range over ranks) | 6.92–7.55 ms | 7.51–7.72 ms |

- The shared cache/preparation (7.01 s) and actor-and-sampling (6.09 s) stages account for most of the 13.81 s of collection; the remaining stages total about 0.7 s.
- **Actor call time is almost independent of the number of rows**: a learner call has about 155 rows and a snapshot call about 8 rows, yet both take 7–8 ms. So the more finely snapshot calls are split, the more is wasted, which is the rationale for merged inference.
- Unprofiled reference speed: 3,280 decisions/second, 19.98 s per update; average GPU utilization 86.9%, nvidia-smi peak 20,194 MiB.

## Result 2: A/B of Merged Inference (machine 67872, updates 845–919)

| | Off | On |
|---|---:|---:|
| Blocks (8 effective updates each) | 2 | 2 |
| Seconds per update | 20.84 | 15.39 |
| Decisions/second | 3,145 | **4,263 (1.355×)** |
| Collect / learn (seconds, slowest rank) | 14.18 / 8.12 | 8.87 / 7.00 |
| Policy calls per step (rank mean) | 12.63 | 2.00 |
| Average GPU utilization | 87.6% | 91.7% |
| nvidia-smi peak | 21,250 MiB | **23,578 MiB** |
| Entropy / approx KL maximum | 0.626 / 0.0095 | 0.617 / 0.0117 |
| GPU memory allocation retries | 0 | 0 |

- The ratios of the two pairs of adjacent blocks are 1.384 (4,391 / 3,173) and 1.326 (4,134 / 3,117); 1.355 is the ratio of the two block means. With only two pairs, there is no confidence interval.
- In the profiled block, turning it on changed snapshot calls from 11.44 per step with 8.2 rows each to 1.00 per step with 93.8 rows each; snapshot actor time fell from 5.26 s to 0.17 s per update, and the snapshot cache stage rose from 4.07 s to 4.55 s. The bulk of collection is now the shared cache encoding.
- The CPU of 67872 (Xeon 8173M, 26 usable cores) differs from 20082, so the absolute speeds of the two machines cannot be compared directly; only the on/off ratio within the same process is valid.

## Result 3: Why GPU Memory Rises, and Trimming

- **Observation**: with the option on, nvidia-smi rose steadily within a block (updates 900–909, from 21,778 to 23,578 MiB), about 0.4 GB short of 24 GB.
- **Diagnosis** (`memory-analysis/`, allocator counters checked rank by rank and update by update): the allocated memory of the 4 ranks is not higher than with the option off (end-of-update combined mean 6,807 vs 6,888 MiB; combined peak mean 14,192 vs 14,615 MiB); the extra is free blocks cached by the allocator (reserved − allocated combined 13,534 vs 11,515 MiB). With the option off, the 4 ranks together do about 618 private graph captures per update, and `torch.cuda.graph` calls `empty_cache()` on entry, so in 72 of 100 rank-updates with captures, reserved at the end of the update was below its peak; with the option on, snapshots no longer capture graphs, and none of those 100 rank-updates had a release, so reserved only rose and never fell.
- **Trim check** (`10:off,30:on`, the on segment having both merging and trimming on): the verdict is **FLAT**. Over 28 effective on updates, the last 10 updates' per-update nvidia-smi maxima were 700 MiB higher than the first 10, while the combined allocated peak over the same period was 892 MiB higher, so there is no growth beyond the growth in allocated memory (threshold 256 MiB). nvidia-smi peaked at 19,708 MiB in the on segment. Trimming took 0.120 s/update (slowest rank), 0.76% of wall-clock time.
- Note: this time the off segment was the first 10 updates after resuming training, while the history and resident snapshots were still growing, so its 17,514 MiB is below steady state and must not be taken as the "GPU memory when off"; the steady-state reference is the A/B's 21,250 MiB.

## Tiers and CUDA Verification

| Change | Tier | What was verified on CUDA |
|---|---|---|
| Profiling split (`8303769`) | Tier 1: only adds timing; CPU tests show rows, choices, sampler state and training are bit-identical with profiling on and off | Ran through on 20082; profiling mode itself is slower and does not take part in speed comparisons |
| Merged inference (`e7ef4cc`) | Tier 2: affects only snapshot seats, with a different FP32 reduction order; uniform random numbers are drawn from the same generator in identity order and in the original table shape; learner rows and sampling are unchanged; with it off, the collector and trainer digests match the parent commit | `snapshot` gate, 49 items passed (24 of them CUDA or production-size). Maximum log-prob difference between merged and per-identity: 9.537e-07 for CUDA production size, ≤ 2.384e-07 for other CUDA cases |
| GPU memory trimming (`0b73d2c`/`06b5f0b`/`5b7078e`) | Tier 1: changes only allocator timing | `trim` gate, 7 items passed: on CUDA with merging on and two resumed runs with trimming on/off, rows, choices, weights, optimizer, sampler and all metrics other than allocator counters are bit-identical |

The other four existing gates (triton 80, graphs 224, wide 69, learner 10 items) also passed in both the A/B and trim-check runs.

**The trim gate failed the first time** (`attempt-1/`, commit `06b5f0b`, instance destroyed after running 267 seconds): 48 metrics were identical, and only `cuda_allocated_bytes` and `cuda_peak_allocated_bytes` differed. The cause was the test design: `torch.cuda.memory_*` are process-wide counters, and while the "off" run was going, the "on" trainer was still alive, so the readings carried its tensors. `5b7078e` changed this to run and release them one at a time, testing both orders, and to exclude only timing, trimming itself and process-level allocator counters in the comparison. Trimming did not change the training.

## Limitations

- The speed A/B has only 2 blocks per setting, in one process on one machine; the ratio has no interval.
- Merged inference is a Tier 2 change, so snapshot seat numerics are no longer bit-identical to before. It does not change the learner's data distribution, but long-run quality has to be confirmed by later evaluation; this report has no strength conclusion.
- The trim check has only 30 on updates; whether GPU memory stays flat over a long run depends on the record of the 8-hour long run (see `history-longrun-batched-2026-09-29.md`).

## Code and Artifacts

- Commits: `8303769` (branch `collect-profile-2026-09-28`); `e7ef4cc` (branch `snapshot-batching-2026-09-28`); `0b73d2c`, `06b5f0b`, `5b7078e` (branch `longrun-batched-2026-09-28`). All merged into `main`.
- Raw data is in `.work/` (not in the repository):
  - `.work/collect-profile-2026-09-28/`: `profile-summary.md|json`, `download/results/`, `teardown-summary.json`;
  - `.work/snapshot-batching-2026-09-28/`: `ab-summary.md|json`, `download/results/gate-snapshot.log`, `memory-analysis/tables.md|analysis.json`, `teardown-summary.json`;
  - `.work/trim-check-2026-09-28/`: `download/results/trim-summary.md`, `download/results/gate-trim.log`, `attempt-1/`, `teardown-summary.json`.

## Next Steps

1. The 8-hour long run that followed had merged inference and trimming (`auto`) on; see the long-run report for the results.
2. The bulk of collection has moved to the shared cache encoding. The refactored `--batch-snapshot-encoder` (see `training-stack-refactor-2026-09-29.md`) targets this stage; its GPU speed has not been measured yet.
