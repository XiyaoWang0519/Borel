[中文](history-actor-ranks-2026-09-28.md) | **English**

# Continued training of the large model, measuring actor processes and snapshot frequency (2026-09-28)

Status: completed. One Vast RTX 4090 (machine 20082); the instance ran for 89 minutes, estimated cost $1.16; destroyed, the API confirms the instance no longer exists, remaining credit $0.64.
This run measured throughput only. The continued checkpoint has not been evaluated in matches, so there is no strength conclusion.

## Method

Training continued from the overnight endpoint `final-u675.pt` (44.2 million decisions), with no from-scratch control group. The recipe and CUDA optimization switches follow the settings stored in the checkpoint; on resume, only `--resume-set` was used to change how the batch is laid out across processes, and every change is recorded in the checkpoint's `config_changes`.

| Segment | Processes | Snapshot interval | Duration | Updates | Decisions at end |
|---|---:|---:|---:|---|---:|
| main-w1 | 1 | 2 | 30 minutes | 676–736 | 48.23 million |
| main-w4 | 4 | 2 | 35 minutes | 737–844 | **55.31 million** (mainline endpoint) |
| branch-s8 | 4 | 8 | 20 minutes | 845–919 | 60.23 million (branch) |

- **How main-w4 works**: the 4 ranks share one GPU, each rank runs 256 tables with 16 matches per minibatch, and `--ddp-global-minibatch` is on. Advantage normalization and loss weighting are computed over the union of the 4 ranks' minibatches, so each update's batch is the same as in the single-process run (tier 2: the data distribution is unchanged, only the random streams are split). Progress counters such as decisions are the sum over the 4 ranks.
- **Role of branch-s8**: changing the snapshot interval to 8 changes training dynamics (tier 3), so it lives in a separate directory and is not merged into the mainline. In a later snapshot-frequency A/B test, it is the first segment of the "8" arm.
- **Measurement window**: each resume restarts the matches, and the resident snapshots and history length take about 25 updates to climb back to a stable level, so each segment counts only its last 15 updates.
- **Limitation**: each setting was measured in a single segment, with no alternating repeats.

## Results (last 15 updates of each segment)

| | main-w1 | main-w4 | branch-s8 |
|---|---:|---:|---:|
| Decisions/second | 1,871 | **3,324 (1.78x)** | 3,761 (another 13% faster) |
| Seconds per update | 35.0 | 19.7 | 17.4 |
| Collection / learning (seconds) | 26.9 / 8.0 | 13.6 / 6.5 | 10.9 / 7.4 |
| Resident snapshots | 14–17 | 12–15 | 5–6 |
| Policy calls per rank per update | 912 | 801 | 440 |
| Mean GPU utilization | 55% | 82% | 84% |
| Peak GPU memory (nvidia-smi) | 18.8 GB | 21.5 GB | 20.1 GB |

- **4 actor processes raise throughput 1.78x with unchanged training dynamics.** Collection time halves and GPU utilization rises from 55% to 82%. Learning time drops only from 8.0 to 6.5 seconds, and now makes up about a third of each update.
- **GPU memory is the ceiling for scaling to more processes**: 4 ranks already use 21.5 GB, and the card has only 24 GB.
- **Changing the snapshot interval to 8 halves the policy calls but is only another 13% faster.** It changes training dynamics, and a strength A/B must show it does not hurt playing strength before it is worth using. At this gain, its priority is below raising learning speed.
- **The continued run is healthy**: entropy about 0.61–0.70, approx KL at most 0.018, no GPU-memory allocation retries, and the 4 ranks' parameter checksums agree at every update.

## Code and artifacts

- Commit `a45a324`: several DDP ranks share one GPU (all CUDA collection optimizations take effect, with collective communication through gloo over host memory), adds `--ddp-global-minibatch`, and adds a `python -m train.history_ddp --world-size W` launcher that makes all ranks stop together.
- Commit `ab429d4`: adds `--resume-set KEY=VALUE`, which lets a resume change whitelisted layout fields, with the changes recorded; DDP progress counters become global sums.
- The kit is in `.work/actor-ranks-2026-09-28/`. The three segments' `latest.pt` are in `download/results/segments/*/`, and the mainline endpoint is `main-w4/latest.pt` (update 844, 55.31 million decisions).

## Next steps

1. Evaluate the main-w4 endpoint against B11 and M1 on 256 duplicate-format deals, to see whether anything changed after the overnight −0.36.
2. Use 4 ranks by default for future long runs.
3. The learning phase is now a third of each update and is the next stage to compress.
