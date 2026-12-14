[中文](kaggle-benchmark-2026-09-24.md) | **English**

# Kaggle GuanZero GPU Throughput Test — 2026-09-24

Kaggle's free GPUs can run the existing GuanZero training code. In this test a single T4 measured 18,502 decisions/second. Two T4s, each running one independent training job, reached 28,862 decisions/second combined, 56% more than this test's single-GPU configuration. This suits running two experiments in parallel later; it is not a speed-up from one model using two GPUs with DDP, and it is not a conclusion about playing strength.

## Measured Hardware and Configuration

- 2 × Tesla T4, each with 15,636,037,632 bytes (14.56 GiB) of CUDA-visible memory.
- Intel Xeon 2.00 GHz, 4 usable CPUs; affinity 4, cgroup `400000 100000`, so the effective quota is 4 CPUs.
- Python 3.12.13, PyTorch 2.10.0+cu128, CUDA 12.8.
- Frozen source `4940246fbd520ff6bd9e246e729f425b69dfcba8`, B11 warm start, the same initial 15-entry league; 2 warmup updates were excluded from the timing, and each arm ran about 120 seconds.
- Rollout 64, PPO epochs 4, minibatch 8192, torch threads 1. Single GPU: 2048 environments, 3 engine threads. Two GPUs: 1024 environments per job, 1 engine thread each, sharing the 4 CPUs.

## Results

| Configuration | Decisions/s | Learner-side decisions/s | Measured seconds | collect s | learn s | CUDA peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Single T4, 2048 env | 18,502 | 9,162 | 120.43 | 52.79 | 67.62 | 1190.37 |
| Two-GPU job 0, 1024 env | 14,037 | 6,931 | 121.39 | 64.51 | 56.87 | 1186.17 |
| Two-GPU job 1, 1024 env | 14,825 | 7,323 | 123.78 | 69.98 | 53.77 | 1184.11 |
| Two-job throughput total | 28,862 | 14,254 | — | — | — | — |

The two-job total is the sum of each job's measured rate; the two jobs started together but finished at slightly different times. The number of environments per job, the thread allocation and the update size all changed, so the 1.560× figure is the throughput ratio between these two actual deployment configurations, not a strict hardware scaling ratio for identical optimizer work. The short test was run only once, with no confidence interval from repeats; it cannot establish long-run training stability, an improvement in playing strength, or a strict speed ratio against an RTX 4090. The memory peak is PyTorch allocated memory, not the full GPU usage.

## Execution, Quota and Retained Results

The official CLI reported Notebook version 2 as `COMPLETE`; the completion marker succeeded and all child processes had stopped. All 76 C++ tests passed, and the CUDA smoke test, the single-GPU run and the two-job run all succeeded. The script took 337.94 seconds (about 5.63 minutes) from launch to cleanup, against a configured script budget of 720 seconds and a Notebook timeout of 780 seconds; no further training was started and the default model was not replaced.

GPU quota went from 0.00/30.00 hours to 0.10/30.00 hours, leaving 29.90 hours; this is an account-level rounded reading that includes this attempt, so the long-run billing rule for two GPUs cannot be derived from it exactly. The CLI returned the next refresh time `2026-09-26T00:00:00`. Paid spending for this test was $0.

Version 1 failed after about 5 seconds because Kaggle automatically unpacked the uploaded tar archive; it never reached training. After the fix, version 2 verified the unpacked contents against SHA256 for 120 files and ran successfully. The output of the first failure is kept in `.work/kaggle-benchmark-20260924/attempt1/`.

The run happened only after the user explicitly authorized a private upload of about 328 MB of source and models. The [private Notebook](https://www.kaggle.com/code/xiyaowang0519/guanzero-t4-benchmark-20260924) and [private Dataset](https://www.kaggle.com/datasets/xiyaowang0519/guanzero-throughput-kit-20260924) are kept for reproduction. Nothing was made public and no additional private material was uploaded.

The raw JSON, configuration, per-stage logs and GPU samples are saved in `.work/kaggle-benchmark-20260924/results/`; the [machine-readable report](data/kaggle-benchmark-2026-09-24.json) contains the hardware, results, completion state, quota, and the SHA256 of the downloaded files and the run script.

- Upload package SHA256: `e550ad5ac6fe6da92dd309c50fa867f85cf46c4113cb25f53a6bf674e774d33e`
- Version 2 script SHA256: `1adcc5cefcef26db33cc0d684a25250d1e6459eb22f856e0464bd22e849e4393`

Next, the two free T4s can be used first to run two independent experiments in parallel. This authorization has been used up, and no follow-up experiment has been started.
