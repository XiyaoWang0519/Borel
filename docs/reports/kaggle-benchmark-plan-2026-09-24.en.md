[中文](kaggle-benchmark-plan-2026-09-24.md) | **English**

# Kaggle free GPU speed test: completed

> Historical record. The proposals, budgets and next steps below belong to
> this dated experiment. The active route is now random-start Transformer
> self-play, with old MLPs used only for evaluation; see
> [DESIGN.md](../DESIGN.md) and [STAGE_C_TODO.md](../archive/STAGE_C_TODO.md).
> Preserve the recorded results and artifacts; do not launch an old plan as
> the new experiment or infer current provider state from its snapshot.

The user then explicitly approved the private upload; version 2 finished, the script actually ran for 337.94 seconds, and the quota used was about 0.10 hours. The final results are in the [speed test report](kaggle-benchmark-2026-09-24.en.md). The text below preserves the original pre-approval plan; its status and the 840/900-second budgets were superseded by the 720/780-second budgets of version 2.

# Kaggle free GPU speed test: prepared, waiting for upload authorization

The account `xiyaowang0519` was verified through the official Kaggle CLI: the total GPU quota is 30 hours, 0 hours used, 30 hours remaining; the API returned the next refresh time 2026-09-26T00:00:00. No data has been uploaded, no Notebook for this test has been created, and no GPU has been started.

The speed-test package uses the source frozen last night, `4940246`, the B11 starting point, and the same initial league, so that code differences are not mistaken for hardware differences. The plan is to compile the engine, run the C++ checks and one small CUDA batch pre-check in a private GPU Notebook, then compare: total decision throughput with 2,048 environments on a single GPU against 1,024 environments on each of two GPUs. Both groups exclude warmup and record total decisions and learner-side decisions per second, collect/learn time, peak GPU memory, GPU utilization and the actual CPU quota.

The request is for T4×2; the final model is whatever the query during the run reports. The total script budget is 840 seconds, with a separate 900-second Notebook limit set at submission. No top-up, no RunPod resources; exit and save results when done. This run only measures throughput; it draws no conclusion about model strength and does not replace the default model.

The content to upload is **327,706,222 bytes (about 328 MB)** in 120 files: the necessary C++/Python source, configuration, and nine training/opponent model files. There are no API credentials, no `.env`, no Git history, no personal documents and no locally compiled binaries. The SHA-256 of the archive is `e550ad5ac6fe6da92dd309c50fa867f85cf46c4113cb25f53a6bf674e774d33e`.

The targets are the user's own **private** Dataset `xiyaowang0519/guanzero-throughput-kit-20260924` and **private** Notebook `xiyaowang0519/guanzero-t4-benchmark-20260924`; nothing is published. The automatic approval rejected the upload command: it requires the user's explicit consent to send this private source and these models to Kaggle. The command was blocked before execution, so no upload or GPU consumption has occurred.

- Per-file upload manifest (`.work/kaggle-benchmark-20260924/dataset/payload-manifest.json`)
- Prepared remote speed-test script (`.work/kaggle-benchmark-20260924/kernel/benchmark.py`)
- Private Notebook configuration (`.work/kaggle-benchmark-20260924/kernel/kernel-metadata.json`)
- Current state (`.work/kaggle-benchmark-20260924/state.json`)

Locally, only packaging, syntax and upload-scope checks were done; no local training was run. Only after explicit upload authorization can the test package be uploaded and the prepared speed test run.
