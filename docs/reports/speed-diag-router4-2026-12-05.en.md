[中文](speed-diag-router4-2026-12-05.md) | **English**

# Speed-up survey of the four-round advisor training stack, the `u36000` cross-deal history comparison, and the final engineering decisions (2026-12-05)

All times are Toronto time (America/Toronto). For terms you do not understand, see [GLOSSARY.md](../GLOSSARY.en.md).

This report records two measurements from December 5, 2026 (six whole-step and component-precision timing groups on Modal dual L40S, and a Mac-local `u36000` cross-deal history duplicate comparison), and the **precision rule change (relaxed to TF32)** and the **speed-up engineering checklist** that the owner decided after review by three parties (Gemini, GPT, Claude). This round did not change any training repository code, and did not interfere with job 23810 (`router4-fresh-2026-12-05`) now running on the cluster.

---

## 1. Core conclusions and the owner's decisions (2026-12-05)

1. **Precision rule change (approved by the owner): the "stick to pure FP32" rule is relaxed to allow TF32; BF16 / FP8 are still not done.**
   - Measured on two L40S GPUs with the official recipe of job 23810 (`--private-obs-mode full`, 4-round advisor + Triton + IPC), turning on TF32 cut the whole-step update time from **11.08 seconds [10.89, 11.21]** to **9.64 seconds [9.59, 9.76]**, a **13.0% speed-up (1.15×)**, with no non-finite values in 45 updates.
   - Requirements for landing it: (1) make it an explicit switch in the training code (for example `--tf32`, off by default) and write it into the checkpoint's `inference`/configuration record, not letting it take effect quietly through an environment variable alone; (2) **the running job 23810 stays on pure FP32 for this round**, keeping the four-round advisor strength comparison clean; (3) before formally enabling it, take a mature `router4` archive trained by 23810 and run a 1-minute FP32 vs TF32 check of the move-flip rate on the same deals and of gradients; (4) when moving to the Velocity cluster, check the CUDA/cuBLAS TF32 path actually enabled.
2. **Explicitly kept or rejected:**
   - **Keep 4 processes per GPU + MPS + IPC**: 2 processes per GPU (12.89 seconds) is **16.3%** slower, and 1 process per GPU with pure NCCL (15.66 seconds) is **41.3%** slower; both are explicitly rejected.
   - **Keep the all-candidate 4-round advisor (no Top-K coarse screening)**: protects the strength ceiling for the "divine move" (神之一手); once `router4` is confirmed stronger than the November 30 line, only an offline fair evaluation on the Mac (train only a lightweight coarse-ranking head + replay endgames to count points lost per thousand steps).
   - **Reject full-stack BF16/FP8, a full-GPU rules engine, an asynchronous IMPALA rewrite, direct 16-byte bitmap transfer, `fused Adam` and `--window` as speed-ups** (item-by-item basis in section 5).
3. **Job 23810 keeps running, no stop:**
   - On the free cluster GPUs, first produce the real strength curve and a mature archive of the 4-round advisor; the pure-FP32 speed-up items (decoding KV cache for old checkpoints, `input_indexing` speed-up, process load balancing) do not change model weights or numerics and, once verified, can be used directly for later continuation segments.
4. **Next-generation architecture direction (needs training from scratch):**
   - The history stream leans toward **Route A (this deal's complete raw stream + compressed summaries of past deals)**, keeping the cross-deal channel while lightening the long-sequence burden; before starting work, first add a steady-state breakdown for long history, and complete the three-group test "real prior history vs mismatched prior history vs cleared" on a mature `router4` archive.

---

## 2. Modal dual L40S measurement ledger

### 2.1 Experiment configuration and source identity

- **Hardware**: Modal `L40S:2` (two NVIDIA L40S 48 GB), 24 CPU cores, 32 GB memory; CUDA 12.8 / torch 2.11.0+cu128; MPS enabled for the multi-process group on each GPU.
- **Source**: `gz-src-triton.tar.gz` packaged from commit `6a78bd8` (same as job 23810, including the 4-round advisor Triton kernel and `--learner-chosen-response`).
- **Recipe**: aligned with job 23810 — `--private-obs-mode full`, `--candidate-router-rounds 4 --candidate-router-width 256 --candidate-router-heads 8 --candidate-router-slots 8 --candidate-router-triton --learner-chosen-response`, `--critic-width 1024 --critic-layers 3`, `--ddp-global-minibatch`, with each update being **65,536 decisions** and a global **64 matches per minibatch**.
- **Method**: run 45 updates from random initialization (30 for `prof_fp32`), and take the median of the **globally slowest process** time (`global_*_seconds`) over the last 35 (last 20 for `prof_fp32`); brackets are 95% intervals from 2,000 bootstrap resamples.

### 2.2 Six-group whole-step update comparison (measured)

| Group | Processes and batch layout (both GPUs combined) | Sampling (s) | Learning (s) | **Whole-step update (s)** | Relative to baseline | Mean prefix | Per-GPU peak memory | GPU busy | Non-finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_fp32` | 8 processes × 128 tables, mb=8, MPS+IPC, FP32 | 4.83 [4.57, 4.92] | 6.45 [6.37, 6.70] | **11.08 [10.89, 11.21]** | 1.00× | 579.8 | 22.0 GiB | 84.0% | 0 |
| `tf32_lin` | Same, `NVIDIA_TF32_OVERRIDE=1` | 4.32 [4.19, 4.41] | 5.59 [5.43, 5.74] | **9.64 [9.59, 9.76]** | **−13.0% (1.15×)** | 594.3 | 22.6 GiB | 83.5% | 0 |
| `tf32_all` | Same + Triton `ieee→tf32` & `fp_fusion` | 4.41 [4.11, 4.50] | 5.51 [5.38, 5.64] | **9.68 [9.58, 9.82]** | −12.7% (1.14×) | 600.5 | 22.6 GiB | 82.5% | 0 |
| `prof_fp32` | Same as baseline + `--profile-collection --profile-learn` (30 updates) | 4.67 [3.98, 5.09] | 6.70 [6.51, 7.33] | 11.53 [11.21, 11.77] | Diagnostic group | 691.5 | 22.9 GiB | 81.6% | 0 |
| `ranks4_256` | 4 processes × 256 tables, **mb=16**, MPS+IPC, FP32 | 5.69 [5.53, 5.83] | 7.35 [7.29, 7.44] | **12.89 [12.82, 13.12]** | **+16.3% (0.86×)** | 611.4 | 17.3 GiB | 80.3% | 0 |
| `ranks2_512` | 2 processes × 512 tables, **mb=32**, pure NCCL, no MPS, FP32 | 7.21 [6.82, 7.31] | 8.72 [8.54, 8.80] | **15.66 [15.40, 15.95]** | **+41.3% (0.71×)** | 651.3 | 15.4 GiB | 76.9% | 0 |

Note: `ranks4_256` and `ranks2_512` ran on a separate Part 2 container (because a brief local DNS drop at the end of Part 1 triggered a Modal cancellation); `tf32_lin` and `base_fp32` ran in the same container, and recomputing with the actual elapsed time of adjacent updates gives about the same −13% (11.45 → 9.97 seconds).

### 2.3 `prof_fp32` stage-by-stage time breakdown (median of the last 20 updates, steady-state `mean_prefix ≈ 691`)

**Sampling segment (sum of phase medians 4.532 seconds):**

| Stage | Seconds | Share of sampling | Notes |
|---|---:|---:|---|
| `actor_and_sampling` | **2.643** | 58.3% | Learner **1.000 s**; old checkpoints **1.683 s** (old checkpoints account for only ~38% of decisions, with per-hand cost ~2.4 times the learner's) |
| `public_cache_or_collation` | **0.876** | 19.3% | Learner 0.507 s; old checkpoints 0.402 s |
| `input_indexing` | **0.600** | 13.2% | Pure host Python/NumPy grouping, array copies and old-checkpoint slot preparation ([history_rollout.py](../../train/history_rollout.py#L1274)) |
| `learner_prefill` | 0.142 | 3.1% | |
| Rules engine (`env_pending` + `env_step` + `events_and_rounds`) | **0.118** | 2.6% | Only **1.1%** of a whole update |
| Rest (`buffer_and_counters`, `decision_upload/download`, `metadata`) | 0.153 | 3.4% | Upload 0.052 s + download 0.017 s |

**Learning segment (sum of phase medians 6.431 seconds):**

| Stage | Seconds | Share of learning | Notes |
|---|---:|---:|---|
| `backward` | **2.982** | 46.4% | |
| `forward` | **1.755** | 27.3% | |
| `gradient_reduce` | **1.015** | 15.8% | **21.4%** of the forward-plus-backward sum (4.737 s), consistent with the ratio of the old scorer on RTX 6000 (20%); inferred to come mainly from stragglers waiting for the slowest of the 8 processes |
| `optimizer` | 0.270 | 4.2% | |
| `batch_and_upload` | 0.216 | 3.4% | |
| Rest (`norms_clip_and_stats`, `advantage_reduce`, `values_and_gae`, `minibatch_setup`) | 0.193 | 3.0% | |

### 2.4 Component precision ceiling and short-history submodule breakdown (single L40S, no MPS)

**A. Precision comparison of the standalone 4-round advisor component** (`router_batches.pt` captured from the real `u25792`: 3,722 decisions, 205,993 candidates, 8 minibatches, but with randomly initialized advisor weights):

| Precision mode | Forward | Forward+backward | Relative to FP32 | Peak memory | Max logit difference (random weights) | First-choice flip rate (random weights) |
|---|---|---|---|---:|---:|---:|
| `fp32_triton_ieee` (current) | 13.99 ms | **44.20 ms** | 1.00× | 3,579 MiB | 0 | 0.00% |
| `tf32_lin_only` (`allow_tf32=True`, Triton still `ieee`) | 9.29 ms | **32.09 ms** | **1.38× (−27.4%)** | 3,579 MiB | `4.52e-6` | 0.13% |
| `tf32_all` (Triton also switched to `tf32`) | 8.71 ms | **31.01 ms** | 1.43× (−29.8%) | 3,579 MiB | `4.53e-6` | 0.08% |
| `bf16_amp_triton_fp32tf32` (BF16 autocast, Triton FP32 `tf32`) | 7.78 ms | **24.89 ms** | 1.78× (−43.7%) | 2,819 MiB | `6.10e-5` | 2.36% |
| `bf16_amp_triton_bf16dot` (BF16 autocast + BF16 dot product / FP32 accumulation) | 7.85 ms | **24.76 ms** | **1.79× (−44.0%)** | 2,819 MiB | `5.80e-5` | 2.34% |

**B. Short-history submodule breakdown of the full model** (8-match minibatch, 611 decisions, 12,706 candidates, **`mean_prefix = 68.6`, `max_prefix = 163`**, far shorter than the steady-state ~600):
- Standalone forward+backward (FP32): `candidate_router` **34.34 ms**, `private_decoder` **17.75 ms**, `stream_encoder` **7.75 ms**, `critic_1024x3` **0.90 ms**.
- With `autocast(bfloat16)` on globally for the whole model's forward and backward, the total time actually rose from **56.75 ms to 60.47 ms**: the `candidate_router` forward dropped from 10.27 to 7.50 ms, but the narrower `stream_encoder` (2.95 → 3.34 ms) and `private_decoder` (8.09 → 9.54 ms, with `SDPBackend.MATH` still computing in FP32) got slower.

---

## 3. Mac-local `u36000` cross-deal history comparison (measured)

Subject: the November 30 mainline final `u36000.slim.pt` (`obs_mode=card_counter_tribute`, +0.200 levels against DanLM), full actions `gd.ActionConfig.full()`, greedy play, Mac MPS GPU.

1. **Per-hand sensitivity (32 full matches, 7,371 actual decisions from the 2nd deal onward, code 0-based `round_index >= 1`):**
   - `FULL` vs clearing earlier deals (`ROUND`, keeping this deal's public stream and the true deal number): first-choice flip **3.11%** (2nd deal 1.45%, 3rd–4th deals 1.99%, 5th deal onward **3.70%**), mean TV **2.88%**, 95th percentile **11.83%**.
   - `FULL` vs splicing in earlier deals from another match (`SWAPPED`): first-choice flip **2.82%**, mean TV **2.48%**, 95th percentile **10.80%**.
2. **Duplicate full-match self-play (256 pairs / 512 matches, 6,130 deals in total, of which 5,618 are the 2nd deal onward):**
   - Self-check: for the first deal (`round_index == 0`), over 256 pairs, the mean per-deal net level difference is `0.0` and the maximum absolute value is `0.0`.
   - `FULL` whole-match win rate: **53.1% [49.0%, 56.6%]**.
   - Net level difference per deal over the whole match: **+0.034 [−0.017, +0.082]**; per deal from the 2nd onward: **+0.037 [−0.019, +0.089]**.

Conclusion: the direction leans positive (consistent with the November 27 widened version's +0.021 [−0.014, +0.057] / +0.048 [+0.014, +0.084]), but the 95% interval spans zero, so it has not been shown that cross-deal history necessarily wins more in self-play, though it is enough to support not permanently deleting the cross-deal channel.

---

## 4. Limitations and verification still to be added (stated explicitly, not extrapolated)

1. **The steady-state long-history (`prefix ≈ 600`) submodule breakdown errored in Part 2 and was not completed**: the script called the nonexistent `SequenceRolloutBuffer.clear_completed()` (`steady_breakdown rc=1`), so the exact shares of `private_decoder` and `candidate_router` at steady state are still to be measured. When re-measuring, first fix the clearing logic (use the buffer's real API, or just run several rounds and take small batches with long prefixes), covering a variety of real lengths and candidate counts.
2. **The numerical difference of TF32 has not been measured on a mature `router4` archive**: the `4.52e-6` and the 0.13% flip rate in the component timing come from a randomly initialized advisor (last-layer weight initialization multiplied by 0.01). Before formally enabling TF32, use the real training archive produced by job 23810 to measure FP32 vs TF32 first-choice flips on the same deals (especially positions with many candidates / wild-card usage / bomb breaking) and the single-step gradient difference.
3. **The `u36000` cross-deal test has limited scope**: it tested the previous generation's masked fused-scorer model, not the current unmasked `router4`; the `SWAPPED` probe splices in another match's prior history directly, without strictly matching history length and deal number; the result file saves only summaries and keeps no per-hand disagreement records.

---

## 5. Final engineering decisions and execution checklist (for cloud and local implementation)

### Decided to execute (by priority)

1. **P1 — Explicit `--tf32` switch (recorded in the archive, off by default, 23810 untouched)**
   - Add an explicit TF32 switch (for example `--tf32`, default `False`) in `HistoryPPOConfig`, `build_parser`, `RESUME_OVERRIDES` (recording the change) and `train/history_transfers.py` (`runtime_settings`), explicitly controlling `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` / `torch.set_float32_matmul_precision`, failing closed on conflict with `NVIDIA_TF32_OVERRIDE` or explicitly recording the value actually in effect; write it into the checkpoint `manifest` and `config`, and complete the CPU/CUDA unit tests.
   - **Do not change `input_precision="ieee"` inside the Triton kernel** (no extra whole-step gain measured).
   - After 23810 produces a real archive, run the 1-minute FP32 vs TF32 move-flip and gradient check script, and use it for the next formal training round only after it passes.
2. **P2 — Enable the decoder KV cache for old checkpoints separately (pure FP32, does not change the sampling distribution, resumable)**
   - Current state: [history_rollout.py](../../train/history_rollout.py#L1021) enables `decoder_kv_cache` only for `LEARNER`, so in [history_snapshot_batch.py](../../train/history_snapshot_batch.py#L769-L786) old checkpoints recompute the 3-layer decoder `kv_proj + k_norm` over the whole history at every step.
   - Change: have the old-checkpoint paged pool (`kv_pool`) also cache the decoder K/V when `--rollout-decoder-kv-cache` (or a separate opt-in switch) is on, or append incrementally and project only the new public tokens; keep FP32 numerical equivalence (complete CUDA/CPU bitwise/error gate tests), **not tied to "whole-row rotation"**.
3. **P3 — Optimize sampling-side `input_indexing` (pure FP32, zero numerical change, resumable)**
   - Current state: in the `prof_fp32` measurement, `input_indexing` ([history_rollout.py](../../train/history_rollout.py#L1274) `_plan` and [history_snapshot_batch.py](../../train/history_snapshot_batch.py) `merged_layout` / `decoder_extra_arrays`) consumes **0.600 seconds** per update.
   - Change: profile `_plan`, `ragged_index`, `merged_layout` and `decoder_extra_arrays` line by line, and compress to the minimum through vectorization / preallocated buffers / fewer Python dicts and repeated copies, keeping it exactly bitwise identical to the original path and passing all unit tests.
4. **P4 — Investigate minibatch load balancing across the 8 processes (squeeze out the straggler waiting inside the 1.015 seconds of `gradient_reduce`)**
   - First use the existing multi-process logs to tabulate, for each rank and each minibatch, the total candidates, history length and variance of forward-backward time, to confirm the root cause of stragglers; then design a lightweight balancing scheme that does not change the global 64-match sample distribution (for example, ranks pair up minibatches sorted by similar workload, instead of randomly landing several big deals on the same process in the same minibatch).
5. **P5 — Re-run the long-history steady-state (`prefix ≈ 600`) submodule breakdown → then decide whether to write a fused Triton kernel for `PrivateCrossDecoder`**
   - Fix the `bench` script and measure the exact share of each submodule at long-history steady state; if `PrivateCrossDecoder` has a large enough steady-state share, then open a project to write a Triton kernel with strict forward and backward gradient checks.
6. **P6 — Next-generation architecture (needs training from scratch): history stream Route A (this deal's complete raw stream + compressed summaries of past deals)**
   - After 23810 produces a strong archive, do the three-group comparison "real prior history vs mismatched prior history vs cleared", then decide the summary dimension and how to connect it.

### Deferred (not on the mainline)

- Dynamic candidate coarse ranking / Top-K fine ranking (protects the "divine move"; kept only as an offline fair study on the Mac after a strong `router4` archive).
- History stream Route B (this deal's stream only, used only as the Route A comparison).
- Advisor Triton kernel Split-C / elementwise fusion (smaller gain, ranked after P2–P5).
- Whole-row rotation Cohort of old checkpoints (would change the correlation of table companions, not done for now).
- Progressive/asymmetric loop depth (applies only to the shared-weight Loop branch).

### Explicitly rejected

- Reducing the number of processes per GPU (4→2→1 measured 16%–41% slower).
- Full-stack BF16 mixed-precision training and FP8.
- A full-GPU rules engine (the C++ rules engine is only 1% of a whole step).
- Asynchronous sampling-learning decoupling (IMPALA / V-trace rewrite).
- Direct 16-byte bitmap transfer to GPU memory + on-GPU expansion.
- Tuning with the `fused Adam` optimizer.
- Using `--window` truncated history as a speed-up switch (incompatible with the 3-layer decoder and the `next` auxiliary head, and slower).

---

## 6. Pointers to local artifacts

- Modal scripts and full raw logs (6 groups of `metrics.jsonl`, `gpu.csv`, `summary.txt`, `precision_breakdown.json`): `.work/speed-diag-2026-12-05/`
- Mac `u36000` cross-deal history comparison script and summary: `.work/speed-diag-2026-12-05/u36000_history_ablation.py`, `.work/speed-diag-2026-12-05/u36000_history_ablation.json`
