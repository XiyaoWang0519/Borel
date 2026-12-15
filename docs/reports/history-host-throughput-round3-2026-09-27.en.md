[中文](history-host-throughput-round3-2026-09-27.md) | **English**

# Local Throughput Optimization: Rounds 2 and 3 and the CUDA Follow-up

Date: 2026-09-27. Workspace: `GuanZero-throughput`, branch `throughput-2026-09-27`.
Baseline: `42f70a49032273827a5f36bc71d7d72f765068d4`.

## Current conclusion

KV/memory consolidation, whole-step data movement and same-policy private attention batching are now done.
In the final CPU comparison, the default optimized build raises current/recent throughput by about **10.0%/11.5%**;
with private attention batching enabled the gain is about **18.9%/17.0%**.
The corresponding observation for wide is **16.1%/29.8%**, but the host slowed down noticeably in the second half of the test, so that number cannot be taken as a stable gain.
The full replay digests of all 18 runs match the baseline.

The full Python regression is **901 passed, 123 skipped** (33.14 seconds). The skipped items include CUDA and optional dependencies.
The cross-policy experimental prototype has another **29 passing tests** and is not wired into the official collector.

**The next step needs an NVIDIA GPU on Vast.ai.** This machine has no CUDA, so we cannot verify whether batched computation selects different
CUDA kernels, the real synchronization cost, or the bitwise equivalence and benefit of CUDA Graph.
The goal of cutting host overhead per decision by 5–10 times is still not met. Everything below is frozen-policy sampling diagnostics,
with no optimizer updates, and is neither official training throughput nor a playing-strength result.

## Completed code

The first round's candidate-index reuse, position-table caching and cache prune optimizations are kept; this round adds:

- `train/history_inference.py`: the unused tails of KV and memory are zero-initialized, and when capacity suffices the valid views are stacked directly,
  reducing the full per-stream rewrite; singleton KV uses views of the same shape/stride.
  The output memory still owns separate storage so later appends cannot change earlier results. When capacity is insufficient the original fill path is used.
  The parameter signature walks modules and parameters directly, preserving shared-object deduplication, version changes, replacement, and device/dtype invalidation detection.
- `train/history_transfers.py`: packs mixed dtypes by bytes, preserving the original bit pattern and alignment.
  CUDA uses one transfer and then restores the per-field views; CPU keeps the direct-view path.
  The public-history append fields use the same tool. The current transfer is blocking; pinned/asynchronous buffers are not yet adopted.
- `train/history_rollout.py`: prepares this step's inputs for all policy identities first and uploads the decision fields once;
  each policy keeps its original weights, caches and sorted-identity sampling order; the decision results of all policies are downloaded once at the end.
  The entropy reduction and Python accumulation order are unchanged. The public-history append still runs per identity, so the whole step does not have just one H2D.
- `train/history_model.py`: the one-row-one-stream layout of the same policy can merge private SDPA.
  The q/out projections use `baddbmm`, which preserves the original single-row GEMM shape and stays bitwise identical on CPU.
  An ordinary batched `Linear` changes the floating-point results and was not adopted.
- `train/history_ppo.py`: adds `--rollout-batched-attention`, compatible with config/manifest/population resume.
  This switch is off by default, pending CUDA acceptance.
- `bench/history_host.py`: supports CPU/CUDA, CUDA RNG digests, peak GPU memory, device info and synchronized timing.
  It builds no critic or optimizer and releases diagnostic buffers per chunk; the baseline and the candidate use the same tool.

The full public history, FP32, canonical candidates, rewards, PPO/GAE and population semantics are preserved.
The main repository's code and evaluation processes were not modified. The C++ engine was not modified.

## Final CPU benchmark

macOS 27 arm64, 14 logical CPUs, PyTorch 2.14.0; 1 thread each for PyTorch and the engine.
32 envs, width 64, 2 layers, 4 heads, auxiliary response, full history, SDPA + KV.
Snapshots use different random weights and are frozen; seat identities use the production population assignment logic.

Each run is 8 chunks × 64 steps; the first two chunks are warm-up and the last six, 12,288 decisions in total, are timed.
Each scenario runs in the order **A–B–C–C–B–A**: A baseline, B default optimized, C additionally with private attention batching.
Each cell is the median throughput of that version's two independent runs. Timing runs with profile/cProfile off.
The code was frozen during the final timing, with no concurrent tests or probes in this task; other system load was not controlled.

| Scenario | A decisions/s | B decisions/s | C decisions/s | B / A | C / A |
|---|---:|---:|---:|---:|---:|
| current | 3203 | 3523 | 3809 | 1.100× | 1.189× |
| recent | 2195 | 2449 | 2569 | 1.115× | 1.170× |
| wide | 1795 | 2084 | 2330 | 1.161× | 1.298× |

For wide, A dropped from 1956 to 1633 decisions/s, B from 2293 to 1874, and C from 2419 to 2240.
Interleaving the order still cannot remove this non-stationarity, so wide is reported as an observation only.
In the previous round, C versus A for current/recent/wide was 1.129×/1.161×/1.211×;
at that time q/out still ran row by row and there was brief local validation activity, so it is not mixed with the final data.

The average policy batch sizes are 30.77, 6.38 and 3.66; the maximum common prefixes are 1015, 989 and 955.
The bitwise test of private attention additionally covers a synthetic encoding of length 2403; the 2403 public events of the full KV history
pass the existing cache/dense tolerance check. Neither was used in this throughput table.

### Call-count evidence

The same wide replay, each run separately under cProfile. The digests agree, and the counts cover the six timed chunks.

| Call | Original A | Final C |
|---|---:|---:|
| SDPA | 18,584 | 9,937 |
| explicit Tensor.copy_ | 125,706 | 69,778 |
| linear | 89,593 | 69,497 |
| baddbmm | 0 | 2,802 |
| torch.stack | 0 | 8,593 |
| sinusoidal | 3,346 | 195 |
| consolidate all identity caches | 384 | 1 |

stack also copies data internally, so the above does not mean total memory traffic fell by the same proportion, and it is certainly not a CUDA launch count.
In the final profile about 67.7% of the time is in the public cache/consolidation and 24.7% in the actor/sampling;
SDPA itself is about 2.56 seconds. Engine pending + step is about 0.038 seconds.
So there is still no evidence from the current bottleneck for making the engine multi-process; the net benefit of IPC needs to be measured separately.

## Equivalence verification

The 18 unprofiled runs, and the final wide profile, all match the original baseline digest per scenario:

| Scenario | Full-replay SHA-256 |
|---|---|
| current | `601aaa2c4daca2a19dd2684bd7e0f093eea5f37bbb1eae25f69a4230f203cbd1` |
| recent | `9d268c2e964a744ba15285728166139734e204c6a199c8a0d3cc61815174a6f7` |
| wide | `0424fea16eabe07e43105e8549afef8c0d0c6e078813029ca3671ce6231eb44c` |

The digest covers every step's actions, compact buffer, logp/behaviour_logp, rewards/trajectories, the full public stream,
identities, the sampler/global/population RNG, untimed statistics and the initial weights; at the end it checks that the weights are unchanged.
This proves the equivalence of the CPU trajectories above and cannot replace a same-device CUDA A/B/C verification.

The regression covers three response modes, dense/KV, mixed identities, epsilon/temperature, long prefixes,
cache growth/clearing/parameter replacement, and mixed dtype, floating-point special bits, and non-contiguous/scalar/empty-array transfers.
The full tests ran in an environment that allows shared memory and local inter-process communication; log:
`.work/history-host-round3/full-tests.log`.

## Directions explored but not yet integrated

- **Cross-identity batching:** ordinary vmap and candidate padding change the CPU floating-point bits and are ruled out.
  A prototype of grouped baddbmm with different weights but strictly identical shapes passes 29 tests, covering widths 32/64/128,
  three response modes, public/private/head/KV and RNG; there is no full collector/CUDA acceptance yet.
- **Real-shape limits:** over the 64 timed vector steps of the wide trajectory, the 530 private calls can be divided into 241 groups
  (a 2.20× theoretical call reduction), KV goes 533→416 (1.28×), and head 530→429 (1.24×).
  Packing cost is not yet counted; strictly same-shape cross-identity batching cannot on its own support an overall 5–10×.
- **Engine sharding:** 8 envs split into 3 shards of unequal length; on two seeds that include a uint64 overflow boundary,
  8,192 decisions, 11,003 public events, 107 rounds of rewards and one match end are bit-for-bit identical.
  This verifies only the seed derivation of the non-styled engine, and includes no IPC, neural actor or throughput gain.

## CUDA follow-up order

1. Vast Secure Cloud with a fixed machine ID; first confirm that the actually available CPU under cgroup/cpuset is ≥ 16.
   Save the GPU, driver, PyTorch/CUDA, CPU quota, engine binary and source hashes.
   This report did not query live inventory/prices and did not power on any machine; the old handoff quote cannot be taken as the current price.
2. Compile the Linux `gd` once in the same container, shared by A/B/C. FP32, TF32 off.
   A uses the baseline code with the same new benchmark; B/C use the frozen candidate.
3. Run the CUDA equivalence tests first, then a short two-chunk run to verify the full digest. If C has any bitwise difference, keep it off
   and locate the specific operator; allclose does not stand in for the exact gate at this stage.
4. After that passes, measure current/recent/wide with the same-machine A–B–C–C–B–A order, profiling in separate runs.
   Record CPU submission, CUDA launches, kernels, H2D/D2H, synchronization and GPU memory.
5. By the actual bottleneck, first implement a deterministic private/head CUDA Graph, keeping sampling in the original outer order.
   Use fixed addresses, strict shapes and a bounded graph cache; test repeated replays, weight updates and identity replacement.
   Afterwards evaluate cross-identity private batching, history-append batching and pinned staging.
6. Finally measure the fixed workload of a full collect+learn; before optimizing the training loop keep the version barrier,
   fixed sampling step count and central RNG. Before renting a machine, fix the cost cap and an independent auto-destroy, and set a timeout per case.

Benchmark command (run from the corresponding source directory; C adds `--batched-private-attention`):

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:oracle:. \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m bench.history_host --device cuda --case wide \
  --envs 32 --width 64 --layers 2 --heads 4 --response-mode auxiliary \
  --torch-threads 1 --engine-threads 1 --steps 64 --chunks 8 --warmup 2 \
  --output /workspace/results/wide-A-0
```

## Frozen artifacts and reproduction

- Summary: [history-host-throughput-round3-2026-09-27.json](data/history-host-throughput-round3-2026-09-27.json).
- Final raw results, scripts, logs and profiles: `.work/history-host-round3/`.
- Previous round: `.work/history-host-round2/`; the [first-round report](history-host-throughput-2026-09-27.en.md) keeps the historical data.
- GPU kit: `.work/history-host-round3/gpu-kit/`. It contains the baseline, the candidate, the experimental prototype and the manifest;
  the candidate package contains no Mac extension or keys. The prototype did not become production code.
- Candidate source SHA-256: `1a7dc3d9dabc78a058c1847c0d0ef2ce8847636aa2a83d51a10893f04d269f25`.
- Engine source SHA-256: `606ff1e735823cefb9968a974991bfc5ca325c2ef1cb8ea5a5540f174ce84096`.
- Local extension SHA-256: `f7b7af5a34fd4c2e0b5c3c2cc7ed53bec31f3149c477daf63b81ebdfb85911fe`.

The current changes have not been committed or merged. The Vast lifecycle script, CUDA Graph and multi-actor collector are not yet implemented.
The concrete dependency for stopping this round is real-hardware CUDA acceptance and profiling; it cannot be taken as a claim that all optimization room is exhausted.
