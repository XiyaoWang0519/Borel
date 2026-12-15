[中文](history-cuda-throughput-2026-09-28.md) | **English**

# History rollout: RTX 4090 throughput optimization (2026-09-28 UTC)

Status: complete. The GPU was rented for 1 hour 56 minutes 57 seconds; 800 result files were verified and downloaded, the instance was destroyed, and both the Vast API and the console confirm 0 instances remaining.

Main result: frozen-policy collection with the small model reached **3.48× / 1.58× / 1.46×** of the original version on the current policy / recent pool / wide pool respectively; the full round of a real short PPO loop is about **1.95×**. Final GPU tests: **1,192 passed / 11 skipped**. There is still room to optimize, especially small-batch policy calls in the wide pool; this round was bounded by the two-hour budget and full acceptance.

## Scope and invariants

Continued optimizing from the worktree at `42f70a49032273827a5f36bc71d7d72f765068d4`. The main repository was read-only.
Kept FP32, the full public history, the original candidate actions and sampling order, the PPO/GAE/reward/opponent-pool semantics and the dense reference.
The main matrix measures the sampling throughput of frozen policies, with a separate real PPO short loop. Neither can prove that playing strength improved; the short loop also cannot prove that total long-training time falls proportionally.

## Machine and budget

- Vast.ai Secure Cloud, machine `20082`, instance `53083880`, Maryland, USA.
- Single RTX 4090 24 GB; 50 GB disk; quoted price at creation including disk $0.783148148/h.
- Created 2026-09-28 01:59:27 UTC; destruction confirmed 03:56:25 UTC, before the hard deadline of 03:59:27 UTC.
- cgroup measured 30.6 CPUs, rounded down to 30 usable; the 255 cores of the affinity mask were not used as the quota.
- Python 3.12.14, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, driver 590.48.01.
- Linux engine source SHA256: `606ff1e735823cefb9968a974991bfc5ca325c2ef1cb8ea5a5540f174ce84096`.
- Linux extension SHA256: `3e2c9443bef716ce83a07b3daf7deddba8946b4d46373afeb4a9031311ee4834`.
- During the run there was an independent local destroy guard, a remote stop guard and result download every two minutes; after destruction both the local sync and the destroy guard had exited.
- The API and SSH credentials were kept only in restricted-permission files in an ignored directory; the uploaded bundle contained no credentials, historical training data or checkpoints.

Run bundle and raw evidence: `.work/vast-throughput-2026-09-28/`; downloaded results are in its `download/` subdirectory.

## Numerical boundary of strict replay

The original version's ordinary CUDA A/A replay is not bit-for-bit identical. The cause was located in the CUDA `index_add_` of `segment_log_softmax`: with the same input repeated 100 times, 100 runs differed, with a maximum absolute error of 9.536743e-7; with PyTorch deterministic algorithms enabled, none of the 100 runs differed.
So the strict A/B in this report uniformly enables deterministic algorithms, turns off TF32, and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`. This does not prove that the ordinary non-deterministic CUDA backend is bit-for-bit identical.
The original failure record is kept in `download/aa-wide-01/`, the deterministic A/A in `download/aa-wide-det-02/`, and the reduction probe in `download/results/reduction-probe.json`.

## First-round host-side comparison

32 environments, width 64, 2 layers, FP32, seed 2026092701; 8 chunks of 64 steps each time, the first 2 as warmup; each scenario run in the order `ABDEEDBA`.

- A: original `42f70a4`.
- B: local host-side optimization round3.
- D: B + reuse of the already uploaded prefix length.
- E: D + pinned asynchronous upload.

All 24 full replays match; the CPU cgroup throttling increment was 0 throughout. Host load was about 34–48, so shared-host noise is still possible.
B's median throughput over A is higher by about: current policy 38.3%, recent pool 26.3%, wide pool 23.7%.
Length reuse relative to B is -3.6%/+2.1%/-1.4%; pinned relative to D is -3.7%/-3.8%/+1.2%, so turning pinned on by default is not yet supported.
Raw matrix: `download/experiment-round4-01/report.json`; independent provenance check of A against the original preflight: `matrix-baseline-binding.json`.

## CUDA-specific fix and follow-up experiments

On CUDA, replacing the separate projections with `baddbmm` changes the last bit of FP32 and caused 81 attention checks to fail. The fix keeps the original row-by-row linear projections on CUDA and merges only the attention that matches bit for bit; after the fix 81/81 pass.

Next, the private-decision CUDA Graph, the public-history CUDA Graph, Triton KV byte movement and their combinations were measured separately. All graph-building and invalidation-cleanup costs are recorded separately; the final speed is based on the full collector.

## Formal results for the small model

round8, 32 environments, width64 / layers2 / heads4, 64 steps × 8 chunks, the first 2 as warmup; each scenario `EAQVWWVQAE`, same RTX4090, same engine, same seed. All 30 full replays match the original A bit for bit.

Units are decisions per second; the table shows the median of two independent processes, including graph building during collection and learner KV invalidation.

| Scenario | Original A | Host-optimized E | Private graph + attention Q | Q + Triton min4 V | Q + Triton min8 W |
|---|---:|---:|---:|---:|---:|
| Current policy | 1030 | 1373 | 2822 | **3587** | 3487 |
| Recent pool | 611 | 783 | **967** | 943 | 898 |
| Wide pool | 441 | 570 | 645 | 625 | 652 |

- Current policy V/A is **3.48×**; recent pool Q/A is **1.58×**; wide pool Q/A is **1.46×**.
- Wide pool W/Q is only about 1% higher, not enough to treat W as a stable winner; two processes also cannot pick a universally best value for Triton's min4/8. For multi-policy pools, keep Q first, and measure Triton separately for the target workload.
- The formal version is limited by a 512 MiB total graph budget, and the capture and eviction costs of recent/wide are truly counted in the timing. The wide pool still has clear room for optimization.
- These are frozen-policy collection speeds; 3.48× cannot be written directly as the speed-up of the whole PPO training. The 5–10× host-overhead target of the original handoff has also not been shown to be reached.
- To prioritize completing the full acceptance, this round did not finish the final large-model performance matrix. The earlier round6 short replays with width128/layers4/heads8 matched four times, but cold start and sample size were insufficient, so no stable large-model speed-up is reported from them.

Evidence: `download/experiment-production-small-08/report.json`. The dedicated real PPO/cache acceptance gives **17 passed**; another collection covering sampling, graphs, cache, movement and bit-exact attention gives **399 passed / 3 skipped**, where the 3 skips are CUDA stream items that do not apply under CPU parameters.

## Formal implementation

All new capabilities are explicit switches:

- `--rollout-batched-attention`: merges private attention calls; the CUDA separate projections keep the original computation order.
- `--rollout-private-graphs`: captures only the private decision state; candidate scoring, normalization and sampling stay eager. The cache is aligned by shape/stride/floating-point address, the full model structure is verified once during collection, and the numerical backend and CUDA stream are verified on every call.
- `--rollout-graph-budget-mb 512`: all policies share the retained-graph budget, with at most 128 MiB/32 graphs per policy; a budget that is too small falls back. Transient memory during graph capture may exceed the retained budget.
- `--rollout-triton-cache --rollout-triton-min-batch N`: merges KV writes and packing with uint32 movement, without changing any floating-point computation. Small batches can fall back to the original path; explicitly enabling it without Triton raises an error directly.

Graphs retain independent references to parameter storage, which lets in-place Adam / load_state_dict updates be read as new values; replacing the model, storage, structure or numerical backend invalidates the graphs. The public KV is still cleared with learner updates. A synchronous `collect()` interval requires frozen parameters and model structure; it is not an interface that can run concurrently with training.
The Triton pointer table keeps storage references and records the stream used, and a cross-stream call is rejected before reading or writing the cache; clear/prune releases the references of retired histories. Neither cache is written into the model checkpoint.

When an old checkpoint is resumed, the training configuration in the checkpoint is used, which is the existing behaviour. Merely adding the new switches on the command line does not automatically switch an old checkpoint to the new path; after creating a new training configuration or migrating the resume configuration with a record, verify the actual switches in the run manifest.

### Freeze and acceptance

- Final production-candidate round8 source: `aec0c4fed31e034be978f638a7e8c7258b0eadb072a7a6b15cd3dcb7cc4c35d7`.
- Uploaded source bundle: `1422a6b9a999d03565c02d2d48bbfe138d26517062e2f3e5483ec807564a6377`.
- Original A baseline bundle source: `4cf71f9690b8cd87df0627a7a3d74be3d5b1ee7d037ac03953ed1d02838521d3`. A and the candidate each bind their own diagnostic harness digest, using a consistent replay protocol; the harnesses are not byte-for-byte identical.
- Formal benchmark runner: `4c705b2242c330c310f30653ef6e301144e835673bd8f4fd8b4f7e3e820eaa83`.
- round8 full local suite: **1,019 passed / 198 skipped, 91.41 seconds**. Evidence for CUDA-conditional items is the remote results.
- Before and after every trial, the formal runner binds the source, engine binary, GPU UUID, PyTorch/CUDA, deterministic/TF32 settings, the real test XML and the script digest; a failure or mismatch does not produce an accepted summary.
- Timing includes collection of each measured chunk and learner KV invalidation; graph-building overhead is within collection. Hashing, initialization, PPO learning and final cleanup are not counted in the frozen-collection speed.

## Options excluded or not yet adopted

- Pinned upload of the whole input: the same-machine mirrored comparison showed no stable gain, so it is off by default.
- CUDA separate-projection `baddbmm`: bit-for-bit check failed; the original CUDA projection path was restored.
- Public-history CUDA Graph: the existing full-collection experiment showed insufficient gain, so it did not enter production code.
- The experimental prototype had no global private-graph budget, retaining about 603/721 MiB for recent/wide; the formal default cap is 512 MiB. So the prototype numbers cannot directly stand in for the formal code's numbers.
- Bit-for-bit consistency of ordinary non-deterministic CUDA, long-training throughput and strength gains are all not inferred from the frozen-policy experiments.

## Prototype screening results (not final production speed)

All 36 serial processes of the V5 prototype finished, and the full digest equals the original A's digest for the same scenario. Order per scenario `ETQRFSSFRQTE`, with the rest the small/32env configuration above. Unit: decisions per second, median, including learner KV invalidation.

| Scenario | E eager | T attention | Q private graph + T | R Q + Triton | F R + public graph | S F + scatter |
|---|---:|---:|---:|---:|---:|---:|
| Current policy | 1455 | 2014 | 3068 | 3696 | 3347 | 3492 |
| Recent pool | 808 | 913 | 919 | 967 | 881 | 947 |
| Wide pool | 573 | 627 | 708 | 662 | 601 | 618 |

Recent-pool Q gave 1022/816 on its two runs; although the capture/hit/miss counts were exactly the same, there was still clear timing fluctuation, and two processes are not enough to rank small differences stably. The public-graph combination had no consistent gain and did not enter the production implementation.
In V5 the collector explicitly establishes a synchronous collection interval, moving the full structure check from every call to the start of the interval, while keeping the stream/autocast/numerical-backend check on every call. This does not allow concurrent parameter updates within the interval; a controlled V4/V5 speed comparison was not completed separately.

Raw evidence is in `download/experiment-v5-full-02/report.json`, and the independent analysis in `.work/vast-throughput-2026-09-28/v5-analysis.md`.

## Directions that can still be optimized

The final source9 uses Q + Triton min4, running one ordinary reference process and one profiling process each for current/wide: 32 environments, 32 steps × 3 chunks, the first 1 as warmup. Full replays match in both scenarios. Evidence is in `download/experiment-profile-source9/report.json`; that report accepts only replay consistency and explicitly does not accept performance conclusions.

For the same 2,048 measured decisions, the numbers of policy/scoring-head/public-encoding calls are 64 for current and 556 for wide, a difference of **8.69×**; the average policy batch sizes are **30.875 / 3.543**. In wide's cProfile cumulative time, public encoding is 1.989 seconds, candidate scoring 0.471 seconds, and collection in total 4.679 seconds; of these the public KV `_signature` check accounts for 556 calls and 0.193 seconds cumulative. These are host-side attribution clues and cannot be taken as shares of GPU time or an expected speed-up.

In a simulation of a separate shape key for the candidate scoring head, when a shape is observed 3 times before a graph is built, the replay share in the measurement phase is only **1.56%** for current and **27.88%** for wide; when observed 8 times it falls to **0% / 6.65%**. The simulation does not include actual capture cost, graph memory budget and lifecycle, so speed cannot be predicted from it.

On this basis the following order is kept, all needing new experimental verification:

1. Measure env32/64/128 and cross-policy-identity attention batching, giving priority to reducing fragmented wide-pool batches; keep the original projection shapes and sampling order. Changing the number of environments changes the training configuration, so strict A/B has to be done within each configuration.
2. Try reusing the public KV parameter-metadata check within a synchronous collection interval; keep the invalidation contract for model changes, cross-stream calls and learner updates.
3. Collect longer wide-pool candidate shape statistics first, then decide whether to build graphs for the candidate scoring head; padding that changes FP32 GEMM results is forbidden.
4. Introduce environment workers only when profiling of the final path supports it; keep the sampling/PPO-update barrier to avoid mixing in old-policy data.

The raw analysis is in `.work/vast-throughput-2026-09-28/remaining-optimization-review.md`. These directions show that optimization is not exhausted; what ended this round was the rental budget.

## Test-isolation fix found during final acceptance

The full GPU suite did not finish within the four-minute limit the first time and exposed test-isolation and packaging problems, so it cannot count as passing.

- The old `test_history_ddp.py` unconditionally turned off deterministic mode in `finally`, so later bit-for-bit CUDA replays used non-deterministic `index_add_`. The minimal reproduction is 27 passed then 1 failed, with a difference in the last FP32 bit of the entropy accumulation.
- Fixed the deterministic/warn-only handling before entering DDP recovery; two strict-replay test groups set deterministic FP32 themselves and restore the backend on exit.
- Six OGD fixture tests need `tests/fixtures/ogd_trace_sample.jsonl`. The original benchmark source whitelist did not include JSONL, so it was uploaded separately with recorded SHA256 `9b89e2133a531a12e2d4485e4de4b147f48d687e1ac943b49c7f7195f50ec2dd`. This is a static test sample in the repository.
- Final round9 source: `c1765e5c239f5d06fc88a94d2b33cd1d3d9649e87b68942183262e48f748276b`; bundle SHA256 `79159f4127c2783a88f74914a2193b4bdc8b7928b19a1e38843dcdef1e91d4f1`.
- Compared with round8, **only three test files changed; all production code is byte-for-byte identical**. The per-file difference receipt is in `source8-to-source9-delta.json`. So the performance table still belongs to round8, where it actually ran, and does not pretend the round9 performance matrix was rerun.
- After the fix the full local suite again gives **1,019 passed / 198 skipped, 91.55 seconds**.
- The asynchronous raw-pointer stress test **passed 20/20**, covering immediate release right after a pending kernel across allocation streams, rebinding, prune/clear and same-size memory filling; the check happens after the release and memory pressure. Evidence: `download/results/triton-async-lifetime.json`, total time 6.09 seconds.

The 17 training configurations and the one JSONL fixture each have their own packaging manifest; the shared gd extension is loaded by spawn/CLI child processes through a checked symbolic link, and the source, engine, configuration and fixture digests are verified before and after the tests.

## Use and reproduction

The Q combination for a new training configuration uses `--causal-sdpa --rollout-kv-cache --rollout-batched-attention --rollout-private-graphs`.
For workloads tested so far that are dominated by the current policy, add `--rollout-triton-cache --rollout-triton-min-batch 4`.
Keep the default FP32; the optional switches above remain off by default. The actual CUDA numerical backend must be taken from the manifest.

Single-process diagnostic example (run in a Linux environment with compatible CUDA/PyTorch/Triton and a compiled gd; the output directory must be unused):

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 GUANZERO_PINNED_UPLOAD=0 PYTHONPATH=python:oracle:. python - <<'PY'
import torch
from bench.history_host import main
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
main(['--device', 'cuda', '--case', 'current',
      '--output', '.work/throughput-replay-current',
      '--envs', '32', '--width', '64', '--layers', '2', '--heads', '4',
      '--steps', '64', '--chunks', '8', '--warmup', '2', '--seed', '2026092701',
      '--batched-private-attention', '--private-graphs',
      '--triton-cache', '--triton-min-batch', '4'])
PY
```

The full matrix script and its notes are kept in `.work/vast-throughput-2026-09-28/production_campaign.py` and `PRODUCTION_CAMPAIGN.md`. The report JSON keeps the result summary and hash of every accepted process; the raw logs, source bundles, test XML and lifecycle receipts are all kept in the same ignored directory.

The final round9 remote full `tests/` suite passes: **1,192 passed / 11 skipped, 309.66 seconds**; the source, shared engine, 17 configurations and static JSONL fixture digests are identical before and after the run. Receipt: `download/experiment-full-gpu-09/receipt.json`, with the full test XML and log in the same directory. The first failure/timeout and the minimal reproduction logs are kept and were not replaced with success logs.

## Real PPO short loop

source8, same card, same seed, width64/layers2/heads4, 32 environments, 32 steps × 6 updates, the first 2 as warmup, 2 epochs / minibatch_matches4, order `EAQVE`.
All five processes are strictly identical: after every collect, learn and update, the hashes of the full trajectory, public history, model, critic, Adam state, population and each RNG all match. The 4 measured updates of each process actually learned, 34 minibatches in total.

| Variant | Raw full-round timed DPS (including diagnostics) | DPS after removing separately measured hashing overhead |
|---|---:|---:|
| Original A | 715 | 749 |
| Host-optimized E (median of two) | 969 | 1027 |
| Q private graph + attention | 1366 | 1481 |
| V Q + Triton min4 | 1392 | 1525 |

V/A is about **1.95×** on the raw full round; about **2.04×** after removing the measured diagnostic interval. Only E was repeated twice, with A/Q/V once each, so this is still a short engineering probe and cannot be generalized to a stable long-training multiple.
Here "full round" means the `update()` wall time in the measurement phase, covering collect, learn and the verification inside the function; it excludes initialization, warmup and the extra state hashing after `update()` returns.
Hashing adds synchronization and downloads data; after verification the original pointer of `buffer.data` is restored so that normal compaction work is still inside the learner timing. Even after subtracting the verification wall time, measurement disturbance remains.

The six updates produced three real snapshots, but the match in this short run had not yet ended, and all 128 seats were still bound to the learner; so it includes real learning and snapshot generation but **does not cover the actual training throughput of the recent/wide pools**.
The first attempt of A failed at initialization because the original benchmark archive lacked `source-identity.json`. Before writing it back, all source-file digests of the original preflight were recomputed and matched, with the source unchanged; the original failure record and the write-back receipt are kept. Evidence of the successful retry: `download/experiment-ppo-throughput-08-retry/report.json`, with runner v2 `f736356d121251e0ca3a744686abc80d83d308e40f70143cba2087176d3fe27f`.

## Download, destruction and cost

- Downloaded **800 files, 34,201,098 bytes**, with per-file SHA256 and size all matching and 0 errors; the manifest SHA256 is `52e7b01f43f28329be4636d012befb8686667afb5140dcc443434b82e42d86b7`.
- Local verification receipt: `.work/vast-throughput-2026-09-28/artifact-verification.json`; remote manifest: `download/artifact-final-manifest.json`. Failed attempts, test XML, raw logs and source bundles are all kept.
- On 2026-09-28 at **03:56:25 UTC**, Vast returned destruction success; the API then showed `instances: 0`, `owned: null`; refreshing the console showed **Instances (0), No instances found**. Original path of the destruction screenshot: `.work/vast-throughput-2026-09-28/teardown.png` (at the 2026-10-06 documentation check, this local file did not exist).
- From creation to confirmed non-existence was **7,017.46 seconds (1 hour 56 minutes 57 seconds)**. At the observed unit price, compute and disk cost is estimated at **$1.5266**; traffic charges were not separately verified. The final console balance was **$8.47**, about **$1.53** lower than the $10 after top-up.
- Lifecycle and cost receipts: `.work/vast-throughput-2026-09-28/teardown-summary.json`, `status-after-destroy.json`, `lifecycle.jsonl`. The source modifications are kept in the current worktree, uncommitted; the main repository was not changed.
