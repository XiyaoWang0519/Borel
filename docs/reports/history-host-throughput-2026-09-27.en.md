[中文](history-host-throughput-2026-09-27.md) | **English**

# Local history-policy sampling optimization: round one

Date: 2026-09-27. Workspace: `GuanZero-throughput`, branch `throughput-2026-09-27`.
Baseline: `42f70a49032273827a5f36bc71d7d72f765068d4`.

This page keeps the round-one history. For the current implementation, the full regression and the CUDA follow-up, see the
[round two and three report](history-host-throughput-round3-2026-09-27.en.md).

## Conclusion

With the full public history, FP32, all canonical candidates, policy identities, sampling order and PPO data all preserved,
the wide pool was faster by **11.5% and 8.0%** in two local A–B–B–A rounds.
The baseline and the modified version have identical full-replay digests in all three scenarios.
This is a first-round CPU frozen-sampling diagnostic and has not yet reached the goal of cutting host overhead per decision by 5–10 times.
CUDA throughput and bitwise equivalence on the device must still be accepted on the fixed Vast machine.

The full Python regression finally stands at **803 passed, 33 skipped**: inside the sandbox 790 passed at first,
and 13 process-communication test cases failed or errored on shared-memory/loopback-port permissions; once local process permissions were obtained,
all 13 passed. The skipped ones include CUDA and optional environment dependencies. The C++ engine was not modified.

## Checking the handoff basis first

The `comparison.json` in the main repository that the handoff pointed to did not yet exist at the time of checking.
This work only read the existing `screen-202609272{1,2,3}*/local/results/*/train/metrics.jsonl`,
merged the original run and the resumed run by update number, and took the last 512 updates:

| Last two digits of seed | Large model, recent pool: sampling s/update | Large model, wide pool: sampling s/update | Recent pool: policy batches/update | Wide pool: policy batches/update |
|---|---:|---:|---:|---:|
| 21 | 4.863 | 4.937 | 469.4 | 622.1 |
| 22 | 4.627 | 4.679 | 470.7 | 624.4 |
| 23 | 4.597 | 4.606 | 465.0 | 618.2 |

The wide pool makes about a third more policy calls, but late sampling time was not consistently 20% slower.
These runs differ in concurrency, host and recovery, so the time cost of pool width cannot be isolated from the logs.
Therefore this work measures current, recent and wide together, using a controlled frozen-policy diagnostic.

## Changes

- `train/history_model.py`: the integer index of the decision that each candidate belongs to is generated once by the collector and reused;
  when one stream corresponds to one decision, a known row slice replaces the per-stream device `nonzero`.
  The original per-match attention shapes and floating-point operation order are kept; the learner and other layouts keep the generic path.
- `train/history_inference.py`: each KV cache reuses a position encoding and integer position table
  matching its exact capacity, width, device and dtype. They are replaced when the capacity changes, invalidated on clearing or parameter changes, and counted in the cache bytes.
- `train/history_rollout.py`: the KV cache is reorganized only after the seat-identity assignment changes.
  CUDA sampling results are fetched merged through byte views, preserving the bit patterns of int64 actions, FP32 probabilities and FP64 entropy statistics.
  Each learner policy batch goes from five host reads to one, and a snapshot from two to one;
  the CPU path reads tensors directly, avoiding extra packing. The device reduction of entropy and the order of step-by-step accumulation are preserved.
- `bench/history_host.py`: adds a frozen-policy benchmark without an optimizer, supporting the real identity-assignment logic,
  snapshots with different weights, per-identity batch statistics, staged timing, cProfile and per-chunk replay digests.

Cross-identity batching and multiple actor processes are not implemented in this round. Different identities still use their own weights and caches.

## Benchmark conditions and results

- macOS 27 arm64, 14 logical CPUs, PyTorch 2.14.0; 1 thread each for PyTorch and the engine.
- FP32, 32 environments, width 64, 2 layers, 4 heads, `response_mode=auxiliary`, full history, SDPA + KV.
- Seed `2026092701`; current has no snapshots, recent has 4 snapshots, wide has 16 snapshots plus the latest 4 as a tail.
  The snapshots are initialized with different seeds and frozen, and seats are chosen through the production `HistoryPopulation.assignment`.
  They are not trained opponents, so no actual policy strength or formal training throughput can be inferred from them.
- Each run has 8 chunks × 64 steps × 32 decisions; the first 2 chunks are warm-up and the last 6 are timed (12,288 decisions).
  The learner KV cache is rebuilt for each chunk; the raw history keeps growing, and the diagnostic buffer is released after each chunk.
- Each scenario runs serially as A–B–B–A, with A the archived baseline and B the modified version.
  Each cell is the median throughput of the two runs of that version; profile/cProfile are off during timing.
- During the first round there were brief targeted tests; in the second round there were no concurrent tests or other performance benchmarks of this task.
  Other applications on the system could still produce load, so both rounds are kept and small differences are not taken as stable gains.

| Scenario | Round 1 A → B (decisions/s) | Round 1 speedup | Round 2 A → B (decisions/s) | Round 2 speedup |
|---|---:|---:|---:|---:|
| current | 3266 → 3415 | 1.046× | 3023 → 3037 | 1.005× |
| recent | 2125 → 2172 | 1.022× | 2003 → 2229 | 1.113× |
| wide | 1841 → 2053 | 1.115× | 1909 → 2062 | 1.080× |

No stable gain was confirmed for current; the gain for recent fluctuates noticeably; wide has a positive gain in both rounds.
The largest sampling prefixes are 1015 public events for current, 989 for recent and 955 for wide.
An existing long-history test also covers 2403 events, but that length was not included in this round's throughput measurement.

| Scenario | Mean decisions per policy batch | Policy batches in the 384 timed vector steps |
|---|---:|---:|
| current | 30.77 | 384 |
| recent | 6.38 | 1862 |
| wide | 3.66 | 3245 |

Timing includes the action log and batch counting; digests, weight checks and disk output are outside the timed interval.
There is no learner update, so these numbers cannot be compared directly with the full training-update speed in the handoff.

A separate cProfile of wide shows that in the optimized version about 67.5% of sampling time is in the public-history cache/reorganization,
and 24.5% in the actor and sampling. The timed interval still has 18,584 SDPA calls and 125,706 tensor copies;
this round did not reduce these calls. On CPU, SDPA itself takes about 2.50 seconds, about a third of that profile,
so the total time of the cache path cannot all be counted as Python host overhead.

## Bitwise verification

With the same seed, the two timed rounds of both versions give the following digests; the separate staged diagnostic of wide also matches:

| Scenario | Full-replay SHA-256 |
|---|---|
| current | `601aaa2c4daca2a19dd2684bd7e0f093eea5f37bbb1eae25f69a4230f203cbd1` |
| recent | `9d268c2e964a744ba15285728166139734e204c6a199c8a0d3cc61815174a6f7` |
| wide | `0424fea16eabe07e43105e8549afef8c0d0c6e078813029ca3671ce6231eb44c` |

The digest covers the per-step actions, the full compact buffer (including both logp values), trajectory ownership/end and reward records,
public streams, seat identities, sampler/global/population RNG, untimed statistics and the initial policy weights.
It does not include the internal KV storage layout or timings. Each run also checks that the ending weights equal the initial weights.

The added tests cover the three response modes, dense/KV, mixed policies, temperature/epsilon,
position-cache growth/reset/weight and device changes, and byte-packed int64 extremes, special floating-point bits,
non-contiguous tensors, scalars and empty arrays. The CPU checks pass; the corresponding CUDA cases are kept, pending a run on real hardware.

## Reproduction and evidence

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:oracle:. \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.work/external/danlm-venv/bin/python \
  -m bench.history_host --case wide --chunks 8 --warmup 2 \
  --output .work/history-host-reproduce
```

`--case` supports `current/recent/wide`. Adding `--profile --cprofile` helps locate overhead,
but its timings must not be mixed into the table above. The baseline is unpacked from `git archive 42f70a4`; after copying the same
`bench/history_host.py` and the currently verified `gd` extension, it is run with the same command.
Compare the `exact_sha256` in `result.json`; if they differ, locate the difference by `chunks[].exact.parts`.

- Summary: [history-host-throughput-2026-09-27.json](data/history-host-throughput-2026-09-27.json).
- Raw runs, baseline archive, ABBA script, profiles and logs: `.work/throughput-2026-09-27/`.
- Engine source digest: `606ff1e735823cefb9968a974991bfc5ca325c2ef1cb8ea5a5540f174ce84096`.
- Engine extension digest: `f7b7af5a34fd4c2e0b5c3c2cc7ed53bec31f3149c477daf63b81ebdfb85911fe`.

## Next round

1. Reduce the per-step repacking of the full KV/memory, keeping the contracts for stream reordering, growth, cross-match eviction and weight invalidation.
2. Batch the private-query attention, then evaluate batched inference across different policy weights; keep the full candidates and the original RNG consumption.
   Merely concatenating data and then using one actor would confuse identities and cannot count as cross-identity batching.
3. On a fixed Vast machine ID, run the CUDA bitwise tests first, then switch each item on separately with a same-machine A–B–B–A,
   recording the cgroup CPU quota, the steady phase, the prefix distribution, the full collect+learn throughput and GPU memory.
   The multi-actor design must be judged on this data and cannot be decided by short local benchmarks.

The above is follow-up work; this round did not rent cloud machines, and did not change the main repository's code or evaluation processes.
