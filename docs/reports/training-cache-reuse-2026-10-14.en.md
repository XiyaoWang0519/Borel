[中文](training-cache-reuse-2026-10-14.md) | **English**

# Rollout Cache Breakdown and Within-Call Index Reuse (2026-10-14)

The user authorized continuing the existing cluster-isolated optimization; the main-line configuration, source, checkpoints and run state are unchanged.
The only new job is **7452 (gz-cache-reuse)**, 35 minutes / 1980 seconds limit, 4 GPUs, 96 CPUs,
normal, with per-card checks and at least two healthy cards required to run, private MPS. It has exited 0; final results are below, and index reuse did not prove a full-PPO speedup.

## Diagnosis and candidate

The baseline always keeps the verified masked backward math fix, page-span and index_select.
The rejected pinned-reduction candidate is not enabled, and the original gloo math and training hyperparameters are unchanged.

Short profile: 8 ranks, each with 24 warmup + 8 synchronized records. Inclusive times are recorded separately for ordinary append,
merged append and memory gather; and times for internal page-table construction, row indices,
metadata/event upload and pool index_select. Parent and child timings are not added; CUDA synchronization
changes the run rhythm and cannot be taken as the production pure-overhead ratio. Page-table construction is only part of the metadata work,
and the rest of the Python token/write-layout construction stays in the append remainder; the remainder is not given a full name by calculation.

The candidate reuses the exact pool row indices of append, skipping the page-table rebuild, metadata upload and row-index computation
of later gathers in the same encode. It matches only the same entry-object order, lengths, pages,
generation and output shape; any mismatch takes the original path. If the last append is a subset or
has a different size it also falls back. Only indices are cached, not encoded output; at the end of the same encode, or on exception,
a finally clause clears them, and reuse across updates or weight changes is forbidden. Both ordinary and merged encode are covered.

## Verification order (plan)

A local CPU tensor-only exact comparison over 45 rounds passed, covering page growth, different subsets/orders, reset,
prune and weight changes; 19 hits and 71 fallbacks (including baseline calls). CPU results
do not stand in for CUDA verification. The scripts passed compilation and shell syntax checks.

After profiling, the baseline and the candidate are each restored from the frozen init for four real collects: selection,
prefix and RNG must agree, the maximum absolute logp difference must be <=1e-4, and a full-history recomputation of 256 rows <=1e-4;
each reused memory output must match the original gather bit for bit, and there must be actual reuse hits.
If a gate fails, set -e stops it, with no speed measurement and no relaxing of the gate.

Only if it passes does the full PPO paired comparison without profile/hooks proceed: 8 ranks, each with 24 warmup +
6 AB/BA pairs, 8 updates per arm per block with the first 2 excluded, 120 updates in total, 36 kept per arm.
A parameter checksum check is kept at every update. The baseline is fix + page-span + index_select,
not the main-line default; warmup and the baseline do not enable the new reuse. Both arms use the same wrapper, with PROFILE
off adding no extra synchronization, and with VALIDATE off the reference gather is not executed.

At the end, collect text/script sizes and the SHA list, excluding source/init/fixture; verify profile
8x32, PPO 8x120 and the completion receipts and hit statistics, recompute the paired bootstrap interval and align it with the remote
summary. Re-verify the main line's full source_identity and manifest, and keep the negative result.
No checkpoint saving is included, no playing-strength conclusion is drawn, and it is not simply added to earlier gains.

Local `.work/stack-cache-reuse-2026-10-14/` holds the submission/state, script SHAs and
local-test.json; the remote experiments directory has a directory of the same name. source/init reuse the frozen
identity of stack-ab. This is a bounded verification for this round only; on failure there is no blind retry, and automatic checks are paused after completion.

## 2026-10-15 03:23 UTC progress

7452 RUNNING; the profile stage's completion receipt has been generated and the numerical gate passed: selection/prefix/RNG agree across 19,656 real
rollout records, maximum logp difference 0; maximum error of the full-history recomputation
2.86102294921875e-5 < 1e-4. 262 reused gathers match the original path bit for bit;
762 fallbacks include baseline calls, so the candidate hit rate cannot be computed directly from them.
Full PPO has been observed up to index 99 and has not finished; no speedup is reported from tail samples.

## Final results (Toronto, evening of 2026-10-14)

7452 exited 0, with three healthy L40S. Profile 8 ranks with 32 updates each, PPO 8 ranks with
120 updates each; consecutive indices, per-rank and stage/job completion receipts all passed verification; each arm has 36
kept updates and six pair blocks. 113 text/script files passed size and SHA256 checks.
The analyze.py retrieved from the local run gives results identical to the remote summary JSON.
The production full source_identity agrees with the frozen source, and the main manifest is byte-identical.

Numerical checks passed: selection/prefix/RNG agree across 19,656 real rollout records, logp difference is 0,
maximum difference of the full-history recomputation 2.86102294921875e-5; the outputs of 262 gate reuses match bit for bit.
In the candidate arm of full PPO, over all 48 updates, the cumulative hits across ranks were 24,965 and fallbacks 24,187,
a hit rate of 50.79% (using per-update cumulative count differences and counting only the candidate arm; the gate's mixed
fallbacks are not taken as the candidate hit rate).

| Full PPO | Baseline | Index reuse |
|---|---:|---:|
| Seconds/update | 4.078772 | 4.096597 |
| decisions/s | 16,067.58 | 15,997.67 |

Throughput change **−0.435%**, paired block bootstrap 95% interval **−1.301% to +0.369%**;
update time increased 0.437%. No benefit was shown, and adopting this reuse candidate is not recommended. The baseline keeps
the earlier index_select, and this negative result is not to be read as the earlier cache optimization having stopped working.

### Cache internal diagnostics

The following is the last 6 profile updates x 8 ranks = 48 samples, averaged per rank/update, with synchronized timing:

| Item | Seconds | Calls |
|---|---:|---:|
| Ordinary append inclusive | 0.6264 | 77.375 |
| Merged append inclusive | 0.4083 | 64 |
| Final memory gather inclusive | 0.0858 | 128 |
| metadata/event upload (nested) | 0.0694 | 269.375 |
| page_table (nested) | 0.0180 | 269.375 |
| row_indices (nested) | 0.0596 | 269.375 |
| pool index_select (nested, including KV and memory) | 0.1293 | 693.5 |

The main cost is concentrated in ordinary/merged append, while the final memory gather is relatively small.
Reuse skips only the page table/upload/row indices of the matched gather and does not remove the per-layer KV reads
or the encoding computation inside append, so not all the metadata time in the table can count as savings of the candidate. The cost of the
signature check itself may cancel the savings, but it was not timed separately this time, so the negative effect cannot be attributed to it with certainty.

Parent and child timings cannot be added; append includes calls such as prefill, and its boundary differs from the single item of
collection. Every timed wrapper has CUDA synchronization and MPS contention effects, so these numbers cannot be used
to compute a production percentage without diagnostic overhead. page_table covers only part of the metadata; the Python construction of the raw token/
write layout, layer projection, SDPA, finish and write-back are still mixed into the append
remainder and have not been localized to specific operators.

If we continue, the next step is to prioritize splitting append into CPU event/write-layout construction and per-layer projection, KV read/write,
SDPA, FFN/finish, and to collect the number of new tokens per call, the history span and batch shapes; a candidate is then designed for the part with the
largest share. From this evidence we cannot directly cache encodings across weight versions, change
history boundaries or shorten history. No new experiment was submitted; automatic checks are paused after this round wraps up.

Evidence: `.work/stack-cache-reuse-2026-10-14/remote-results/`, including
artifact-manifest.json, gate/gates.json, final-verification.json and the raw rank logs;
local validation.json, remote-summary.json and local-analysis.txt hold the verification and recomputation.
No checkpoint saving is included; playing strength and long-term stability are not shown; not added to the earlier page-span gain.
