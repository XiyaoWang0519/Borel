[中文](training-append-detail-2026-10-14.md) | **English**

# Internal breakdown diagnosis of append (2026-10-14)

The user asked not to adopt the 7452 index reuse, to keep the verified index_select, and to continue breaking down event layout,
KV read/write, attention and FFN; if there is no obvious bottleneck, report and stop directly, without further experiments.
Existing cluster only, no payment, no change to or restart of the main line. The 7452 negative result is kept.

The only new job is **7457 (gz-append-detail)**, normal, 4 GPUs, 96 CPUs, 35 minutes,
workload cap 1980 seconds; a per-card check requires at least two healthy cards and a private MPS. It has finished with exit 0; the final conclusion is below.
The baseline keeps the math backward fix, page-span and index_select, with the original gloo; there is no index reuse
or pinned reduction, no new optimization candidate and no timing arm.

## Method and verification scope

The two stages each resume from the frozen init, 8 ranks, 24 warm-up + 8 recorded = 32 full updates each.
The event stage uses the current stream CUDA events, read out together at the end of the update; CPU
submission time is recorded as well, and the original collection/learn breakdown is turned off synchronously. The sync stage synchronizes
before and after each scope and turns on the original profile. Both have probe overhead; they are not to be taken as the PPO speed without diagnostic overhead, and
the difference between the two must not be called a gain. Shared GPU/MPS affects event and wall time.

The AST adds timing contexts only to the original ordinary/merged append statements and does not reorder arithmetic; the KV read
keeps the earlier index_select. Breakdown items: events_layout (including allocation / new-event slicing / page table / write layout), upload, embedding, mask_rows,
qkv_projection, kv_write, query_layout, kv_read, attention, output_projection, ffn, final_norm_write.
ordinary.finish is the parent of output_projection/ffn and must not be added twice; the event time inside metadata CPU ranges
may contain host submission gaps and must not be treated as GPU computation. Each append batch, the number of new tokens,
chunk_width, max_old_length and span are recorded, to help explain padding and history length.

The ordinary-path CPU tensor-only 45-round comparison passed, including paging, reset/prune and weight changes;
the merged GPU path still awaits verification inside the job. Python/shell syntax passed. This round is a diagnostic of the original arithmetic,
not the numerical gate for a new candidate; if a candidate comes out of the diagnosis, it must separately pass the original 1e-4 logp / full-history recomputation,
selection/RNG, and gradient-finiteness checks, followed by a full PPO paired timing without probes.

## Decision and stopping condition

After completion, verify the 8x32 updates / receipts of both stages and the source SHA, collect the text size/SHA manifest, and re-check the production
full source_identity / main manifest. Compare event/sync per rank and per update: look for a
stably large specific item, and check whether the code has duplicated work that can be eliminated or an equivalent implementation.
A single large number, timing perturbation, or normal necessary computation by itself is not a reason to continue experimenting.

If there is no clear and actionable bottleneck, or the evidence cannot support a specific candidate, say so directly and stop,
pause the automatic checks, and add no further exploratory profile or blind new trial. If there is a clear bottleneck, the user has
authorized an isolated fix/optimization followed by a full PPO after the numerical gate; submit only one bounded validation, keeping the public
input boundary, full history, FP32, the mathematical objective, the training hyperparameters and the original numerical thresholds, without changing the main line.

The local `.work/stack-append-detail-2026-10-14/` holds the script SHAs, submission/state and
local-test.json; the remote experiments directory has a directory of the same name. The source/init reuse the frozen identity of stack-ab.

## 2026-10-15 completed: wrapped up according to the user's stopping condition

7457 exited 0 on three healthy L40S; the event/sync stages each had 8 ranks x 32 updates, and the contiguous index,
per-rank and stage/job receipts passed verification. The size/SHA256 verification of 103 text/script files passed.
The production full source_identity matches the frozen source, and the main manifest is byte-identical. There was no main-line
change, restart or checkpoint save. The raw remote-results, the recomputation script analyze.py and
analysis.json are in the same local experiment directory.

The analysis takes the last 6 updates x 8 ranks = 48 samples of each stage. The table below merges the same-named
leaf items of ordinary and merged, in seconds per rank per update; the ordinary.finish parent is excluded to avoid double counting.

| Item | event CUDA time | sync wall-clock time |
|---|---:|---:|
| attention | 0.3671 | 0.3680 |
| FFN | 0.1298 | 0.2341 |
| KV read | 0.0978 | 0.1094 |
| KV write | 0.0351 | 0.0518 |
| Event/layout handling | 0.0483 | 0.0677 |
| Upload | 0.0507 | 0.0540 |
| Output projection | 0.1042 | 0.1327 |
| QKV projection | 0.0543 | 0.1246 |

The event values for CPU event handling contain host gaps and are not GPU compute time; different timing columns must not be treated as the
same physical quantity, compared or subtracted. Sync changes scheduling, and CUDA events also have overhead / MPS contention; the table
is neither a production share nor a saveable budget. The difference between the two methods for FFN/QKV in particular shows that a single column cannot be used to infer the
full PPO gain.

Attention is the largest single item under both timings. Ordinary per-rank means are about 0.199-0.274 seconds
(event) and 0.201-0.282 seconds (sync); merged about 0.115-0.138 / 0.123-0.157 seconds.
Each stage records about 6,800 appends, with a mean chunk_width of about 27, span about 1,500 and batch about 61,
which is necessary incremental encoding work under long history; the means cannot prove a specific padding ratio or removable computation.

The code was re-checked: append writes the new KV at each layer, reads all the history it needs, and runs one masked SDPA
and FFN, keeping the public-history semantics; there is no evidence from this run that the same input is computed twice at the same layer or that
these operations can safely be skipped. Event handling / upload are relatively small; the earlier final-gather index reuse was already shown to have no clear benefit.
So although there is a largest-time item, there is **no obvious, actionable new optimization point supported by evidence of benefit**.

Stopping as the user explicitly requested: no further profile, no guessing at the benefit of a kernel replacement, no submission of a new candidate
or PPO timing. This round is not a new numerical gate / new speed gain; only the previously verified index_select
isolated baseline is kept, and index reuse and pinned reduction are rejected. The automatic checks are paused. If new evidence appears or the user
re-authorizes later, it will be re-evaluated, without claiming that no theoretical optimization room exists.
