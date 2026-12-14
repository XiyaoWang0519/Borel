[中文](training-encode-wait-2026-10-14.md) | **English**

# Shared History Encoding and Rank Wait Diagnosis (2026-10-14)

The user decided to keep job 7366's cache index_select optimization and not to adopt the pinned host reduction buffer approach,
and authorized continuing the existing isolated cluster diagnosis; the main-line source, configuration, checkpoints and run state are not modified.
Job 7366's cache throughput was +1.23%; the reduction gain of −1.02% was not shown to be a benefit, and the original negative result is kept.

Submitted **7392 (gz-encode-wait)**, a bounded workload of 35 minutes/1980 seconds,
normal partition, 4 GPUs, 96 CPUs, run only if at least two cards were healthy after a card-by-card check; private MPS.
Result: exit 0, three healthy L40S; the three-card result is not described as a four-card production reproduction.

## Method Executed

The masked SDPA backward math fix, page-span and index_select cache are always on.
The reduction keeps the original gloo arithmetic, and the pinned host reduction candidate is explicitly not installed. Both phases resume from the original frozen
init.pt, 8 ranks; FP32, the shared-input boundary, full history and the training hyperparameters are kept.

- passive: 24 warmup + 16 recorded updates, recording each reduce's entry/exit perf_counter_ns,
  real/count, and the shared encode_stream call shape, grad-enabled and CPU call time.
  No new reduction barrier or CUDA synchronization was added; CPU call time is not GPU execution time.
  The old runner's base/cache labels both have the cache on here, so they do not form an A/B comparison.
- sync: 24 warmup + 8 diagnostic updates, with the original collection/learn synchronized breakdown on; CUDA is synchronized
  before and after shared encoding, recording the valid token count and padding shape; after the original reduction's D2H a
  barrier is inserted, then host all_reduce and H2D/unpack are timed. The barrier time includes arrival waiting and
  the barrier's own overhead, so it cannot be claimed as the production pure-wait fraction. real/count and the original math are kept.

Same-node monotonic time is used to align the same-index reduction events across passive ranks; first the event
sequence length/count is verified, then arrival skew, rank workload and the shared-GPU mapping are compared. The sync data are perturbed by
synchronization and MPS contention, and cannot be used as evidence of a full-PPO speed-up without diagnostic overhead. The encoding forward
timing does not include its backward; the existing learn breakdown supplements the judgment, and nested timings cannot be added directly.

The script passed Python compilation, the shell syntax check and the original reduction transform anchor check; the CUDA run was still to be verified.
This is a localization experiment and does not directly imply a new optimization gain; at the end it retrieves the text and a size/SHA manifest, verifies
40 passive/32 sync updates and the completion receipts per rank, and re-verifies the main line's complete source_identity/
manifest. On failure, evidence is kept without blind retries. The specific optimization and equivalence thresholds are then set from the results.

The local `.work/stack-encode-wait-2026-10-14/` holds the scripts, submission/state and SHA; the remote has an experiments directory of the same name. The source/init reuse the stack-ab frozen identity, and the numerical fix
and cache code are the same as 7366. No checkpoint saving is included, and no playing-strength conclusion is drawn.

## Completion and Verification (Toronto, evening of 2026-10-14)

Retrieval succeeded after SSH recovered. All 119 text/script files passed size and SHA256 checks.
Both phases had 8 ranks, passive 40 updates each and sync 32 updates each, with consecutive indices and
per-rank, per-phase and per-job completion receipts all present. The production complete source_identity matches the frozen source, and the
main manifest is byte-identical; the main line was not modified or restarted.
The local `analysis.json` was recomputed from remote-results by `analyze.py` in the same directory.

### Measured Bottleneck Evidence

The synchronized breakdown items below are averages per rank per update, and items at different nesting levels cannot be added:

| Synchronized diagnostic item | Seconds |
|---|---:|
| rollout public_cache_or_collation | 0.9973 |
| rollout actor_and_sampling | 0.3382 |
| rollout learner_prefill | 0.1031 |
| learner forward (including shared encoding, etc.) | 0.5914 |
| learner backward | 0.6566 |
| learner gradient_reduce (including wait and transfer) | 0.8191 |
| shared encode_stream forward (nested in learner forward) | 0.2504 |

All encode_stream records were grad-enabled: 3,520 calls in sync, 7,040 in passive.
So this hook covers the learner's shared encoding and **does not cover the inside of the rollout incremental KV encoding**.
The synchronized public_cache_or_collation of about 1 second is currently the larger locatable target, but it cannot be called
Transformer encoding as a whole; append/gather/metadata/collation inside it remain to be split.
The learner encoding's padding fraction, weighted by input token slots, is 22.41%; this is not the fraction of compute wasted,
and certainly not a directly realizable 22% PPO speed-up.

Passive aligned 464 reduction positions: every rank had the same number of events per update, the counts matched,
and equaled the total number of real ranks. The cross-rank difference in reduction entry time averaged **16.64ms**, p95
**48.57ms**. The whole reduce call averaged 0.7366 seconds/rank/update, and cannot be attributed entirely to communication.
The average real minibatches per rank ranged 27.375–28.0; even with similar workloads, arrival differences remain.
Ranks 3 and 7 arrived last 102 and 117 times respectively; their shared GPU mappings are 0 and 1.
The full GPU mapping follows from rank % 3: GPU0 ranks 0/3/6, GPU1 ranks 1/4/7,
GPU2 ranks 2/5. The last-arrival counts total 133/238/93 respectively; the sample alone cannot establish whether
hardware/MPS contention or sequence complexity is the cause, nor assert that any rank is always the slowest.

The sync breakdown averages pack+D2H 0.0442 seconds, arrival barrier 0.2447 seconds, host allreduce
0.4607 seconds, H2D/unpack 0.0625 seconds. The count/real alignment passed at 234 positions.
The added barrier, its own synchronization and MPS scheduling change the timings; these are not the production pure-communication or pure-wait
fractions, and 0.2447 seconds cannot be taken directly as saveable time. Passive/sync resumed from the same init, but
trajectories and timings are perturbed, so the difference between phases is not treated as a speed comparison.

### Specific Next Directions (recommendations; no new job submitted yet)

1. First split the rollout cache's `_append`/`_merged_append`, `_gather_memory` and
   metadata construction more finely; using the same real shared-history inputs, check whether there are repeated memory gathers or
   indices/metadata reusable within the same call, then choose one candidate that keeps values and lifetimes unchanged.
   The current evidence is not enough to delete encoding or reuse it across updates directly; it must be invalidated after a weight update.
2. On the learner side, check the padding distribution within the current length groups, and try tighter grouping
   or exact tail trimming; this needs the full candidate/chosen logp, history recomputation and gradient finiteness gates,
   without loosening 1e-4, and without changing the full action history/shared inputs/mathematical objective.
3. For rank waiting, first analyze the association between per-minibatch sequence length, actual kernel time and arrival skew,
   before considering work allocation within a GPU. The average minibatch counts cannot explain all the differences;
   the failed pinned reduction approach is not adopted, and the minibatch order or rank count is not changed directly on this basis.

The diagnosis is complete and automatic checks for this round are paused; no new full-PPO speed measurement or new job was added.
The cache optimization stays in the isolated baseline, and the reduction buffer candidate is not adopted. Any later gain needs an independent paired full-PPO test
with diagnostic overhead turned off, excluding checkpoint saving and playing-strength conclusions.
