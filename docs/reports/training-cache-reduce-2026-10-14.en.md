[中文](training-cache-reduce-2026-10-14.md) | **English**

# Shared history cache and reduction comparison on the repaired baseline (2026-10-14)

## Current status and boundary

The 7325 repair stability check passed: 3 healthy L40S GPUs, 8 ranks, 120 full PPO
updates each, all gradient norms recorded as finite, per-update parameter checksum
checks passed; 57 text evidence files passed size/SHA256 verification. See the
[fixture and stability record](training-fixture-backward-2026-10-14.en.md).
This is bounded stability evidence, not a long-term stability guarantee.

The user authorized continued optimization. The only new job submitted is **7366 (gz-cache-reduce)**;
as of 2026-10-14 21:33 UTC, 7366 exited 0, with three healthy L40S GPUs. Both full PPO
comparisons and the numerical gates are complete, and 114 text/script files passed size and SHA256 verification.
Existing cluster only, normal, 4 GPUs, 96 CPUs, 35-minute limit, workload timeout 1980 seconds.
After a per-GPU CUDA check, it runs only if at least two cards are healthy, with a private MPS; the final report gives the number of healthy cards actually used.
The main line is not modified or restarted, no main-line checkpoint is saved, and no GPU is rented.

## Isolated implementation

The two candidates are each compared with the same repaired page-span baseline, with no combination tested:

- Shared history cache: replace the row-wise advanced indexing of the KV/memory pool with index_select.
  Row order, duplicate indices, zero padding, cache lifetime, full history and the public-input boundary are preserved.
- Gradient reduction: reuse a pinned CPU buffer, do an asynchronous D2H copy and then synchronize the current CUDA stream,
  and then run the original gloo all_reduce; after the H2D copy returns, normalize by the original real rank count.
  Zero-filling of missing gradients, clipping and the optimizer math are preserved. The gain from buffer allocation/transfer is measured;
  we do not claim that rank arrival imbalance is eliminated, and NCCL was not switched to.

All baselines and candidates keep fix.py: only the CUDA grad-enabled
HistoryActor._attend_by_match uses math SDPA. No packed projections, no hyperparameter changes.
The cost of this fix is not counted as a gain from the cache optimization.

## Verification and measurement plan (not yet complete)

The local tensor-only CPU checks cover duplicate indices, zero padding and page boundaries, and the cache values are exactly identical;
the scripts pass compile/syntax checks. The GPU path must still pass the in-job gates:

1. Resume from the same frozen init in each case, four real rollouts; each candidate gather is
   compared bitwise with the original indexing, with selections, history prefixes and RNG identical, logp differences and full-history recomputation both no more than 1e-4.
2. Two gloo ranks compare the original reduction with the candidate, covering missing gradients, no real ranks and buffer reuse;
   the count and the valid gradients must match exactly. No host data may be read before the transfer completes.
3. Only if all pass do the two independent full PPO comparisons start. Each stage has 8 ranks with 120 updates each:
   24 warmup + six AB/BA pairs, 8 updates per arm per block, the first 2 excluded, so 36 are kept per arm.
   Profile/diagnostics/hooks are off, and the original per-update checksum checks are kept.
4. Retrieve the completion receipts and the text SHA list, recompute analyze.py locally to match the remote summary;
   report seconds/update and throughput change with intervals by paired block bootstrap.

No checkpoint saving is included, and this is not evidence of playing strength; gains are not simply added to the old page-span measurement.
If a gate or the stability check fails, the negative result is kept, without relaxing the gates or automatically retrying without bound.

## Identity and evidence locations

Frozen source SHA: `ea07296baf000b83a0b0d4a858f07be8be0799280c122b6dbd14e27f0b70e438`.
Init SHA: `72837de605ce1a49aeaee0ebf55ab7b12ee22d2fa5862edcd456820ac93fae26`.
Local `.work/stack-cache-reduce-2026-10-14/` holds submission.json, state.json,
the scripts and per-file SHAs; the remote counterpart is `~/guanzero/experiments/stack-cache-reduce-2026-10-14`.
These ignored directories are local evidence, not portable dependencies. At the end, the full production
source_identity and the main manifest were checked again; neither had changed when 7325 wrapped up.

Submission script SHA256: `f5a27802dc897eccccb716afa4fde95a0137293dac449e98119b9751dcaef7be`.
Candidate script SHA256: `32eb50c1405f07605f53e4f9b08ffda335025ac6f2facafb9436fe9ea472b675`.

## 21:23 UTC progress note

The numerical gates passed: across 19,656 rollout records, selections, history prefixes and RNG are identical,
the maximum logp difference is 0, and the maximum full-history recomputation difference is 2.86102294921875e-5 (gate 1e-4).
2,572 cache gathers are bitwise identical; the two reduction ranks each have six cases bitwise identical.
The cache stage is complete and the reduce stage's warmup has reached index 16; the final all-rank
completion records have not been retrieved and the full paired intervals not computed, so no speedup is claimed from the log tail at this point.

## Final result (2026-10-14 21:33 UTC)

Both stages had 8 ranks, each completing consecutive indices 0-119; the per-rank and stage/job completion receipts are all present.
Each stage keeps 36 updates per arm, six AB/BA block pairs; no profile/diagnostic hooks.
The local analyze.py agrees with the retrieval script, and the locally recomputed JSON is identical to the remote summary.

| Independent comparison | Baseline s/update | Candidate s/update | decisions/s baseline → candidate | Throughput change | Paired block bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|
| Shared cache index_select | 4.1072 | 4.0572 | 15,956 → 16,153 | +1.23% | +0.18% to +2.19% |
| Pinned host reduction buffer | 4.0759 | 4.1180 | 16,079 → 15,915 | −1.02% | −2.68% to +0.68% |

In this short test the cache shows a small positive gain, with the interval's lower bound near zero. The reduction-buffer optimization did not show a speedup,
the negative result is kept, and combining it directly with the cache is not recommended. Each independently run baseline resumes from the same frozen init,
so the differences of the two items, or of historical page-span gains, cannot be added. The reduction result covers only the staging/transfer implementation,
and it cannot be used to judge that the wait for rank arrival is solved; if work continues, new evidence should be designed for the actual arrival imbalance and
the shared-history encoding cost, rather than automatically repeating these candidates. No follow-up job was submitted.

The three-healthy-card layout is not a four-card production reproduction. Full PPO timing excludes checkpoint saving,
and does not prove playing strength or long-term stability. The original parameter checksum checks are kept, and all updates completed normally.
The full production source_identity matches the frozen source, and the main manifest is byte-identical; the main line was not changed or restarted.

Retrieved to: `.work/stack-cache-reduce-2026-10-14/remote-results/`, containing
`artifact-manifest.json`, `final-verification.json`, `summary.json` and the raw records;
the local `validation.json`, `remote-summary.json` and `local-analysis.txt` hold the verification/recomputation evidence.
Automatic checks are paused after this round wraps up.
