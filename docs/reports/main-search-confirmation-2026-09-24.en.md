[中文](main-search-confirmation-2026-09-24.md) | **English**

# Five-hour model plus endgame search: time-limited independent confirmation

2026-09-24. This fresh-deal comparison supports a **small net-score gain** from search on the five-hour endpoint model; the confidence interval of the per-deal win-rate difference still includes zero. All 2,500 deals were completed, local inference took about 29.5 minutes, cloud cost was **$0**, and the evaluation and supervisor processes have both exited.

| Metric | Result |
|---|---:|
| Requested / completed duplicate deals | 2,500 / 2,500 |
| Deals valid for both arms | 2,497 |
| Search off: mean net level-up score / deal | −1.97237 |
| Search on: mean net level-up score / deal | −1.96075 |
| Paired score difference: search − original model | **+0.01161** |
| 95% bootstrap CI of the score difference | **[+0.00320, +0.02002]** |
| Paired per-deal win-rate difference | +0.120 percentage points |
| 95% bootstrap CI of the win-rate difference | [−0.060, +0.300] percentage points |
| Valid deals improved / worsened / unchanged | 71 / 30 / 2,396 |

This supports a small net-score gain against the fixed DanLM opponent on fixed fresh seeds. It does not yet establish a higher full-match win rate or passing G9. The model still loses about two net level-ups per deal to DanLM on average. Search stays an experimental option for now; the default model was not replaced and search was not turned on automatically.

**Protocol and scoring.** The frozen five-hour endpoint `main-final.pt` was used, and the two arms differ only in whether the existing search wrapper is on. New seed **2026092503**, 50% tribute setting; each deal is played twice with seats swapped, and each arm saves 5,000 raw legs, 10,000 in total. The score of one deal is `(a.rewards[0] + b.rewards[1]) / 2`, and the search-minus-original difference is computed only when all four legs of both arms are valid. The 5,000-resample whole-deal bootstrap uses seed+173; the original evaluator separately used 2,000 bootstrap resamples and got [0.00320, 0.01982]. The difference comes from the resampling configuration, and the conclusion is the same.

The excluded deal IDs are **642, 1868, 2422**: for the first two the a leg, and for the last the b leg, was `mirror_failed` in both arms. All raw failure records, valid deal IDs and per-deal differences are kept. The fixed 2,500-deal sample and the search parameters were set before launch, and there was no early stopping or tuning based on interim scores. The search gain measured last night on B11 used a different base model and a different deal set, so the two cannot be added.

The search parameters are unchanged: search triggers only when at most 12 unseen cards remain, with at most 4 actions and 4 legal hidden worlds, at least 2 worlds completed, a rollout cap of 120 steps, a 500 ms budget per search, a gain threshold of 0.5 and a hand-set blueprint prior of 0.70. The sampling did not use the opponents' actual hidden cards, but it is still a uniform legal-resampling prototype, not yet a learned belief distribution. This external harness has no per-decision search latency, trigger or fallback records, so the latency measured internally last night cannot be taken as this run's latency.

**Duration and environment.** The run actually started at 17:09:45 UTC and finished at 17:39:12 UTC; total supervised time was 1,767.66 seconds, and the evaluator reported 1,761.63 seconds. The preset hard deadline was 17:46:53 UTC; the run finished normally without hitting it. It ran on the local CPU with one worker and one PyTorch thread; there was no training, GPU rental or top-up. It reused the CPython 3.12 extension from `wt-search`; the old 3.12 extension in the main checkout was not modified.

**Deliverables and provenance.**

- [Full statistics, paired differences and provenance records](data/main-search-confirmation-2026-09-24.json).
- [All raw records](data/main-search-confirmation-2026-09-24.raw.json.gz), SHA-256 `81546049b42592e7db146319d38de4a17104a8ee7144712c9d0f4793b1a366c5`.

> Correction note, 2026-12-13. The local directories in the public data were changed to relative paths. The checksum above matches the original file; the SHA-256 of the current archive is `15c3bdc03f8f0319d5b744ccfacc4ae68e10ec18c01e093fd6ace8e8556c4576`. The per-deal records and scores are unchanged.

- Frozen model (`.work/overnight-20260924/final/main-final.pt`), SHA-256 `ebb614f35f825e835c9d5b18bdc5a6efb0f79d5ba5ed9bfcdf44eca98ae139fe`.
- The run state and command (`.work/search-confirm-20260924-1706/state.json`) record the SHA-256 of four Python source files and the C++ extension, verified identical again after the run; the supervisor script and per-chunk progress are saved in the same directory.

If work continues, the priority is to test the full match and the actual search latency on the new base model, and only then decide whether to enable it by default. This round did not start any follow-up experiment.
