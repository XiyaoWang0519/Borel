[中文](main-gradient-blowup-2026-10-15.md) | **English**

# Main-line gradient blow-up incident and the m8 / u86800 evaluation (2026-10-15)

Status: measured. During u74484-u77584 the main line's actor gradient norm blew up; the fix is live and training
resumed on 2026-10-15. After the fix, checkpoint u86800 scores −0.312 against DanLM, the best point estimate so far for the main line;
the gap to m7 is still within the margin of error. No rollback, no hyperparameter change.

## Timeline

- On October 12 at 22:32 (Toronto), the main line stopped at u77585 because of a non-finite gradient
  (the guard intercepted it before the optimizer step, so the weights were not corrupted). The next job on October 13, 6922,
  landed on `GPU-778d17bf`, which has uncorrectable ECC errors, and gave up after 7 consecutive crashes; see the
  [ECC incident record](training-startup-ecc-2026-10-13.en.md). The main line stayed at u77584 / 5.085B
  until October 15.
- Codex's isolated experiments located the root cause: on PyTorch 2.11.0+cu128 / L40S, the backward pass of masked efficient
  SDPA wrongly amplifies gradients. After switching to math SDPA, the fixture and 120 full PPO updates
  both passed; see [fixture backward localization](training-fixture-backward-2026-10-14.en.md).
- When checking training on October 15, m8's internal evaluation vs-prev was −0.151, and looking back at `metrics.jsonl`
  revealed the main line's own gradient blow-up window.

## Gradient blow-up window

The data comes from the server's `runs/main/segments/lr-main/metrics.jsonl` (one line per update).
Each row of the table below summarizes 250 updates; next_type / seat are the prediction accuracy (mean) of the auxiliary heads.

| Starting update | Actor gradient norm, median | Max | Updates with norm >10 | next_type | seat |
|---:|---:|---:|---:|---:|---:|
| 74234 | 0.523 | 11 | 1 | 0.750 | 0.997 |
| 74484 | 24.4 | 8.6e4 | 136 | 0.752 | 0.997 |
| 74734 | 875 | 1.1e9 | 250 | 0.747 | 0.995 |
| 75484 | 2.3e8 | 7.3e9 | 250 | 0.728 | 0.983 |
| 75984 | 7.6e7 | 3.4e10 | 250 | 0.560 | 0.901 |
| 76734 | 1.7e9 | 5.3e15 | 250 | 0.421 | 0.603 |
| 77234 | 4.7e9 | 2.3e16 | 250 | 0.525 | 0.877 |
| 77734 (after the fix) | 0.561 | 0.90 | 0 | 0.605 | 0.948 |
| 79484 | 0.485 | 0.80 | 0 | 0.733 | 0.995 |
| 81734 | 0.451 | 0.70 | 0 | 0.744 | 0.997 |

- Full-file scan: updates with an actor gradient norm above 100 appear only in u74000-u77584
  (1,167 + 1,574), and never before.
- The window is about 3,100 updates, about 200 million decisions. Gradient clipping bounded the size of each step, so training did not
  collapse immediately, but the update direction was mostly dominated by the wrong gradients. The degradation of the auxiliary heads is the most obvious: next_type accuracy dropped from
  0.75 to 0.42, and seat accuracy from 0.997 to 0.60.
- Within this window the usual metrics changed only slightly: comparing u75584-77584 with the 2,000 updates before,
  entropy 0.389 → 0.413, clip fraction 4.1% → 2.6%, KL 0.0056 → 0.0052, value loss
  1.03 → 1.05, EV 0.73 → 0.72. This degradation is hard to spot from these metrics alone.
- The training code has not changed since fc00e2e; why this bug started to trigger at u74484 is unknown.

Group means over the 2,000 updates after the fix (from u77585): actor gradient norm 0.57 → 0.50 → 0.46,
encoder gradient norm 0.067 → 0.016, and the auxiliary heads recovered to their pre-window level at about u79500.

## Changes that went live on October 15

From job 7464 (hot patch of the server's `train-src`, source-identity rebuilt as
`2cfea9e704eb`, resumed with `--allow-source-change`):

1. `HistoryActor._attend_by_match`: on CUDA, when gradients are needed, use math SDPA (fixes the bug above).
2. `history_paged_cache`: three row-index gathers changed to `torch.index_select`
   ([bit-identical, +1.23%](training-cache-reduce-2026-10-14.en.md)).
3. `rollout_page_span=true` ([+8.5% on 3 GPUs](training-startup-ecc-2026-10-13.en.md));
   the base fallback mode of longrun explicitly turns it off.
4. `train.sbatch` probes each GPU before launch and trains only on healthy GPUs.

Job 7464 was assigned 3 GPUs, including the bad one; the probe removed the bad GPU, and training actually ran on 2 L40S.
Measured 4.20-4.23 seconds/update, about 15,600 decisions/second (computed over the 124-update checkpoint interval).
The old configuration on 2 GPUs on October 6 was 13,360 decisions/second; these two numbers come from different jobs
and are not an A/B comparison within one job.

## Evaluation

**DanLM** (Mac, duplicate, 4,000 deals, seed 20260929, tribute_fraction 0.5,
12 workers, the same deals for all three checkpoints):

| checkpoint | Decisions | levels/round [95% CI] | Round win rate | Scored deals |
|---|---:|---:|---:|---:|
| m7 u73780 (cbbcad6692baa5a2) | 4.835B | −0.334 [−0.372, −0.297] | 43.6% | 3,992 |
| m8 u81344 (4382e0d7e771ba35) | 5.331B | −0.376 [−0.414, −0.340] | 43.1% | 3,996 |
| u86800 (b5d8fca5d2c66fa4) | 5.69B | **−0.312** [−0.350, −0.277] | 44.3% | 3,998 |

**Server internal evaluation** (milestone watcher, m8 vs m7; V1T-linux can only be compared with numbers on the server):

| Opponent | m7 | m8 |
|---|---:|---:|
| vs previous milestone (2,000 deals) | +0.211 [+0.163, +0.261] | −0.151 [−0.205, −0.099] |
| vs m0 u20264 (2,000 deals) | +1.119 [+1.062, +1.174] | +0.999 [+0.942, +1.053] |
| vs B11 (256 deals) | +1.844 | +1.836 |
| vs V1T-linux (4,000 deals) | +0.104 [+0.067, +0.143] | +0.043 [+0.003, +0.083] |

## Interpretation and limitations

- m8 is just a point taken after about 3,760 updates of training following the fix, in the middle of recovery. Its internal
  −0.151 against m7 exceeds deal noise, and also exceeds the checkpoint-to-checkpoint fluctuation of about 0.04 measured before.
  But m7's own jump of +0.211 may be too high; on DanLM m8 is 0.042 below m7, and the two intervals overlap.
- u86800 against DanLM is the best point estimate so far, 0.022 higher than m7, with overlapping intervals, so it cannot be said to be
  definitely stronger. The conclusion that can be drawn: there is no evidence that the model is still damaged after the fix, so no rollback is needed.
- The loss is about 3,100 contaminated updates, plus the recovery period after the fix. By the earlier trend of about
  +0.06-0.09 levels / 500 million decisions, m8 is roughly one milestone's worth of progress behind the trend;
  this is a rough estimate, not a measurement.
- Each checkpoint was evaluated once, with no multiple seeds. The three DanLM numbers use the same deals, but
  no paired interval was computed for the differences among them.
- Lesson: this degradation showed up in the gradient norm and the auxiliary-head accuracy; entropy, KL and EV did not react. Long-run
  checks should also look at the median actor gradient norm and the auxiliary-head accuracy.

## Artifacts

- Local: `.work/velocity-milestones/m8-u81344.pt`, `u86800.pt`,
  `m8-vs-danlm.json`, `u86800-vs-danlm.json`, `m8-vs-{prev,start,b11,v1t}.json`.
- Server: `~/guanzero/runs/main/segments/lr-main/metrics.jsonl`,
  `runs/main/milestones/m8-*`, `gz-main-7464.out`.
- Changed scripts: `.work/velocity-2026-10-02/bench/apply-2026-10-15.sh`,
  `patch-2026-10-15.py`; the original files on the server are backed up as `*.bak-2026-10-15`.

## 2026-10-17 supplementary correction: the checkpoint actually resumed from, and repeated updates

The [offline training history and checkpoint audit](history-training-audit-2026-10-17.en.md) re-extracted, read-only,
the rank0 logs for u73800-82000, and downloaded and verified u75516, u77500 and u77748.
In file order the logs jump from u77584 back to u77501; u77748's source_changes marks the source-change
anchor as u77500. The actual resume point is the most recently saved **u77500 checkpoint**, not the u77584
in memory at shutdown. The original statement "after the fix from u77585" is inaccurate; u77501-77584 each have records from before the fault
and from after the fix, and cannot be merged by update number alone. The original statement "no rollback" should also be limited to meaning no return to
m7 or other earlier milestones, not that no updates were redone because of resuming from the latest checkpoint.

The new check keeps the original text as a historical record and counts separately by restart boundaries in log order. On the same
public inputs, next-play-type accuracy at u77500 compared with u74028 fell from 74.20% to 52.74%, and u86800 recovered to
74.09%; this shows the fault degradation and the recovery are real. But weak use of history already existed before the fault, so not all of the
under-use of history can be attributed to this fault. These offline metrics do not replace the playing-strength evaluation of the original report.
