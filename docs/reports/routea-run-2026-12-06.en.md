[中文](routea-run-2026-12-06.md) | **English**

# Route A training launch record, and the wrap-up of the "Advisor" training line (2026-12-06)

Written at 00:10 on December 7, 2026 (Toronto time), added during the December 6 consolidation. All times are Toronto time.
This is a launch record, not a playing-strength result: this Route A run has had no evaluation yet.

## 1. In one sentence

On December 6 at 17:42, the "Advisor (军师)" scorer run (`router4-fresh-2026-12-05`) was stopped at u7123 (467 million decisions) by the owner's decision with a `STOP` file;
at 17:43 the same pair of GPUs was connected to **Route A** (job 23860, `routea-router4-2026-12-06`): on top of the "Advisor" recipe it adds a history reading of "raw events of the current deal + per-seat summaries of every past deal",
and turns on the two speed-ups from PR #16 (decoder cache for old-snapshot seats, TF32). It starts from random initialization, has no target, and trains until a `STOP` is placed.

## 2. How the "Advisor" training line (`router4-fresh-2026-12-05`) ended

| Job | Time | Content |
|---|---|---|
| 23810 | December 5 16:34 – December 6 about 16:10 | First segment, source `6a78bd8`, pure FP32; ended at u6718, about 12.3 s/update |
| 23854 | December 6 16:23 – 17:42 | Second segment, source `8240a0c` (includes PR #16), with the old-snapshot-seat decoder cache on (`--rollout-snapshot-decoder-kv-cache`), TF32 still off; about 11.0 s/update (sampling 4.00 + learning 6.97) |

At 17:42 the `STOP` in the run directory made 23854 save and exit, with the last checkpoint `archive/u7123.pt` (467 million decisions). It was not resubmitted.
Reason for stopping: the owner decided to switch to Route A earlier ([Route A plan](route-a-round-summary-plan-2026-12-06.en.md)); two GPUs can only run one line.

The two points measured in this run (standard 4,000 duplicate deals, against DanLM, no search):

| Checkpoint | Training amount | Level difference per deal [95% interval] | Win rate | Result file |
|---|---:|---:|---:|---|
| u2108 | 138 million | −0.607 [−0.645, −0.570] | 39.30% | `.work/velocity-router4-2026-12-05/eval/danlm-u2108-4000.json` |
| u6448 | 423 million | −0.266 [−0.303, −0.228] | 45.26% | `.work/velocity-router4-2026-12-05/eval/danlm-u6448-4000.json` |

Paired comparison on the same deals (`paired-*.json` in the same directory; intervals are ±1.96 times the per-deal standard error):

- u6448 wins 0.342 levels more than this line's u2108 [0.293, 0.390];
- u6448 wins 0.083 levels more than u5332 (349 million decisions) of the November 30 run [0.036, 0.129];
- u6448 wins 0.046 levels fewer than u8809 (577 million decisions) of the November 30 run [−0.093, +0.001].

This shows only that the "Advisor" line is about the same as the November 30 run at similar training amounts; it cannot be used to judge whose ceiling is higher: the two points have different training amounts, and there is only one point each.

## 3. This Route A run

**Source.** `d16f519` (main after PR #17 was merged), source bundle `gz-routea-a9f34be91df5.tar.gz`
(SHA-256 `a9f34be91df5ae91…`), toolkit on this machine at `.work/velocity-routea-2026-12-06/`, on the cluster at `~/guanzero/routea-2026-12-06`.
Run directory `~/guanzero/runs/routea-router4-2026-12-06/`.

**Recipe** = the recipe of the "Advisor" run, plus three things:

1. `--round-summary-tokens 4 --round-summary-layers 2`: every decision reads all public events of the current deal, and each past deal is compressed into 4 per-seat summaries ([plan](route-a-round-summary-plan-2026-12-06.en.md), [code notes](../../train/README.md#round-summaries));
2. `--rollout-snapshot-decoder-kv-cache`: old-snapshot seats also cache the decoder's intermediate results (affects speed only);
3. `--tf32`: matrix multiplications use TF32 (the owner relaxed precision on December 5, and on December 6 play-choice flips and gradients were rechecked on u2108, see the [speed topic](../topics/speed.en.md)).

Everything else stays the same: no masking (`--private-obs-mode full`), the 4-round "Advisor" scorer (width 256, 8 heads, 8 advisors, Triton, `--learner-chosen-response`),
critic 1024×3, `--snapshot-greedy`, `--ddp-backend ipc`, seed 2026120601, 2 L40S GPUs with 8 processes, 65,536 decisions per update.
The full command line is in [TRAINING.md section 3](../TRAINING.md#3-the-live-recipe).

**Model size** (counted by building the model on this machine with these parameters): the play network has 14,092,131 parameters, of which the "Advisor" scorer is 8,662,017 and the past-deal summarizer is 532,704;
the critic is 4,172,801. The play network of the "Advisor" recipe without the summarizer is 13,556,331.

**Launch checks.** Job 23860 started at 17:43 on December 6, and all 189 GPU tests on the node passed.

| Time checked | Update | Decisions | Per update (sampling + learning) | Other |
|---|---:|---:|---|---|
| December 6 22:45 | u1554 | 102 million | 4.73 + 5.75 ≈ 10.5 s | No non-finite values |
| December 6 23:57 | u1965 | 129 million | 5.01 + 5.83 ≈ 10.2 s (median of the last 50) | Entropy 0.69, explained variance 0.65, GPU memory 3.7 GiB/process, no non-finite values |

The same recipe was measured on two Modal L40S: Route A takes 8.25 s per update, "Advisor" 8.66 s;
the extra sampling time is in the "organize the history cache" step, and that night's commit `6279ce2` cut this step from 8.25 s to 7.85 s ([speed topic](../topics/speed.en.md)).
This speed-up **did not enter the running job**: 23860 uses `d16f519`.

**Not yet verified:** the automatic resubmission and resume after the first segment ends a little after 17:00 on December 7 (it saves by itself 25 minutes before the 24-hour limit); the automatic slimming of the main directory changed on the evening of December 6 (commit `b37c3cc`) takes effect only from the next segment;
the first playing-strength evaluation; `bench.round_summary_probe`, which tests whether the model reads the summaries.

## 4. How to check, how to stop

```sh
bash .work/velocity-routea-2026-12-06/poll.sh   # one read-only ssh at a time; do not retry in a loop
```

To stop: place an empty file `STOP` in `~/guanzero/runs/routea-router4-2026-12-06/`.

## 5. Addendum (evening of 2026-12-07): the first playing-strength evaluation of Route A, and the same-deal comparison with B+

Around 18:00 on December 7, the two checkpoints left by Route A were evaluated on the owner's Mac. The evaluation is the same CPU evaluation used to score B+ (`eval.danlm.pure_arena`, our rules engine as referee, standard 4,000 deals, seed `2026111001`, tribute fraction 0.5, source `63dfff1`).
The fast evaluation commonly used on the Mac (`eval.danlm.batched_arena`) does not support models with "past-deal summaries" and agrees to serve them only in the first deal, so it was not used.

| Checkpoint | Decisions | Level difference per deal vs DanLM | Win rate |
|---|---:|---:|---:|
| Route A u1984 | 130 million | −0.556 [−0.593, −0.518] | 39.49% |
| Route A u2994 (final checkpoint) | 196 million | −0.553 [−0.591, −0.515] | 40.56% |
| B+ u1984 (GitHub automatic evaluation, same evaluation, same deals) | 130 million | −0.323 [−0.359, −0.285] | 43.46% |

Same-deal differences (paired per deal, 5,000 bootstrap resamples):

- **B+ u1984 wins 0.233 levels more than Route A u1984 [0.187, 0.280]**, with exactly the same training amount; the win rate is 4.0 percentage points higher [2.9, 5.1].
- B+ u1984 wins 0.230 levels more than Route A u2994 [0.183, 0.277], which trained 66 million more decisions.
- Route A u2994 is 0.003 levels higher than its own u1984 [−0.044, +0.052]: the progress over these 66 million decisions is smaller than the measurement error, so we cannot say it has stopped, nor that it is rising.

**What can be said:** B+'s lead does not come from Route A's way of reading history alone, but from the two extra things B+ has (scale increased from 14.09 million to 33.07 million, and the 15-rank front end and direct candidate reading).
**What cannot be said:** how much each of those two contributes; there is no control that changes only one. By wall-clock time B+ is also ahead (B+ reached u1984 in about 8.2 hours, Route A reached u2994 in about 9.3 hours); this point is inferred from the per-step seconds on both sides.

Data: per-deal results are on this machine in `.work/velocity-routea-2026-12-06/eval/` (`danlm-routea-u1984-4000.json`, `danlm-routea-u2994-4000.json`) and `.work/velocity-bplus-2026-12-07/eval/u1984/`; the three paired results are in [data/routea-vs-bplus-2026-12-07/](data/routea-vs-bplus-2026-12-07/).
After copying checkpoint u2994 to this machine, its SHA-256 matches the cluster's (`004ab00b…`).
