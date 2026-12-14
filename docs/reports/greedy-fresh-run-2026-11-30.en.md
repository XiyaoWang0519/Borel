[中文](greedy-fresh-run-2026-11-30.md) | **English**

# Training from scratch with the November 30 changes (launch record, 2026-11-30)

This is a launch record, not a result. The job is queued and had not started when this record was written, so there are no strength numbers. All times are Toronto time. The first check after the run began (early morning of December 1) is in the last section.

## Why train from scratch

On November 30 several things were added to training in one day: the "who leads the next trick" prediction is present from the first step, a new scoring method, and old-checkpoint seats playing their highest-scoring move. The previous round (the [full-actions round](full-actions-run-2026-11-29.en.md)) had trained only to update 2,334 (153 million decisions, about 6.7 hours), and the latter two would only take effect on resuming. The owner decided: with this many changes, and the previous round not trained for long, simply train again from scratch so the changes are there from the first step.

## What differs from the previous round

Model size, seed and the other training parameters are identical to the previous round item by item (8 processes spread over 2 L40S GPUs, automatically resubmitted in 24-hour segments, target 36,000 updates, about 2.36 billion decisions). Two more switches are on from the first step:

| Switch | What it does |
|---|---|
| `--snapshot-greedy` | Seats held by old checkpoints (opponents and partners alike) play their own highest-scoring move, as in evaluation. Before, they played by probability; measured on November 27, that was weaker by 0.33 to 0.37 levels ([gap check](gap-diagnostics-2026-11-27.en.md) section 5). The seats of the model being trained still play by probability, because the cards they play are the training data. On average 1.5 seats per table are old checkpoints |
| `--factor-scorer-input` | When one play has many candidates, the scoring part computes the situation information they share only once. It affects only speed and does not change what the model computes (the floating-point summation order differs) |

The "who leads the next trick" prediction head, the full actions and the three synchronised changes are all as they were when the previous round stopped. The model still has 6,879,339 parameters.

## Job

| Item | Value |
|---|---|
| Run name | `full-actions-greedy-fresh-2026-11-30` |
| Job | 23470 (`gz-fa-greedy`), submitted November 30 at 21:00; the still-queued 23440 was cancelled at the same time |
| Queue situation | At submission all 3 GPUs were occupied by others; the priority equals 23440's (9825), and the scheduler had not yet given a start time; the estimate for 23440 at that time was December 1 at 13:04 |
| Source bundle | `gz-full-actions-greedy-6f699aee6a44.tar.gz`, SHA-256 `619f6c59b40945e4eeedd8a924618655d5198060151fdafc0bef3f14e0fd951f`, `source_sha256` `6f699aee…`. It is the bundle used in the previous round (commit `20d516c`) plus the code for these two switches; its rules-engine digest equals the previous round's and also equals the repository's current engine |
| Server directories | Run `~/guanzero/runs/full-actions-greedy-fresh-2026-11-30/`, scripts `~/guanzero/full-actions-greedy-2026-11-30/` |
| Local scripts | `.work/velocity-greedy-fresh-2026-11-30/` (`train-auto.sbatch` SHA-256 `23fbc364…`, `mps-step.sh` `0e99c364…`; checked identical on the cluster after upload) |
| Check | `bash .work/velocity-greedy-fresh-2026-11-30/poll.sh` |
| Stop | Put a `STOP` file in the run directory |

The job script was adapted from the previous round's script, changing only the run name, script directory and job name, and adding the two switches to the training arguments; compared line by line.

## Verified before launch

- The tests for each of the two switches, and the repository's full check (`./scripts/check.sh`), pass on this machine.
- Running the relevant six test files inside this source bundle: 128 passed, 63 GPU cases skipped.
- On this machine, using this source bundle and the same training arguments as the job (2 processes, 4 tables per process, CPU, with the one item that can only run on a GPU removed), starting from random initialisation with both switches on, trained 5 updates, saved a checkpoint, then resumed for 2 more updates; it ended normally with finite values. In `manifest.json`, `population.snapshot_play` is `greedy` and `inference.factor_scorer_input` is `true`.
- The two switches have not been run on a GPU. Before training starts, the job runs its own GPU health check and the GPU test groups that passed before the previous round's start.

## What happens to the previous round

The previous round, `full-actions-fresh-2026-11-29`, stopped at update 2,334 and was never evaluated. Its checkpoints and logs in the cluster home directory were not touched, and its scripts are kept, so it can be resubmitted and continued if needed.

## How to read this round

Following the owner's decision of November 30: this is a fresh start, not compared point by point against earlier checkpoints, with no "stop if it is no better than the old one" rule, and it runs to 36,000 updates. Along the way it periodically plays 4,000 standard deals against DanLM, and we look only at how its own score changes.

After launch, first look at three things: whether the two switches are on in `manifest.json`; whether there are any non-finite values; and how many seconds each update takes (the previous round at the same stage was 10.3 seconds, when the new scoring method did not exist).

## December 1, 05:37: already running, first check

A read-only query. The numbers below come from records synced to the home directory, last synced at 05:33; there are still no strength numbers.

| What was looked at | Measured |
|---|---|
| Job | 23470 started on November 30 at 23:30:52 and had run 6 hours 7 minutes at query time. 23440 was cancelled at 21:00:50 and never started |
| Pre-training checks | 444 source files verified identical; GPU tests 10 plus 4 passed; prediction-head tests 21 passed; the log states it started from random initialisation and read no checkpoint |
| The two switches | In `manifest.json`, `population.snapshot_play` is `greedy` and `inference.factor_scorer_input` is `true` |
| Progress | Update 2,268, 148,635,648 decisions (149 million), 21,624 seconds of training time |
| Per update | Mean 9.59 seconds over the last 200 updates; medians over the last 50 are sampling 3.55 seconds and learning 5.69 seconds. The previous round at the same stage was 10.3 seconds (sampling 3.73, learning 6.45), so this round is about 7% faster |
| Training values | No non-finite values in the 2,268 log rows. Medians over the last 50: entropy 0.650, explained variance 0.646, `approx_kl` 0.0089. Prediction-head accuracy is about 0.65; always guessing the most common answer gives 0.30 |
| GPU memory | 2.31 GiB per process |
| Sync | 70 times, all successful. 59 synced only the main log and checkpoints (line ending `light`), 11 also included each process's logs (line ending `full`), exactly 1 in every 6. `full` averaged 16 seconds, at most 25 seconds. One `light` took 277 seconds, and the other 58 averaged 4 seconds |
| Checkpoints | The newest in the home directory is `update-002232.pt` (05:27); one is saved every 124 updates, about 20 minutes |

Notes:

- The 7% speed gain was not broken down. The two rounds differ by two switches; the new scoring method was added for speed, and changing old-checkpoint seats to play their highest-scoring move may also change the length of each deal.
- Entropy and explained variance are internal training numbers and do not represent playing strength. The previous round near update 2,334 had entropy 0.624 and explained variance 0.660, so the two rounds are close.
- When that 277-second sync happened was not checked this time. It did not hit the 600-second single-sync limit, and later syncs were all normal. `full` is still slower than before November 26 (when a full sync took 0 to 5 seconds), which shows that opening files in the home directory on this node is still slower than normal.
- The sync settings took effect as changed on November 30: the log states that it stops only after 12 consecutive failures or 14,400 seconds without success.

Not yet verified: that the next segment is queued automatically when the first one ends. The first segment's training time is 84,792 seconds, ending about December 1 at 23:05.

Projected at 9.6 seconds per update (not measured): 300 million decisions (update 4,578) at about 11:45 on December 1; 36,000 updates take about 96 hours of run time in 5 segments, and if there is no queueing between segments it finishes in the early morning of about December 5.

## December 1, 13:50: first evaluation (u5208, 341 million decisions)

The owner asked to test the newest checkpoint. The one taken was the newest in the home directory at the time, `update-005208.pt` (341,311,488 decisions, about 13.9 hours of training; SHA-256 `4f62224e09e0230102c1cd25dd28a7336c5aa9e3a0298a78fe8e42b9cc5646db`, verified identical after download). Standard evaluation on the Mac: 4,000 duplicate deals against DanLM, each side playing its highest-scoring move, seed 2026111001, tribute and return tribute by fixed rules, `scripts/eval_danlm.sh`. All 4,000 deals were scored and none excluded.

**Result: −0.359 levels per deal [−0.396, −0.321], per-game win rate 43.1%.** The brackets are the 95% interval and reflect only card-draw error.

| Tribute situation | Deals | Level difference per deal |
|---|---:|---:|
| No tribute | 1,981 | −0.330 |
| Single tribute | 1,247 | −0.413 |
| Double tribute | 520 | −0.360 |
| Tribute refusal | 252 | −0.319 |

For reference (not the yardstick for this round; the owner set that this round is not compared point by point with earlier checkpoints): in the November 27 round at similar training amounts, u4588 (301 million) scored −0.440 and u5404 (354 million) scored −0.331. Subtracting deal by deal on the same deals, this u5208 is 0.027 levels lower than u5404 [−0.077, +0.021], indistinguishable, and 0.081 levels higher than u4588 [+0.032, +0.130]. That round was trained and evaluated before the November 29 change to the plays, under different rules.

The evaluation source `source_sha256` is `cf6c9d1f…` and the deal-set hash is `c6ae10a0…` (the same as the earlier 4,000 deals). The result file, the checkpoint and the evaluation copy with the opponent pool removed are all in `.work/velocity-greedy-fresh-2026-11-30/eval/` (`danlm-u5208-4000.json` and two `paired-u5208-minus-old-*.json`).

### Seen in the same query: the sync got stuck once, the job did not stop

At the 13:49 query the job was running (already 14 hours 19 minutes), with records up to update 5,327 (349 million decisions) and no non-finite values. Of the last two syncs, one ended in failure at 13:30:40 after 1,201 seconds (each of two steps waiting the full 600 seconds); the next succeeded at 13:45:00 in 560 seconds. Under the settings before November 30 (stop after 1,200 seconds without success) this would have stopped the job; the current limit is 4 hours, and training was unaffected. How many syncs slowed down during the stall, and at what moment the earlier 277-second one happened, was not checked this time.
