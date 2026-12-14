[中文](history-habit-phase1a-2026-09-30.md) | **English**

# Planted-habit diagnostic, phase 1a: ORACLE and ROUND (2026-09-30)

Status: both training arms and the local evaluation are done. The FULL arm was not run. For the plan see [plan](history-habit-diagnostic-plan-2026-09-29.md), for calibration see [phase 0](history-habit-phase0-2026-09-30.en.md). Three exceptions (a fixed read-only style opponent pack, continued training from u2623, ORACLE reading the true z) were approved by the user on September 30; the weights and trajectories of both arms do not enter the main line.

## Setup

- Code: `e56cebe` (diagnostic) + `7bd7f10` (CUDA gate); for the switches see "Planted-habit diagnostic" in `docs/TRAINING.md`.
- Opponent pack: a frozen copy of u2623 (SHA256 `6fd3b94d…`) with a `z × 1.0` logit bias added on the `lead_single` (lead a single card) feature, z = ±1 drawn once per match. The learner is one team (two seats) in each match, and the other two seats are the opponent pack.
- Both arms start from u2623's weights and Adam state, with the same training parameters as u2623. The only differences: `snapshot_updates` 2→0; the merged snapshot inference and the private CUDA graph are turned off (ORACLE cannot use them, and the two arms are kept consistent); a checkpoint saved every 38 updates; 306 updates of training (20.05 million decisions, the learner accounting for about half); seeds 2026093001 / 2026093002 respectively.
- Perspective: ORACLE sees the whole match history plus a zero-initialized z embedding (the starting policy is exactly identical to u2623); ROUND reads only the events of the current round from the start of each round (the round index keeps its real value).
- Machine: Vast 20082, a single RTX 4090, 4 DDP processes. All gates passed, including 3 CUDA consistency cases (log-probabilities from collection and recomputation agree, and the first minibatch's ratio is 1).

| Arm | Time | s/update | Mean prefix at learning time | Entropy over the last 50 updates | Times KL > 0.02 (max) | Restarts | Cost |
|---|---:|---:|---:|---:|---|---:|---:|
| ORACLE | 110 min | 21.6 | 614 | 0.52 | 1 (0.048, back down within 4 updates) | 0 | $1.51 |
| ROUND | 74 min | 14.5 | 48 | 0.51 | 5 (0.030) | 0 | $1.02 |

There was also a log bug in the launch script: after the machine was built the launch script crashed and the instance was destroyed within 1 minute (about $0.02); it was relaunched after the fix. The account balance went from $14.61 to $11.98 (including traffic).

## Evaluation

`eval/history_habit_eval.py`: using the training-time collector, the checkpoint plays full matches from its own perspective against the same opponent pack, with the learner sampling from its own softmax; only matches finished before the evaluation ended are counted. The metric is the learner team's per-round return (`seat_return`, the quantity PPO optimizes), with intervals from a per-match bootstrap (4,000 resamples). Intermediate checkpoints have about 1,000 matches each; final checkpoints about 3,000 matches each. Paired comparison was not used: the two arms' z values line up in only about 60% of matches, and pairing actually widened the interval, so all comparisons below are unpaired.

| Checkpoint (decisions) | ORACLE | ROUND |
|---|---|---|
| u2623 (0), about 500 matches | +0.013 [−0.060, +0.089] | +0.020 [−0.055, +0.096] |
| u038 (2.5 million) | +0.056 [+0.003, +0.112] | +0.062 [+0.008, +0.115] |
| u114 (7.5 million) | +0.082 [+0.032, +0.133] | +0.012 [−0.044, +0.068] |
| u190 (12.5 million) | +0.004 [−0.046, +0.054] | +0.073 [+0.020, +0.127] |
| u304 (20 million), about 3,000 matches | +0.018 [−0.012, +0.049] | +0.102 [+0.070, +0.132] |

- Final checkpoint: **ORACLE − ROUND = −0.084 [−0.125, −0.039]**. Pooling u190 and u304 gives −0.080 [−0.117, −0.043].
- The intermediate checkpoints jump back and forth by about ±0.07, more than a single checkpoint's interval, so a single-point lead (for example ORACLE ahead at u114) cannot be taken as a trend.

## Conclusions

1. **ORACLE is not stronger than ROUND.** At this amount of training, the arm that directly knows the opponent's style z did not play better. By the planned reading table, this falls under "ORACLE ≈ ROUND (here even worse): the style is not worth identifying, or it was not learned to be exploited at this amount of training; no conclusion on whether the model can read history". There is no need to run the FULL arm as originally planned.
2. **ROUND is in fact better, but this does not show that "reading history is harmful".** The two arms differ only in perspective, but that differs in two things at once: ORACLE has z and also the whole-match history (mean prefix at learning time 614 against 48). Each arm here has one seed, continuing from the same start point for 20 million decisions, and how much different seeds differ from each other has not been measured. The difference may come from:
   - training randomness (a single seed, the most likely and the first to rule out);
   - a short context letting PPO learn faster against this opponent (more concentrated and less noisy encoder gradients);
   - the z embedding or the long history slightly interfering with continued training.
   Telling these apart needs 2-3 seeds per arm; this report makes no choice.
3. **Whether ORACLE learned to use z was not measured directly.** The check "swap z from +1 to −1 in the same position and see whether the play changes" has been proposed, and the user decided to postpone it.

## Limitations

- One training seed per arm; the evaluation intervals reflect only evaluation noise, not training randomness.
- The start point u2623 was evaluated on only about 500 matches, so its interval is wide.
- Only one habit (lead_single, b = 1.0) and one amount of training (20 million decisions) were tested.

## Raw data

- Task packages and download results: `.work/habit-phase1-2026-09-30/arms/{oracle,round}/` (57 files each passed verification, including 8 checkpoints and `latest.pt`, `metrics.jsonl`, the gate results, and the teardown record).
- Local evaluation: `.work/habit-phase1-eval/` (`eval_ckpt.sh` seeds 600000+, `eval_more.sh` seeds 700000+, `summarize.py`, `paired.py`).
