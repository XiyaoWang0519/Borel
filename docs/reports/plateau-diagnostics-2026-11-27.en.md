[中文](plateau-diagnostics-2026-11-27.md) | **English**

# Why the old mainline stopped getting stronger: two diagnostics (2026-11-27)

From about 8.5 billion decisions on, the old mainline basically stopped improving against DanLM. Here we checked two possible causes: the model has "gone rigid", or self-play is "going in circles".
Neither is supported. Along the way a new finding turned up in the large model, recorded in section 3. All times are Toronto time. This is a measurement record; no training code was changed and no training was started.

## Conclusion

- **It has not "gone rigid".** In the part of the old mainline that decides the plays, the number of non-responding units barely grew during the plateau, and the weights kept changing noticeably.
- **It is not "going in circles".** In a round-robin among 6 checkpoints, a single strength number explains all 15 pairwise results, with no case of "A beats B, B beats C, C beats A".
  This measurement can detect cycles of about 0.06 levels or more; smaller ones cannot be excluded.
- **The plateau is real, and internal play and play against DanLM show the same curve.** From 8.5 billion to 15.4 billion decisions, strength wobbles within about 0.03 levels around a fixed level.
- **New finding: in the last layer of the large model's scoring part, about 980 of the 1024 units never respond.** Whether this affects playing strength has not been measured.

## 1. Whether the model has "gone rigid"

Method: each checkpoint plays 48 deals against itself (both sides pick the highest-probability play), and the output of every ReLU unit is recorded.
A unit that has not output a positive value on any row is counted as "never responding". Each checkpoint has about 3,500 decisions, about 50,000 candidate plays and about 20,000 history tokens.

Number of "never responding" units in each part of the old mainline:

| Checkpoint | Cumulative decisions | Hand reading (256) | Play encoding (256) | Scoring (256) | Layer after history reading (512) | Public history reading (2048) |
|---|---:|---:|---:|---:|---:|---:|
| u675 | 0.04B | 38 | 9 | 13 | 77 | 1310 |
| u2623 | 0.17B | 30 | 9 | 16 | 168 | 1495 |
| u9989 | 0.65B | 34 | 15 | 18 | 238 | 1524 |
| u20264 | 1.33B | 34 | 17 | 24 | 305 | 514 |
| u35588 | 2.33B | 34 | 18 | 31 | 338 | 553 |
| u50468 | 3.31B | 34 | 21 | 32 | 363 | 523 |
| u73284 | 4.80B | 34 | 20 | 35 | 382 | 370 |
| u99200 | 6.50B | 33 | 18 | 37 | 389 | 104 |
| u130076 | 8.53B | 32 | 22 | 37 | 395 | 90 |
| u184140 | 12.06B | 32 | 24 | 42 | 403 | 114 |
| u195450 | 12.81B | 32 | 26 | 40 | 391 | 117 |
| u234993 | 15.40B | 32 | 28 | 40 | 405 | 142 |

- Across the three parts hand reading, play encoding and scoring (768 units in all), the never-responding units numbered 88 at 6.5 billion decisions and 100 at 15.4 billion. They were basically unchanged during the plateau.
- Eighty percent of the "layer after history reading" does not respond, but it was already so before 4.8 billion decisions, and afterwards the model against DanLM still rose from about −0.33 to −0.13, so the timing does not match the plateau.
  This is consistent with the existing conclusion that "the model hardly uses history".
- The public-history-reading part is the opposite: its non-responding units decrease with training.

Relative change of the weights between two adjacent checkpoints (norm of the difference of the whole parameter group divided by the original norm):

| Interval | Decisions apart | Public history reading | Hand reading | Play encoding | Scoring |
|---|---:|---:|---:|---:|---:|
| u99200 → u130076 | 2.02B | 52% | 38% | 49% | 37% |
| u130076 → u184140 | 3.54B | 53% | 41% | 56% | 46% |
| u184140 → u195450 | 0.74B | 19% | 17% | 22% | 8% |
| u195450 → u234993 | 2.59B | 41% | 27% | 38% | 21% |

During the plateau the weights still changed a lot. This only says that the parameters are not frozen; it cannot tell whether they are learning or just wobbling in place.

## 2. Whether self-play is "going in circles"

Method: 6 old-mainline checkpoints play each other pairwise (`eval.lineage_eval`, both sides pick the highest-probability play, each deal played once with seats swapped).
Each pair has two batches of 2,000 deals (seeds 2026112702 and 2026112703), and all 15 pairs use the same 4,000 deals. The values are the net level difference per deal of "new checkpoint minus old checkpoint", with 95% intervals in brackets.

| New \ Old | u73284 | u99200 | u130076 | u184140 | u195450 |
|---|---:|---:|---:|---:|---:|
| u99200 | +0.062 [+0.025, +0.098] | | | | |
| u130076 | +0.157 [+0.120, +0.193] | +0.097 [+0.061, +0.133] | | | |
| u184140 | +0.138 [+0.103, +0.174] | +0.049 [+0.013, +0.085] | −0.041 [−0.076, −0.005] | | |
| u195450 | +0.171 [+0.135, +0.207] | +0.099 [+0.064, +0.135] | +0.043 [+0.008, +0.078] | +0.038 [+0.002, +0.073] | |
| u234993 | +0.131 [+0.094, +0.167] | +0.090 [+0.055, +0.125] | −0.011 [−0.046, +0.025] | +0.042 [+0.006, +0.077] | −0.028 [−0.063, +0.007] |

Assign each checkpoint a strength number so that "new minus old" is as close as possible to the difference of the two numbers (weighted least squares, with u73284 fixed at 0):

| Checkpoint | Cumulative decisions | Internal strength | Against DanLM (existing record) |
|---|---:|---:|---:|
| u73284 | 4.80B | 0 | about −0.33 (neighbouring u73780, 4,000 deals) |
| u99200 | 6.50B | +0.064 | −0.267 (4,000 deals) |
| u130076 | 8.53B | +0.153 | −0.188 (4,000 deals) |
| u184140 | 12.06B | +0.121 | −0.203 (20,000 deals) |
| u195450 | 12.81B | +0.173 | −0.131 (20,000 deals) |
| u234993 | 15.40B | +0.147 | −0.154 (20,000 deals) |

The standard error of each internal strength number is about 0.011. The columns against DanLM come from different deal sets and can only be compared roughly.

- **No cycles.** The sum of squared deviations of the 15 pair results from "a difference of single numbers" is 5.8 with 10 degrees of freedom, within random error.
  Checking all 20 "A → B → C" groups deal by deal: the difference between the direct result and the sum of the two intermediate steps has an interval that contains 0 in every case (interval half-width about 0.057).
- **Internal and against-DanLM trends agree.** u99200 → u130076 is +0.089 internally and about +0.08 against DanLM; u184140 → u195450 is +0.052 internally and +0.072 against DanLM;
  u195450 → u234993 is −0.026 internally and −0.023 against DanLM. There is no case of "can beat the previous version but makes no progress externally".
- **After 8.5 billion decisions it is flat.** The internal strengths of the last four checkpoints are +0.153, +0.121, +0.173, +0.147, wobbling up and down within about 0.03 levels.
  A few of the adjacent differences have intervals that just exclude 0 (for example u184140 is 0.041 lower than u130076); with 15 pairs compared in all, such borderline results should not be read on their own.

## 3. The last layer of the large model's scoring part

The same statistics applied to the large model, number of "never responding" units:

| Checkpoint | Cumulative decisions | Three hand-reading layers (1536) | Middle trunk (1024) | First scoring layer (1024) | Last scoring layer (1024) |
|---|---:|---:|---:|---:|---:|
| Large model u17465 | 1.14B | 58 | 605 | 161 | 948 |
| Large model u19840 | 1.30B | 57 | 513 | 179 | 957 |
| Large model u26459 | 1.73B | 57 | 336 | 224 | 986 |
| Large model u35588 | 2.33B | 57 | 221 | 252 | 982 |

- The number of units in the last scoring layer that have ever responded dropped from 76 to about 40 (about 50,000 candidate plays per checkpoint). In the old model this layer had about 88 of 128 that had responded.
- The middle trunk is recovering (605 → 221). It has a normalization layer before its input; the scoring part does not.
- Whether this drags down playing strength has not been measured. 48 deals might miss units that respond only under rare hand types, but that cannot explain a 96% fraction.

### When they were switched off

Eight earlier checkpoints (one every 124 updates) were fetched back from the server, plus an untrained baseline model created with the same random seed, with the same statistics:

| Checkpoint | Cumulative decisions | Three hand-reading layers (1536) | Middle trunk (1024) | First scoring layer (1024) | Last scoring layer (1024) |
|---|---:|---:|---:|---:|---:|
| Untrained | 0 | 55 | 49 | 56 | 84 |
| u124 | 0.008B | 95 | 976 | 97 | 331 |
| u248 | 0.016B | 79 | 990 | 53 | 336 |
| u496 | 0.033B | 80 | 980 | 37 | 362 |
| u992 | 0.065B | 69 | 971 | 41 | 396 |
| u1984 | 0.13B | 59 | 923 | 50 | 450 |
| u3968 | 0.26B | 61 | 881 | 62 | 572 |
| u8060 | 0.53B | 59 | 829 | 87 | 759 |
| u12896 | 0.85B | 57 | 740 | 119 | 877 |

- **Two phases.** In the first 124 updates, the middle trunk goes from 49 to 976 non-responding units, and the last scoring layer from 84 to 331.
  After that the middle trunk slowly recovers; the last scoring layer, however, keeps increasing throughout training and stops at about 985 after 1.7 billion decisions.
- The last scoring layer only grows, never shrinks: once a unit outputs 0 for every hand, it receives no gradient and cannot come back. The middle trunk can recover; it has a normalization layer before its input, and the scoring part does not.
- So this is not a one-off damage caused by a few steps at the start; it kept happening afterwards. The cause (learning rate too large relative to the layer width, missing normalization, or something else) has not been verified.
- The "Untrained" row plays random plays, with a deal distribution different from after training, and is for reference only.

### What pushed them down

For each unit of the last scoring layer, we recorded its "switch value" (previous-layer output times weights, plus bias; it outputs something only when greater than 0). The script is `probe_units.py`, with results in `units/`.

| Checkpoint | Input size received by this layer | Units that switch on and off | Units always on | Units never responding | Mean switch value of the never-responding units |
|---|---:|---:|---:|---:|---:|
| Untrained | 12 | 755 | 185 | 84 | −0.35 |
| u124 | 50 | 239 | 454 | 331 | −3.3 |
| u992 | 56 | 224 | 404 | 396 | −5.6 |
| u3968 | 81 | 265 | 187 | 572 | −13.7 |
| u12896 | 153 | 90 | 57 | 877 | −39.1 |
| u35588 | 250 | 24 | 18 | 982 | −49.2 |

"Input size" is the average length of the previous layer's output vector.

- **The input keeps growing and nothing pulls it back.** From 12 to 250, about 20 times. The weight length of this layer also grew from 0.58 to 1.6.
- **It is not a bias problem.** The bias changed only by about −0.02 on average. The units that were switched off were pushed down by the "weights times input" term, which dropped by 3 to 60 on average between two checkpoints.
- **The switched-off units are far from 0** (average −49; the median of their maximum is also −14), not just slightly below.
- **Independent of the sign of the output weight.** Among the units still alive at u124, 342 of the 363 with positive output weight were switched off, and 312 of the 330 with negative output weight.
  So it is not that "a certain kind of unit is pushed down in a directed way".
- **Only in, never out.** In each interval, a few dozen to 200 units are newly switched off, and only 5 to 28 respond again.

An explanation consistent with these numbers: the larger the input, the more each update step moves the switch value, so the switch value swings widely back and forth; a unit that swings to below 0 for all hands receives no gradient and stays there,
and those still on keep swinging and sooner or later cross over as well. The input of the middle trunk is preceded by normalization, which fixes the input size, so it can recover.
This explanation has not been verified with an intervention experiment (for example adding normalization before this layer and retraining).


## 4. Whole-model check-up: whether similar signs appear elsewhere

The same statistics were extended to the whole model: all layers with ReLU (including the history-reading decoder layers and the critic), the input size received by every linear layer, whether the history-reading attention looks at only one position,
and the scale coefficients of the normalization layers. The script is `audit_all.py`, with results `audit-large.json` and `audit-old.json`. The critic is measured on positions that actually occur in play (observation plus the other three players' hands).

Number of "never responding" units in each part of the large model:

| Part (number of units) | Untrained | u124 | u992 | u3968 | u12896 | u26459 | u35588 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Last scoring layer (1024) | 84 | 331 | 396 | 572 | 877 | 986 | 982 |
| First scoring layer (1024) | 56 | 97 | 41 | 62 | 119 | 224 | 252 |
| **Last critic layer (512)** | 19 | 109 | 99 | 119 | 255 | 332 | 362 |
| First two critic layers (512 each) | 0 / 0 | 15 / 42 | 18 / 22 | 10 / 16 | 23 / 25 | 41 / 26 | 53 / 31 |
| Layer after history reading (512) | 24 | 249 | 393 | 445 | 458 | 459 | 459 |
| Public history reading, layer 2 (512) | 40 | 5 | 30 | 265 | 395 | 446 | 460 |
| Public history reading, layer 3 (512) | 50 | 6 | 50 | 286 | 338 | 317 | 325 |
| Public history reading, layer 1 (512) | 27 | 14 | 48 | 165 | 191 | 196 | 167 |
| Public history reading, layer 4 (512) | 66 | 0 | 0 | 2 | 1 | 1 | 0 |
| History-reading decoder layers 1 / 2 / 3 (512 each) | 30 / 32 / 0 | 150 / 169 / 15 | 199 / 247 / 32 | 14 / 209 / 0 | 1 / 152 / 0 | 0 / 113 / 0 | 0 / 90 / 0 |
| Middle trunk (1024) | 49 | 976 | 971 | 881 | 740 | 336 | 221 |
| Three hand-reading layers (512 each) | 0 / 5 / 50 | 1 / 25 / 69 | 0 / 9 / 60 | 1 / 10 / 50 | 0 / 6 / 51 | 0 / 7 / 50 | 0 / 6 / 51 |
| Two play-encoding layers (128 each) | 0 / 1 | 0 / 3 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 |

The places where the input size grew the most (untrained → u35588): layer after history reading 12 → 4211; last scoring layer 12 → 250; scoring output layer 5 → 273;
last critic layer 1.2 → 169; critic output layer 0.7 → 80.

- **The last critic layer is the same situation**: no normalization, the input keeps growing, and non-responding units rise from 19 to 362 (71%) and are still rising. The old mainline's critic is the same (36 → 127 out of 256).
  The critic gives an estimate of "how good this position is", and training relies on it to compute the learning signal. Whether it gets worse because of this has not been measured; its explained variance (EV) in the training log is still 0.76.
- **The first scoring layer is following the last layer's old path**, but much more slowly.
- **The middle two layers of public history reading are also switching off** (460 and 325), even though they have normalization before their input and the input size has not changed. So normalization cannot guarantee they do not switch off; the cause here is something else and has not been investigated.
  The old mainline is the opposite: these layers become more and more alive with training.
- **The layer after history reading** has 90% non-responding units, and its input size grew about 350 times. It is followed immediately by a normalization layer, which blocks the amplification, but this layer itself basically just passes values through unchanged.
- **No problems**: the hand-reading and play-encoding parts are healthy; the middle trunk and decoder layers are recovering; the scale coefficients of the normalization layers are at most about 4, which is normal.
- **The history-reading attention is not stuck**: the fractions that look at only one position are 1%, 13%, 10% (three layers). The old mainline was already at 94% by u20264 and 100% by u99200, which is a known old problem.
  The last two layers of the large model rose from about 1% at u12896 to about 10%, worth another look later.

Not measured: the attention inside public history reading (the hook did not capture it), several auxiliary prediction heads (not run during evaluation), and the situation of sampling plays by probability during training.
This time we only checked the class of "units switched off, values growing larger, attention stuck"; other kinds of hidden problems are out of scope.

## 5. Fix (implemented, training not started)

Two switches, off by default; when off, the model is bitwise identical to before (the structure record of old checkpoints does not contain these two items):

- `--negative-slope S`: all ReLU units in the model and the critic are replaced by units that "output S times the value when negative" (`train/history_activation.py`).
  No added parameters. The negative side always has a gradient, so a unit cannot get stuck in the state of "outputs 0 for all hands".
- `--hidden-norm`: in the two scoring layers and the three critic layers, a normalization layer is added between each linear layer and its unit, so that however large the input, the magnitude of the values the units receive is fixed.
  It adds parameters (4,096 more in the large actor, 3,072 more in the critic), so it can only be used for training that starts from random initialization.

The hand-written fast paths involved (merged-snapshot scoring, merged-snapshot encoding, the history-reading decoder layers) have all been changed to the same rules.
Test `tests/test_history_negative_slope.py`: deal-by-deal comparison of the standard algorithm with batched cached evaluation, merged-snapshot scoring with per-model computation,
and the probabilities recorded at training-time sampling with those recomputed at learning time, in three combinations (units replaced only, normalization added only, both), all consistent.
All 1,011 related tests pass on the Mac; 2 more fail because the data files of `.work/history-decision-value-2026-10-17/` are missing locally, which is unrelated.
The paths that run only on the GPU (Triton paged attention) cannot be tested on the Mac; one CUDA item is left in the tests, to be run on the server.

The immediate effect of swapping existing checkpoints directly to the new units (u35588, 2,000 deals, after minus before): S=0.01 gives −0.083 [−0.131, −0.035];
S=0.001 gives +0.002 [−0.026, +0.028]. The reason is that the non-responding units are far from 0, and the small amount that leaks out perturbs the scoring.
This matters only for "continuing to train from existing checkpoints"; training from scratch does not have this problem.

Plan (decided by the user on November 27, not yet started): retrain a large model from random initialization with the two switches, with the rest of the configuration and the random seed the same as the existing large model,
using the existing large model's checkpoint at the same training amount as the control. Stop only if it is clearly worse; a tie early on is not a reason to stop, because the units switch off slowly and the effect may appear only late.
Both are changed at once, so the result cannot separate their individual contributions.

## Limitations

- Sections 1 and 3 used only 48 self-play deals, and with the highest-probability play, which differs slightly from the training-time distribution of sampling plays by probability.
- Section 2 has only 6 checkpoints, spaced 0.7 to 3.5 billion decisions apart. Cycles with a shorter period cannot be seen; cycles smaller than about 0.06 levels cannot be excluded.
- The least squares in section 2 treats the 15 pairs as independent, while in fact they use the same deals; the deal-by-deal chain check is not affected by this.
- Both only ruled out candidate causes; they did not find the cause of the plateau.

## Configuration and files

- Code: commit `b63cd5c56231d50eb204fab3ba18d278148fa46e`, source SHA-256 `563527b42f93…` (identical on RunPod and on the Mac).
- Sections 1 and 3 ran on the Mac GPU (MPS), with scripts `dormant.py` and `movement.py` and deal seed 2026112701. The early checkpoints were fetched read-only from Velocity's `runs/large-cc-fresh-2026-11-20/segments/lr-main/` and placed in `large-early/` (about 5.8 GB), with results in `dormant-large-early.json` and `dormant-large-init.json`.
- Section 2 ran on a RunPod secure-cloud RTX 4090 ($0.89/hour, about 42 minutes used, about $0.62), with 4 matches running at the same time, about 3 minutes for each 2,000 deals. The machine was deleted when finished.
- Checkpoint SHA-256s are in `round-robin/ckpt.sha256`.
- Everything is in `.work/plateau-diagnostics-2026-11-27/`: `dormant.json`, `movement.json`, `round-robin/` (30 result files, `analyze.py`, `analysis.txt`).
  `.work/` is local and does not travel with the repository.
