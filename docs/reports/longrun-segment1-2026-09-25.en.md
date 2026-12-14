[中文](longrun-segment1-2026-09-25.md) | **English**

# Long run, segment 1: two learning rates compared on one card (2026-09-25)

Two arms ran at the same time on one RTX 4090 secure (EUR, actual CPU quota 13.6). Both start from the five-hour end point
(`.work/overnight-20260924/final/main-final.pt`), and the opponent pool is the overnight main run's
league plus the five-hour end point itself, the same as Kaggle R1. The two arms differ only in `policy_lr` (1e-5 and 5e-6).
Each arm has 2 actors with 1 engine thread per actor (the quota was too low to run 4), trained for 5 hours,
UTC 02:58-08:13. Tool kit: `.work/runpod-longrun-2026-09-25/`.

## Results

All evaluations ran on the Mac. "Against the start point" is how many more levels per deal the model wins than the start point: during monitoring, a fixed 4,000 deals were used,
and for the end point a fresh 8,000 deals were drawn. "Against DanLM" uses 1,000 fixed deals, with an interval of about ±0.06.

| | Learning rate 1e-5 | Learning rate 5e-6 |
|---|---|---|
| Training updates | 4,729 | 3,998 |
| End point vs start point (fresh 8,000 deals) | +0.129 [+0.100, +0.158] | +0.098 [+0.069, +0.127] |
| End point vs DanLM (start point −1.998) | −1.878 | −1.913 |
| Head-to-head between the two arms (two batches of 8,000 deals each, from the 1e-5 side) | +0.036 [+0.009, +0.063] / +0.014 [−0.013, +0.042] | |

- Both arms were on the same card, yet the throughput differed: during updates 100-400 the 5e-6 arm's learning phase
  was 2-4 times slower (machine noise), so it trained 18% less in the same 5 hours. Compared at the same number of updates
  (about 4,000), both arms are +0.10 against the start point, with no difference.
- Kaggle R1's final evaluation (8 hours on a T4, about 4,400 updates): the halved arm against the original learning rate
  was +0.043 [−0.012, +0.095], not significant. The 68% match win-rate signal at 4 hours did not hold up: at
  500 matches both arms were at 55%.
- Conclusion: there is no reliable difference between the two learning rates, so later runs keep 1e-5.

## Where it loses to DanLM

Over the 4,000 deals the five-hour end point played against DanLM (7,997 valid rounds), the distribution of our per-round result:

| Our level difference per round | −3 | −2 | −1 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|
| Five-hour end point | **62.4%** | 11.0% | 13.3% | 5.0% | 3.0% | 5.3% |
| B11 main | 64.3% | 11.2% | 12.9% | 5.0% | 2.7% | 4.0% |

More than 60% of the rounds are −3: both DanLM players finish before either of ours. So the gap of about 2 levels comes mainly from this
complete suppression, not from many small losses. From B11 to the five-hour end point, training mainly lowered −3 by two percentage points and
raised +3 by a little over one point. This suggests two directions:

- our ability to block the other player after the opponent already has one player out;
- our own play efficiency (how fast we run out).

To tell which one it is, the per-round records of `eval/danlm/arena.py` gained `finish_snapshots`: at the moment each player
finishes, how many cards each player still holds and how many steps have been played by then. The segment 1 lr1e-5 end point played 1,000 deals against DanLM
(2,000 rounds), with DanLM playing itself as the reference
(`.work/danlm-diagnosis/`, seed 2026092561):

| | Our end point vs DanLM | DanLM vs DanLM |
|---|---:|---:|
| DanLM side is the first to finish | **86.2%** | 50% |
| Steps played when the first player finishes (median) | 68 | 66 |
| At that point: the finisher's partner's remaining cards / the other side's two players' remaining cards (median) | 9 / 5 and 11 | 9 / 5 and 12 |
| After one DanLM player finishes, its partner finishes second | **69.3%** | 47.5% |
| After one of our players finishes, our partner finishes second | 40.6% | 47.5% |

- **Both weaknesses are present.** First, we lose the race to finish first much more often (86% against 50%). But at the moment the first player finishes,
  the remaining cards on the table are almost the same as when DanLM plays itself, so we are not much slower overall; in evenly matched positions
  we are more often run out by the other side first. Second, in the endgame after one player is out: we cannot stop DanLM's second player (69% against 47.5%),
  and it is also harder for us to get our own second player out (40.6% against 47.5%).
- The share of −3 is about 0.862 × 0.693 ≈ 60%. Bringing endgame interception alone up to 47.5% would reduce it to about 41%.
- **The existing search largely misses this endgame.** The C3 search starts only when unseen cards are ≤ 12, while when the first player finishes
  we usually still have about 25 unseen cards. So the threshold was relaxed to 30 and 40 (`search@unseen_threshold=N:<ckpt>`,
  see `eval/policies.py`) and tested; results are in the next section.

## Search threshold and budget (Mac, segment 1 lr1e-5 end point vs DanLM, paired on the same deals)

"Difference" is the net level difference per deal of the search version minus the non-search version, with the 95% interval from a whole-deal bootstrap.

| Search setting | Deals | Difference |
|---|---:|---:|
| v0: unseen ≤12, 4 worlds, 4 candidates, 500 ms (September 24, B11) | 4,000 | +0.016 [+0.009, +0.023] |
| unseen ≤30, otherwise as v0 | 500 | +0.038 [−0.009, +0.085] |
| unseen ≤30, otherwise as v0 (retest on fresh deals) | 2,000 | +0.018 [−0.005, +0.040] |
| unseen ≤40, otherwise as v0 | 2,000 | −0.020 [−0.051, +0.010] |
| unseen ≤30, 16 worlds, 6 candidates, 2,000 ms | 1,000 | **+0.029 [+0.012, +0.047]** |

- Relaxing the threshold alone does not help: at ≤40, the small-budget search slightly hurts in earlier positions. Only after the budget
  is increased is there a small but significant gain.
- Even the best setting recovers only about 0.03 levels against a gap of about 1.9 levels. The current search simulates DanLM's play with our own policy,
  and draws only 16 worlds, which is far from the strength the endgame interception problem needs.
- Gains in this endgame are more likely to come from training itself: covering more of the "one player already out" positions in training, or giving
  a stronger learning signal at this stage. Opponent modeling (C8) may also help. Simply raising the inference-time search budget is not enough.

## Operations log

- **Finding a machine took about 1 hour.** 4090 secure was in short supply under the "≥32 vCPU" condition, and community 4090s
  were completely out of stock (public GraphQL `stockStatus`). Also, the criterion I used at the time to judge "whether a machine was assigned"
  was wrong: while a new pod downloads its image, the `machine` field stays empty, but `runtimeStatus` is already
  `initializing / awaiting_container`, meaning it had in fact been rented. The script therefore wrongly deleted about 7 pods that were
  initializing. `try_create.sh` now looks at `runtimeStatus` and "Rented by User".
- **After training ended the pod stayed up for 26 more minutes**, until the guard deleted it at the deadline, and the pod's
  metrics and logs were not pulled back; only the checkpoints pulled to the Mac were kept. `monitor.py` now runs
  `fetch_runs.py` (pack, verify sha256, unpack) once both arms have finished, and deletes the pod right after that succeeds.
- **Cost:** this pod ran about 5.8 hours, about $4.3; the batch of wrongly deleted pods may add about $0.5,
  subject to the bill.
- **W&B monitoring:** the Mac reports every 30 minutes (group `runpod-longrun-20260925`). There are only two charts: "strength / vs start point"
  (with the upper and lower 95% interval bounds) and "strength / vs DanLM", with the x-axis selectable as "training hours" or "training updates".
  The W&B key is not put on the pod.
