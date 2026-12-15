[中文](history-habit-round-2026-10-17.md) | **English**

# Planted habits: the value of targeting the whole endgame (2026-10-17)

Status: completed, but with fewer samples than planned (see "Budget and deviations"). All models are frozen; no training was done. Part of the work ran on local CPU, and the bulk ran on a rented Vast CPU machine.

## Question

The [one-step move-swap test](history-habit-value-2026-10-17.en.md) showed that knowing the opponent's style has almost no value for single-step decisions: the 1a opponent upper bound is +0.02 percentage points, and pass b=4 is only +0.27. Here we ask a different question: **if every endgame step is played according to the true style, how much more is won?**

## Setup

| Item | Setting |
|---|---|
| Opponent | The September 30 opponent pack: u2623 plus a `z·b·f(a)` bias, with z = ±1 drawn once per deal, half positive and half negative. Styles are pass b=4 (extreme) and lead_single b=1 (the opponent pack used in 1a) |
| Our side | u2623. While every seat holds more than 10 cards, it plays the blueprint's greedy choice; once anyone holds ≤10 cards (public card count), both of our seats search whenever there are ≥2 legal actions |
| Search | Take the blueprint's top 4 candidates and simulate each to the end of the deal in 64 uniformly re-dealt hidden worlds, once for each of z=±1. The **style-aware** planner looks only at the outcome under the true z; the **style-unaware** planner averages the two z values 50/50. Both switch moves only when some candidate's win-rate estimate beats the blueprint's first choice by ≥2 percentage points |
| Pairing | When the two planners choose the same, the deal has only one trajectory and the difference is exactly 0. At the first disagreement it forks into two trajectories, both keeping the same random-number state, and each continues with its own planner |
| Primary metric | Per-deal (aware − unaware) win rate of our side, in percentage points; 95% interval from a bootstrap over deals. Secondary metric: PPO `seat_return` |
| Plan | Seed 17101960, 800 deals per style, written to `protocol.json` before the run |

## Budget and deviations

- Budget approved by the user: rent one 64-core EPYC, total cost not above $2. Actually rented Vast instance 56445523 (machine 120634, EPYC 7742, quota 61 cores, $0.442/h including storage), 16:13 to 20:13 (Toronto time), **cost $1.76**, balance down from $5.20 to $3.44. The daemon and the deadline script destroyed the instance as planned.
- Each remote process is about 5 times slower than the Mac (2.25 GHz, hyperthreaded), and most deals fork in the endgame, so cost nearly doubles. Actual speed was about 110–140 deals per hour, far below the estimate.
- The original plan was to run indices 0–499 remotely and 500–799 locally. The local run was stopped by the user after 30 deals because the computer was too sluggish. This decision was made before any result was seen.
- Deals interrupted at the deadline tend to be the slow, forking ones, so using only the fully completed ones is not safe enough. **The primary analysis uses indices 0–200 only**: both styles finished this range, it is contiguous with no gaps, and has 201 deals per style. All completed deals (about 245 per style) are reported as a side result.

## Results

Primary analysis: indices 0–200, 201 deals per style.

| Style | Win rate, style-aware | Win rate, style-unaware | Difference (pp) | 95% interval | Forked deals | After the fork, aware wins / loses |
|---|---:|---:|---:|---|---:|---:|
| pass b=4 | 80.1% | 71.1% | **+8.96** | [+1.99, +15.92] | 182 | 34 / 16 |
| lead_single b=1 (1a opponent) | 70.1% | 68.7% | **+1.49** | [−3.48, +6.47] | 142 | 15 / 12 |

PPO return difference: +0.259 [−0.010, +0.527] for pass b=4, and −0.050 [−0.269, +0.169] for lead_single b=1.

Side result (all completed deals, possibly biased toward non-forking deals): pass b=4 +7.23 [+1.20, +12.85] (249 deals), lead_single b=1 +2.05 [−2.46, +6.56] (244 deals).

## Interpretation

1. **Against an extreme "loves to pass / never passes" opponent, targeting the whole endgame has clear value, about +9 percentage points of win rate (interval +2 to +16).** The one-step swap gave only +0.27, which shows the value really **accumulates over multiple steps**, and that consecutive endgame decisions matter more. The one-step test's conclusion ("knowing the style is not worth much") cannot be generalized to the whole deal.
2. **Against the 1a opponent pack (leads by playing singles, b=1), whole-segment targeting is +1.5 points, interval −3.5 to +6.5, indistinguishable from zero.** The current sample can neither confirm a gain nor rule out a gain of a few points. The September 30 ORACLE not winning is consistent with "very little exploitable value", but here we also cannot rule out "a few points of value that was simply not learned".
3. The first point shows: **when the style is obvious enough, "remembering the opponent's habits" is indeed valuable.** If the next step is to test whether a model can learn to exploit habits, it should pick an opponent style whose value is known to be clear (for example a strong bias on the pass axis), not the 1a kind.

## Limitations

- Search happens only after someone holds ≤10 cards; the opening and middle game are not covered. Both planners know the style's category and strength; only the "style-aware" one knows z.
- The search is coarse: only 4 candidates, 64 worlds, and a 2-percentage-point switching threshold. Forks are mainly caused by value noise: 91% of deals fork under pass b=4, and 71% against the 1a opponent.
- Each style has only 201 deals, so the intervals are wide; each is a single deal starting at level 2, not a full match. The remote machine runs torch 2.11 / x86 and the local one torch 2.14 / arm64; they are only required to agree within measurement error, and all 201 deals of the primary analysis come from the remote machine.

## Code and artifacts

- Code: [history_habit_round.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_habit_round.py), reusing the stylized model from [history_habit_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_habit_value.py). Tests: [test_history_habit_round.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_habit_round.py), 5 pass: the seat-2 rollout matches the seat-0 reference implementation; the switching-threshold logic; with identical types it never forks and the difference is zero; a full deal runs to the end; no search before the trigger.
- Artifacts: `.work/history-habit-round-2026-10-17/` holds `protocol.json`, `deals/` (per-deal records, including the part synced back from the remote machine) and `summary.json`. The machine-rental tooling, sync script and daemon log are in `.work/habit-round-vast-2026-10-17/` (`lifecycle.jsonl` records creation, destruction and balance). The remote source bundle is `source.tar.gz`, and the model source comes from the worktree matching qknorm.
- The earlier full-length search pilot (`.work/history-habit-round-pilot`, about 400 seconds per deal) and the endgame-only pilot (`pilot2`) were used only to measure speed and are not counted in the results.
