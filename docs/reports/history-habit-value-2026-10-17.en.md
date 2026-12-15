[中文](history-habit-value-2026-10-17.md) | **English**

# Value of the "cheating" decision with implanted habits (2026-10-17)

Status: finished. Local CPU, all models frozen, no training, GPU use or main-line changes.

## Question

In [implanted habit 1a](history-habit-phase1a-2026-09-30.en.md) on September 30, the ORACLE group was given the opponent style z directly, yet did not play better than ROUND (−0.084). What had not been measured: **is such a style actually worth exploiting?** This round measures that ceiling directly. The planner is told the true z and does not read history, so the result has nothing to do with attention or PPO.

## Setup

| Item | Setting |
|---|---|
| Opponents | u2623 (`.work/lineage/main/u02623-172M.pt`) plus the same logit bias `z·b·f(a)` as 1a, z = ±1, prior one half each; both opponent seats share the same z |
| Self and partner | unmodified u2623 |
| Styles | lead_single b=1 (the 1a opponent pack), b=2; pass b=1, 2, 4; bomb b=1, 2 |
| Positions | 12 fresh deals, with u2623 playing a greedy prefix at all four seats; from each deal, one early/mid-game point for seat 0 (60–100 cards left) and one endgame point (≤56 cards), with ≥3 legal actions; 23 points in total (one deal had no qualifying endgame point) |
| Candidates | up to 6 per point, using the existing `candidates_for` (including the preferred move, pass, bombs, long combinations, etc.), chosen without looking at returns |
| Valuation | at that node, the three other players' private cards are re-dealt uniformly; each type × candidate gets two independent sets of 256 deals, paired within the same world, played to the end of the round |
| Metrics | primary: our side wins the round (percentage points); secondary: PPO `seat_return` |
| Budget | 7 styles × 23 points × 2 types × candidates × 512 = **759,808** branches, fixed before generation and all completed; 10 single-thread processes, about 56 minutes |

The pilot run (`.work/history-habit-value-pilot`, seed 17101800) was used only to measure speed. The formal run used seed 17101801, with entirely new positions and deals.

Three estimators (computed at each point, then averaged over the 23 points, with a 95% interval bootstrapped over positions):

- **plug-in**: pool the 512 deals, `mean_z max_a Q_z − max_a mean_z Q`. Because of the maximum it is **biased high** and can be read as an upper bound.
- **cross-validated gain**: choose the action with one half and score it with the other half, then swap the halves and average. It has selection noise and is **biased low**.
- **interaction strength**: compute "how the type difference varies with the action" separately in each half, then multiply; this is an unbiased estimate of the squared interaction. It measures "whether the opponent type changes the relative merit of the actions", even if the best action does not change.

## Results

Unit: win-rate percentage points.

| Style | plug-in (upper bound) | cross-validated gain | interaction RMS | overall type strength gap | positions where the best action changes with type |
|---|---|---|---:|---:|---:|
| lead_single b=1 (1a opponent) | +0.02 [0.00, +0.06] | −0.19 [−0.60, +0.16] | 0.68 | +0.43 | 3/23 |
| lead_single b=2 | +0.02 [0.00, +0.05] | +0.13 [−0.17, +0.48] | 0.87 | +0.83 | 2/23 |
| pass b=1 | +0.05 [0.00, +0.11] | −0.08 [−0.48, +0.34] | 0.81 | +1.20 | 3/23 |
| pass b=2 | +0.10 [0.00, +0.25] | −0.14 [−0.59, +0.31] | 1.44 | +2.94 | 2/23 |
| pass b=4 | +0.27 [+0.07, +0.52] | −0.20 [−0.79, +0.32] | 3.25 | +7.52 | 6/23 |
| bomb b=1 | +0.04 [0.00, +0.10] | −0.25 [−0.58, +0.02] | 0 | +0.59 | 3/23 |
| bomb b=2 | +0.12 [0.00, +0.28] | +0.04 [−0.16, +0.34] | 0 | +1.77 | 3/23 |

The "overall type strength gap" is our side's mean win rate at z=+1 minus that at z=−1. When the estimate of the squared interaction is negative, the RMS is recorded as 0. The secondary metric, PPO return, gives the same conclusion: the plug-in is at most 0.013, and all cross-validated intervals span zero.

## Interpretation

1. **The 1a opponent pack is itself barely worth exploiting.** Under lead_single b=1, even the upward-biased upper bound is only +0.02 percentage points (at most 0.29 at a single position). So the **simplest explanation of why ORACLE did not win on September 30 is that there was close to nothing to earn**; there is no need to explain it by "cannot read history" or "attention is broken".
2. **The method can detect differences.** Under pass b=4, the opponent type shifts our win rate by 7.5 points, with an interaction RMS of 3.25 points (interval of the squared interaction [5.1, 17.2], excluding zero), meaning the relative merit of actions really does change with the opponent. But the best action changes at only 6/23 points, and the upper bound is only +0.27 points: the differences fall mainly on the weaker actions.
3. **Increasing the bias strength mainly makes the opponent weaker; it does not make it more "worth exploiting".** The strength gap rises clearly with b (pass: 1.2 → 2.9 → 7.5), while the value of a one-step decision barely moves.

## Limitations

- At each point only one step of seat 0 is varied, and the rest is sampled to the end under a fixed policy. The value of a habit may lie in changing every step slightly and accumulating over the whole round (seat 0 makes dozens of decisions per round). **This round measured the value of one step, not the value of exploiting play over a whole round.** How much accumulates at ≤0.1 points per step has not been measured.
- There are few positions (23), at most 6 candidates, and the prefixes are generated by the greedy u2623; the type is specified at the node and the private cards re-dealt uniformly, which is not the conditional posterior in a natural match.
- The style is a single-axis logit bias. The habits of humans or DanLM may be concentrated in a few key decisions (such as whether to bomb in the endgame, or whether to let a play through).

## How to use this next

To measure the value of whole-round exploiting play, one could choose actions by the true z at every step (or give seat 0 a policy fine-tuned separately for z=±1) and compare the whole-round win rate against a type-blind policy. This needs a new budget and was not done in this round.

## Code and artifacts

- Code: [history_habit_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/history_habit_value.py). Tests: [test_history_habit_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_history_habit_value.py), 4 pass: the bias is added only once and matches the formula; a pure strength gap produces neither value nor interaction; when different types prefer different actions, both estimates equal 0.1; pure noise raises the plug-in but not the cross-validated estimate; the styled rollout goes through the cache path.
- Artifacts: `.work/history-habit-value-2026-10-17/`. `protocol.json` stores the budget and the source/model/engine SHAs, `nodes.json` stores the positions, `q/` stores all return arrays, and `summary.json` stores per-position results.
- Rerun: using the qknorm-matched source in `.claude/worktrees/heuristic-kirch-e482e8`, run generate, run and analyze in turn from the project root:

```sh
PYTHONPATH=.claude/worktrees/heuristic-kirch-e482e8:.:python:oracle \
  .work/history-decision-value-2026-10-17/venv/bin/python \
  bench/history_habit_value.py --stage generate --output .work/history-habit-value-repeat
```
