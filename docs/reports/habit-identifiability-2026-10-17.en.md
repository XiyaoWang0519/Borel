[中文](habit-identifiability-2026-10-17.md) | **English**

# Phase 0a: How Quickly Can an Ideal Observer Recognize a Style (2026-10-17)

Status: complete. Local CPU, 3 low-priority processes, about 13 minutes. The model is frozen, nothing is trained, and nothing costs money. This is phase 0a of the [style label vs public history plan](habit-attention-ab-plan-2026-10-17.en.md).

## What was done

- Opponent pack: u2623 plus a `z·b·f(a)` bias, with z = ±1 drawn once per match, identical for both opponents. Our two seats are the original u2623, sampled at temperature 1. Tribute and return tribute use the engine heuristic, matching training.
- Each setting played 64 full matches of at most 6 deals each, with z positive and negative in equal numbers.
- Both opponent policies are known, so every public opponent action has an exact likelihood ratio `log π₊(a) − log π₋(a)`; forced actions count as 0. With a 50/50 prior, the posterior of the true z is `sigmoid(z · Σ likelihood ratios)`.
- At each of our play decision points, two posteriors are recorded: **this deal only** (ROUND, reset at the start of each deal) and **the whole match** (FULL, accumulated from the first deal to the current one).
- The rule for choosing the strength was written into the plan and code before the run: for each axis, take the largest b that meets this condition: from deal 2 onward, in the first half of our decisions in the deal, the mean correct posterior for ROUND is < 0.75 and for FULL is > 0.95.

## Results

All values in the table are "mean posterior of the true style"; 1.0 means fully recognized, 0.5 means no idea at all.

| Style | From deal 2, first half: ROUND | From deal 2, first half: FULL | From deal 2, second half: ROUND | Deal 1, second half: ROUND | Rule met |
|---|---:|---:|---:|---:|---|
| pass b=1 | 0.691 | 0.983 | 0.847 | 0.875 | **Yes** |
| pass b=2 | 0.858 | 1.000 | 0.985 | 0.992 | No |
| pass b=4 | 0.948 | 1.000 | 1.000 | 1.000 | No |
| bomb b=2 | 0.747 | 0.975 | 0.877 | 0.868 | **Yes** |
| bomb b=4 | 0.889 | 1.000 | 0.982 | 0.988 | No |

Selected by the rule: **b=1 on the pass axis, b=2 on the bomb axis**. Per-deal data is in `summary.json`. For example, under pass b=1 the FULL posterior is 0.954 at deal 2 and rises to 0.998 by deal 4, while ROUND stays around 0.74–0.79 every deal.

## Interpretation

1. **pass b=4 is not suitable for testing "memory across deals".** Looking at this deal only, it already reaches 0.95 in the first half and 1.0 in the second half; the style is exposed within a few hands. So the value of the +9 points in the [whole-deal test](history-habit-round-2026-10-17.en.md) is mainly what **can be obtained from this deal alone**. When training with it, FULL ≈ ROUND is to be expected, and it cannot measure whether attention can read history across deals. It can still be used to test whether PPO can learn to exploit a style (loop 2).
2. **pass b=1 and bomb b=2 meet the condition**: looking at this deal only, a lot of uncertainty remains throughout, and after 1–2 deals of the whole match the style is nearly settled. Only in this setting does what FULL has beyond ROUND truly come from cross-deal history.
3. **But the value of these two weak styles is not yet known.** In the one-step test, the upper bounds for pass b=1 and bomb b=2 are only +0.05 and +0.12 points; whole-deal value has not been measured. Phase 0b of the plan (endgame search with the true z against the "this-deal-only posterior") is now necessary. If the cross-deal value is close to zero, training three arms on these two styles is pointless.

## Impact on the plan

- Phase 1 was originally set to use pass b=4. That setting does not hold and must change.
- Options:
  - Use **pass b=1 or bomb b=2** to test cross-deal reading, provided phase 0b first confirms they have cross-deal value;
  - Or **split into two steps**: first run only ORACLE and ROUND with pass b=4 to test whether PPO can learn to exploit; then test cross-deal reading with the weak styles.
- Phase 0b needs `history_habit_round.py` extended: the planner that "does not know the style" should instead weight by the ideal this-deal-only posterior, and start from deal 2 onward of multi-deal matches. The compute is comparable to today's whole-deal test, which will be slow on the Mac.

## Code and artifacts

- Code: [habit_identifiability.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/habit_identifiability.py). Tests: [test_habit_identifiability.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/tests/test_habit_identifiability.py), 4 pass: the features match the `style_feature` used in training; the likelihood ratio equals the log ratio of the two biased policies; the posterior lies in [0, 1], resets each deal, and the two views are identical in deal 1; the sigmoid is numerically stable under extreme evidence.
- Artifacts: under `.work/habit-identifiability-2026-10-17/` are `protocol.json` (written before the run), `matches/` (per-decision posteriors of each match), and `summary.json`.
