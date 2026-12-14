[中文](style-evolution-2026-10-06.md) | **English**

# Evolution of the main-line Transformer's play (2026-10-06)

Question: from the earliest Transformer checkpoint to m2, what new ways of playing did the model learn on the table?

## Setup

- 8 main-line checkpoints (lineage `history_ppo-2026092801-d1d612ae`, random initialization):
  u675 (44M decisions, the earliest one left on disk; earlier snapshots were deleted in the 10-03 cleanup),
  u2623, u4902, u9989, u15094, u20264, u27900 (m1), u35588 (m2).
- Each one plays against B11 (a fixed MLP opponent) on the same 1,000 duplicate deals (seed 20261006,
  each deal played once from each side, 2,000 deals in total), house rules, single deal, no tribute. CPU, sampling policy.
- Only the candidate model's seats and non-forced decisions are counted. Percentages are conditional proportions; intervals are 95% bootstrap intervals paired by deal.
- Code and raw data: `.work/style-evolution-2026-10-06/` (`record.py`,
  `analyze_multi.py`, `deep.py`, `deep2.py`; outputs in `style.txt`, `deep.txt`, `deep2.txt`).
  The recorder reuses `review_lib.py` from the 9-29 game review (`.work/game-review-2026-09-29/`).

## Results

Net levels per deal against B11: -0.49 → +0.03 → +0.22 → +0.49 → +0.77 → +0.95 → +1.24 → +1.58.
Double-up rate 16.7% → 52.2%, double-down rate 27.1% → 6.8%.

| Metric | u675 | u2623 | u9989 | u20264 | m2 u35588 | m2 − u675 |
|---|---|---|---|---|---|---|
| Share of bombs played when an opponent has ≤5 cards left | 6.8% | 16.7% | 29.7% | 30.0% | 38.8% | +30.6..+33.5 |
| Bomb played when only a bomb can beat the opponent (opponent has >5 cards) | 41.2% | 32.7% | 25.6% | 27.0% | 22.4% | −20.1..−17.6 |
| Going out with a bomb as the last play (count) | 0 | 9 | 36 | 115 | 287 | — |
| Not taking over from the partner when the partner has ≤5 cards left and is ahead | 65.1% | 76.9% | 84.1% | 84.1% | 88.6% | +20.8..+26.3 |
| Opening lead contains the smallest card | 47.5% | 49.1% | 47.6% | 42.4% | 37.0% | −11.6..−9.3 |
| Opening lead is a single | 17% | 18% | 26% | 27% | 32% | — |
| Mean of the highest probability at the opening lead | 0.32 | 0.44 | 0.56 | 0.66 | 0.63 | — |

Stable or present from very early on: 88–93% of single leads are lone cards (pairs, straights and so on are not broken up); the share of plays using the wild card is about 4%;
almost nobody finishes while still holding a bomb (≤1.1% for every checkpoint).

## Interpretation

1. Saving bombs for the endgame: with many opponent cards left, the model does not readily spend a bomb to take control; bombs are increasingly used to intercept when an opponent is about to go out,
   or kept as the player's own last play. This is the item that changed most after u675 and is still changing at m2.
2. Cooperating with the partner: when the partner is about to go out, let the partner go and do not fight for control (65% → 89%).
3. A more deliberate opening: the lead no longer mechanically plays the smallest card, and the probabilities of opening decisions are more concentrated.

## Limitations

- Conditional proportions are affected by the distribution of situations: as the model gets stronger, the frequency of reaching each situation also changes,
  so "change in play" and "change in situations" cannot be fully separated.
- There is only one opponent (B11), and only single deals without tribute were played, so tribute / return tribute and behavior across multiple deals were not measured.
- The 9-29 history ablation showed that the model at the time barely relied on history; "remembering opponent habits" was not measured here.
