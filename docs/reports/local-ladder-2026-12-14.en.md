[中文](local-ladder-2026-12-14.md) | **English**

# After Changing Partners, Which Model Should Go on the Ladder

**Send Theorem u36456 to the ladder and keep training Lemma in parallel.** Across all three lineups, and with any one lineup removed, the new Theorem still leads the older Theorem u21700. Its lead over Lemma depends more on the lineup. When the two lines play each other directly at equal training volume or similar training time, we still cannot tell which is stronger.

December 14, Toronto. Below, a score of 55 means 55 points per 100 pairs. The net level gains of the two rounds are added: a won pair scores 1 point, a drawn pair half a point. This number cannot be converted into a Botzone rank. All brackets are 95% intervals.

![Does the conclusion hold with a different partner? Point estimates and paired intervals for each difference](assets/ladder-2026-12-14.svg)

## Take one seat, keep the other three fixed

| Partner | Older Theorem u21700 | Lemma u33232 | Theorem u36456 | New Theorem minus Lemma |
|---|---:|---:|---:|---:|
| Sketch | 51.95 | 52.86 | 53.39 | +0.54 [−1.37, +2.42] |
| guandan-rl | 61.28 | 62.48 | 63.01 | +0.54 [−1.27, +2.34] |
| DanLM | 47.27 | 46.88 | 49.68 | +2.81 [+0.98, +4.71] |
| Three tables, equal weight | 53.50 | 54.07 | **55.36** | **+1.29 [+0.24, +2.35]** |

Against the older version, Lemma scores 0.57 more [−0.50, +1.62] and the new Theorem scores **1.86 more [+0.76, +2.99]**. Each difference is computed from raw per-pair results first and rounded afterwards. [Per-pair results for training checkpoints](data/ladder-fresh-2026-12-14.json.gz) · [Per-pair results for the older version](data/ladder-release-2026-12-14.json.gz)

**Does the conclusion change without the table where DanLM is the partner?** The new Theorem still scores 1.59 more than the older version [+0.22, +2.98], and its lead over Lemma shrinks to +0.54 [−0.74, +1.79]. The other two leave-one-table-out comparisons also support the new Theorem leading the older one. This check was made after seeing the results. DanLM sits at every one of the three lineups, and none covers the ladder's closed-source opponents. [Per-table accounting](data/ladder-lineups-2026-12-14.json.gz)

**All four ladder pairs moved from seat 0 to seat 3. Does that affect the choice?** Looking only at the 512 local pairs with that seat order, the new Theorem scores 1.92 more per 100 pairs than the older version [−0.29, +4.10]. The average differences at the other three starting seats are also positive. Reweighting to the starting-seat proportions of the ten ladder pairs from December 4 gives +2.02 [+0.86, +3.22]. This is a post-hoc check. The main table keeps the four seats at equal weight, to avoid chasing the last few games with weights. [Ladder record](../topics/action-set-and-botzone.en.md#first-four-ladder-pairs) · [Per-seat accounting](data/theorem-opening-2026-12-14.json.gz)

### How it wins, and how it loses

Compared with Lemma, Theorem finishes first itself more often, by 1.22 percentage points [0.39, 2.06]. Its team also takes first and second more often, by 1.11 percentage points [0.33, 1.89]. But it also finishes last itself 177 more times, an increase of 1.44 percentage points [0.57, 2.31].

Of those 177 extra times, 109 of the difference come from rounds where its partner finished first: it finished last, yet the team still went up 1 level. **Looking only at whether it was the last one out would count those 109 as losses too.** Rounds where an opponent finished first and it finished last rose by 68, a difference of 0.55 percentage points [−0.17, +1.28]. The settlement does not show whether it gave way on purpose.

### Facing an opponent, should it answer more often

In the 12,288 rounds each played, find the first move where the two versions chose differently. In 4,215 rounds one played and the other passed, and in 3,687 of those the play being answered came from an opponent. Only those 3,687 disagreements are counted.

| What the answering side used | Lemma answers | Theorem answers | Average extra levels from answering instead of passing |
|---|---:|---:|---:|
| An ordinary play | 616 | 1,608 | −0.005 [−0.073, +0.062] |
| Only a bomb could answer | 614 | 535 | −0.045 [−0.137, +0.047] |
| Bombed although an ordinary play was available | 185 | 129 | −0.092 [−0.276, +0.086] |

Theorem is more willing to answer opponents with ordinary plays, yet it answers with bombs less often. The table counts only the moments where the two versions disagree; straight flushes and four jokers count as bombs.

To separate "that one move" from "how play continues afterwards", Lemma was made to play Theorem's move at just that point and then take back over, and the same was done the other way round. Including the 528 disagreements over answering a partner, 8,430 continuations were played in all. The two takeover directions are weighted equally, and rounds without such a disagreement keep their original result. Swapping only that move, Theorem's option changes the score by **−0.03 per 100 pairs [−0.59, +0.53]**. This does not explain the whole style's +1.29, and gives no reason to force the model to answer more. [Single-move swaps](data/ladder-first-play-2026-12-14.json.gz) · [Statistics by play type](data/ladder-replies-2026-12-14.json.gz)

## The bomb in hand can finish the hand: should it bomb

In the first round both versions lost 2 levels. In the second round, the player before you beats your partner's pair of aces with a pair of 2s. You have only six jacks left.

- **Theorem bombs out immediately** and finishes first. Its partner finishes last, so the team gains only 1 level. The two rounds total −1, and the pair is lost.
- **Lemma passes.** The partner first sheds a pair of small jokers, and the next player uses four aces. After the partner sheds a single 7 it has only a pair of 2s left. Only now does it bomb out with the six jacks; the partner takes the lead right after and plays the pair of 2s. First and second for the team, +3 levels, total +1, and the pair is won.

A different deal. The next player plays three 2s with a pair of 7s; you hold four kings and three 6s. Theorem bombs with the kings. It is immediately overbombed by five queens, but its partner still finishes first. At that point the next player still holds three aces with a pair of 9s, and leading them lets the partner cut in with five 5s. Had it passed first, after the next player shed the full house and used the five queens, it would have had only a single 6 to play. The two choices give +3 levels and −1 level respectively. Including the first round, both lines win the pair this time.

Both examples come from `paired_examples` in the [play records](data/ladder-replies-2026-12-14.json.gz). The first has guandan-rl as partner, pair 1137. The second has Sketch as partner, pair 704. Pairs are numbered from 0, and both are second rounds. The examples were chosen deliberately so that the effect of one move is isolated: once bomb or pass is fixed, every later move on the same line is the same whichever version takes over. They show why level differences and pair scores can tell different stories; they cannot estimate which style wins more often.

## Trained to the same stage, which line is stronger

Theorem's two seats played Lemma's two seats directly, then the teams swapped and replayed the same deal. The table gives Theorem's score; 50 is even. Each row has 2,048 pairs, and all rows use the same deals. [Per-pair data and checkpoint counts](data/ladder-controlled-2026-12-14.json.gz)

| Comparison | Theorem | Lemma | Score per 100 pairs [95% interval] | Net levels per round [95% interval] |
|---|---|---|---:|---:|
| Equal decisions | u32984 | u32984 | 48.83 [47.07, 50.59] | −0.008 [−0.053, +0.035] |
| Similar training time | u35712 | u33232 | 51.07 [49.32, 52.78] | +0.019 [−0.026, +0.063] |
| Checkpoints chosen this time | u36456 | u33232 | 48.63 [46.88, 50.34] | −0.009 [−0.054, +0.036] |

In the first row both sides have 2,161,639,424 decisions. In the second row the cumulative seconds stored in the checkpoints are 130.93 and 130.56 hours, about 22 minutes apart; Theorem did 2,480 more updates. The two lines run on different hardware, so this row combines differences in machine, software and model. None of the three rows can tell which wins more, and none measured either model's ceiling.

## Why keep both public opponents

Two copies of the same model as partners, search off on both sides. Again 2,048 seat-swapped deals, every round scored by the same rules. Each cell is the score per 100 pairs, with the 95% interval in brackets.

| Our side | vs DanLM v1 | vs guandan-rl v1.16.1 |
|---|---:|---:|
| Sketch u36000 | 57.25 [55.49, 59.01] | 36.89 [35.21, 38.55] |
| Lemma u33232 | 72.29 [70.70, 73.90] | 51.51 [49.78, 53.22] |
| Theorem u36456 | 72.73 [71.17, 74.37] | 52.66 [50.93, 54.35] |
| guandan-rl | 70.61 [68.97, 72.19] | — |

DanLM suits tracking change over months. guandan-rl gives both larger models more trouble. Theorem scores 1.15 more than Lemma against it [−1.15, +3.47], which is not enough to call it stronger.

**With fewer first places, how can it win more pairs?** In 4,096 rounds against guandan-rl, Theorem finished first 2,027 times, 49.49% [48.39%, 50.59%]. Splitting by pair shows why.

| What happened in the pair | Our pair wins | Their pair wins | Difference in pairs |
|---|---:|---:|---:|
| Won both rounds | 254 | 275 | −21 |
| One round each, +3 levels vs +1 or +2 | 339 | 251 | +88 |
| One round each, +2 levels vs +1 | 114 | 72 | +42 |
| Total, plus 743 drawn pairs | 707 | 598 | +109 |

After finishing first, whether it can also get its partner out decides many split pairs. The table is the complete count for this batch of deals. On the real ladder both the opponents and the deals change.

### How much does same-deal seat swapping amplify the edge

Take Theorem's raw results against DanLM, without replaying a single hand. First pair the original two rounds back together, then combine each first round with each of the other 2,047 second rounds. The second method keeps every round's level difference and breaks only the correlation from the two rounds sharing hands.

Per 100 pairs, 72.73 becomes 66.71 [65.50, 67.94], a difference of −6.02 [−6.87, −5.16]. Against guandan-rl the difference is −1.00 [−1.90, −0.08]. So same-deal evaluation is good for removing luck, but no single deduction converts it into a ladder simulation. No sample was added here: we resample the original 2,048 pairs and exclude every recombination drawn from the same pair. [Calculation and intervals](data/ladder-regroup-2026-12-14.json.gz)

The [external model setup notes](../../eval/README.md#local-ladder) list versions and rule differences. In guandan-rl's [own evaluation](https://github.com/wlx7/guandan-rl/blob/e1a27d889a5adc38bffab8321336998d18b9bdcd/docs/ARENA_DANLM.md), 63.5% is a win rate over 1,255 rounds with search and with tribute. Here the level is fixed at 2 and two rounds are scored together, so the numbers are not directly comparable.

## Opponents with search on

**Keep guandan-rl with search as the strong opponent.** Same deals, seats swapped, and only the two opposing seats simulate ahead before playing; our side still picks moves directly. With the opponents' full search on, both lines go from near even to clearly behind. [Raw comparison](data/opponent-search-2026-12-14.json.gz)

| Our side | Opponents search off | Opponents search on | Points per 100 pairs we lose |
|---|---:|---:|---:|
| Lemma u33232 | 51.51 [49.78, 53.22] | 44.09 [42.38, 45.85] | 7.42 [5.10, 9.72] |
| Theorem u36456 | 52.66 [50.93, 54.35] | 44.65 [42.90, 46.41] | 8.01 [5.69, 10.30] |

With search on, Theorem scores 0.56 more than Lemma [−1.78, +2.93]. Re-pairing first rounds with second rounds from other pairs, Theorem still loses 5.63 points [4.14, 7.14]. This measures only both opposing seats searching together; the 8.01 points cannot be carried over to adding search to one Theorem seat.

### Which stage is worth the most

The opponents' search was extended stage by stage. Search stops once the four players together hold 56 or 28 cards, and moves are then chosen directly. The shared opening reuses the move-by-move record; after the choices diverge, the round is replayed to the end. Each row is compared with the setting before it, scored from our side. Time is the share of actual move-selection time in the opponents' full-search version. [Four settings and per-pair results](data/opponent-stages-2026-12-14.json.gz)

| Search range added for the opponents | Lemma score change | Theorem score change | Share of time vs Theorem |
|---|---:|---:|---:|
| From off to the opening only, 57+ cards left | −0.44 [−2.61, +1.83] | −0.78 [−2.95, +1.39] | 51.6% |
| Then through the middle, 29 to 56 cards left | −2.93 [−4.47, −1.42] | −2.81 [−4.25, −1.32] | 36.9% |
| Then to the end, 28 cards or fewer left | −4.05 [−5.03, −3.08] | **−4.42 [−5.49, −3.32]** | **10.0%** |

The remaining 1.5% went to choices that did not trigger search. Time includes the opponents scoring candidates and is affected by concurrency, so it is not Botzone time. These are results for adding search in the order above. How much the last stage alone is worth still needs its own test.

### The gain is in where the partner finishes

Against Theorem, extending the opponents' search to the last 28 cards gains them **90.5 points** over 2,048 pairs. Aligning the finish orders of both rounds, pairs fall into three classes by whether the first-place finisher of either round changed. The right column scales to all 2,048 pairs; the three rows sum to 4.42, and each interval is resampled separately.

| From searching until 28 cards left to searching to the end | Pairs | Total opponent gain | Contribution per 100 pairs |
|---|---:|---:|---:|
| Same first-place finisher in both rounds | 1,797 | 61.5 | 3.00 [2.20, 3.83] |
| First place moved to the partner, winners unchanged | 138 | 13.5 | 0.66 [0.32, 1.03] |
| Winner changed in at least one round | 113 | 15.5 | 0.76 [0.12, 1.39] |

In the first row, 174 pairs scored better, 59 worse and 1,564 were unchanged. With the same first-place finisher, the level difference depends only on where that player's partner finishes. Against Lemma the pattern is similar: the 1,809 pairs with the same first-place finisher in both rounds contributed 56.5 points, 2.76 per 100 pairs [2.03, 3.52]. This is accounting by outcome; it cannot be used to infer the model's motives.

**A pair of 10s and a small joker: which to lead first?** Pair 128, first round, move 73: guandan-rl has the lead and its partner holds a single 3. Leading the small joker and then the pair of 10s takes first place, but the partner finishes last, +1 level only. Search instead leads the pair of 10s; the next player answers with a pair of kings and leads a 5. The previous player's 4 cannot beat it. The small joker finishes, the partner takes the lead, first and second, +3 levels. The other round's −3 is unchanged, so the pair goes from lost to drawn.

Swap only the previous player's 4 and the next player's 5, and the first 72 moves need no change. Leading the pair of 10s again, the next player answers with the kings and now leads the 4, and the previous player takes first place with the 5. This line goes from +3 levels to −1. Leading the small joker first still gains 1 level. [Four lines of play, 30 hidden-hand samples and move-by-move rechecks](data/opponent-choices-2026-12-14.json.gz)

Lemma and Theorem each took guandan-rl's seat to choose just this one move. Both broke the pair of 10s. Next, look at the 610 pairs against Theorem where the last-stage search changed only one move across both rounds and no rule conflict occurred. Relative to the opponents' original direct play, opponent search gains 7.21 per 100 selected pairs [5.00, 9.43], and Theorem choosing that move gains 4.10 [2.38, 5.90], a gap of 3.11 [1.56, 4.67]. In the 560 such pairs against Lemma, the two stand-ins differ by 0.80 [−0.80, 2.41]. This compares only positions where search changes the choice and cannot be extended to whole matches.

**When the first divergence appears, how many players are still in?** Of the 90.5 points gained against Theorem, 41.25 come with all four still in, 41.75 with three left and 7.5 with two left. Per 100 pairs these are 2.01 [1.14, 2.89], 2.04 [1.44, 2.66] and 0.37 [0.20, 0.55]. Each round includes everything that changed afterwards, so this cannot tell how much search at only one stage would win.

Next, look first at **how, with three or four players still in, to win one more level from the same first place, or let the other side win one less.** With two players left, [giving Theorem every chance that guarantees third place](endgame-2026-12-14.en.md) also rarely changes pair scores.

<details>
<summary>Versions, timing, scoring and recheck scope</summary>

Same-deal pair numbers 0 to 2047, deal seed 2026121401. The opponent is guandan-rl v1.16.1, commit `e1a27d88`, file `guandan-medium.pt`, configured inside the file as `large`. Upstream `ENDGAME_FAST` with two threads. Before each choice the random seed is set to `568991 + (2026121401 + pair number) × 4096 + round number × 2048 + moves played`; pair number, round number and moves played all start from 0. Search is triggered by the upstream conditions. Replacing the hidden-hand placeholders and repeat runs were checked on two further non-overlapping sets of deals, not counted in the scores.

With search off, the 8,192 rounds of both lines settle identically on Mac and Linux. The 8,192 rounds with opponent search on were replayed move by move and recomputed. The staged trials additionally checked play and settlement in 16,384 rounds. The 80 means and intervals were recomputed from each pair's two finish orders, resampling the same original pair numbers together, seed 20261214, 10,000 times. Single-move comparisons are resampled in pairs within their own selected sets.

The three classes in the table above can be recomputed directly from `theorem-until28` in `opponent-stages` and `theorem-on` in `opponent-search`. For each pair take the 3rd and 7th numbers in `rows`, the seat numbers of the first-place finishers in the two rounds; seat parity marks the team. Each class sums the difference in our pair score before and after, with pairs of other classes counted as zero.

For the split by players left, look at the last number in each round's record in `diverged` of `theorem-until28`. Each pair first replaces the first round's level difference, then the second round's, recording the two pair-score changes separately. The calculation is repeated with the order swapped and each round averaged, hence the quarter points. The sum over both rounds equals the opponents' gain pair by pair. The staged, single-move and by-outcome splits are exploratory checks.

</details>

## Which version represents the live bot

The older version uses the code and weights of Theorem u21700 as submitted at the time. The u21700 training checkpoint kept locally is in single precision; the live weights are stored in half precision and computed in single precision. We let the original submitted package decide how that seat plays in the simulated games and, at the first differing choice, replayed onwards from there, rather than copying whole games across.

- In 12,288 rounds, 35 rounds had a first differing candidate choice. Swapping the card-reading program and the weights crosswise in the same position, 32 can be attributed to storage precision and 3 to opening-history parsing. In 2 more rounds the first difference was at another seat; both computing environments were checked separately.
- Fixing only the [opening history](botzone-pairs-2026-12-14.en.md) in the original version, weights unchanged, changes the choice in 3 rounds. Only DanLM as partner, pair 1534, changes its settlement: the first round's +2 stays, the second round goes from −3 to −2, and the pair goes from lost to drawn. The fix removes a card-tracking error; it cannot explain the new version's lead.
- On this batch of deals, the single-precision training checkpoint scores 0.04 more than the original package [−0.02, +0.11]. The main table uses the actually submitted u21700. The new Theorem and Lemma infer from frozen checkpoints. [Comparison of submitted package, checkpoint and fixed version](data/ladder-release-2026-12-14.json.gz)

**Would switching the new version to the live program change the conclusion?** In the same 12,288 rounds Theorem had the turn 262,382 times, 213,134 of them with a choice. Replaying that seat with the deployed single-precision NumPy implementation produced a different choice in just one round. After replaying that round, every one of the 1,047,393 plays and passes was checked move by move with the rules engine; finish orders and net levels of all 12,288 rounds are unchanged. [Per-table recheck and the one differing continuation](data/theorem-package-2026-12-14.json.gz)

Sketch as partner, pair 942, first round: Theorem holds five 5s and decides to bomb with four. The two options differ only in using the 5 of diamonds or the 5 of clubs. When the original evaluation machine replayed it, the two bombs' scores differed by 0.0000038, exactly the smallest gap single precision can separate there. On the same Linux evaluation machine, the training side, the deployment side and the final uploaded archive all gave the two bombs the same score and picked the one listed first. The next player beats it with four aces and goes out with a last 9. The two continuations are identical. [Item-by-item check of the same input](../topics/action-set-and-botzone.en.md#theorem-deployment-checks)

This whole-game recheck used uncompressed weights resident in memory. The platform reopens the compressed files every time, so cold-start time and real games are checked separately.

### Could rule differences sway the conclusion

guandan-rl occasionally declares a straight flush with no wild card as an ordinary straight. This evaluation takes the next item from the judge's legal plays instead and logs each case. Across 16 same-deal comparisons, 65,536 rounds, it happened 22 times in 18 two-round pairs. Across 9 fresh-deal comparisons, 36,864 rounds, it happened 17 times in 14 two-round pairs.

In Theorem's 2,048 pairs against guandan-rl, 4 pairs hit this difference with search off and 0 with full search. Removing every pair that hit it in any of the four settings, Theorem loses 4 pairs and the before-and-after gap with search is 7.95; Lemma loses 7 pairs and the gap is 7.45. Neither line's direction changes.

## How it is computed and how to recheck it

Level fixed at 2, no tribute. Every candidate starts with empty memory and plays its highest-scoring legal move. Apart from the separately listed search comparisons, the other seats also have search off. One seat is the candidate; the other three are Sketch u36000, DanLM v1 and guandan-rl, one each. With Sketch as partner, the next and previous players are DanLM and guandan-rl; with DanLM, guandan-rl and Sketch; with guandan-rl, DanLM and Sketch. In the second round the whole table is reversed. Changing partner also changes the two opponents, so the score difference cannot all be credited to teamwork.

The [20-round ladder replays](botzone-pairs-2026-12-14.en.md) justify the reversed redeal. In the first round of a fresh deal the candidate sits at seat `(seed + pair number) % 4`, and in the second at `3 − original seat`; seat 0 leads in both rounds. Seed 2026121801. After recording finish orders, the candidate is mapped to seats 0 and 1 for scoring. Same-deal comparisons played directly against external models use seed 2026121401, keeping hands and the first player fixed while the two teams swap. The two batches of deals do not overlap.

Each pair adds the net levels won in its two rounds: positive scores 1, zero scores half, negative scores 0. Reports multiply the mean by 100. Differences are first computed within the same pair and lineup, then the three lineups are averaged with equal weight. Each candidate actually played 12,288 rounds, but there are only 2,048 independent sampling units. Complete pair numbers are drawn with replacement separately by first-round seat, with the three lineups, both rounds and all candidates drawn together. Same-deal comparisons draw pair numbers directly. Seed 20261214, 10,000 repetitions, 2.5% and 97.5% quantiles. Intervals reflect only variation from the deals. Each line had just one training run, and the opponents were not drawn at random from the whole ladder.

The [run notes](../../eval/README.md#local-ladder) give the commands for the three table setups and the merge. All data below is gzipped JSON; after downloading, read it in Python with `json.load(gzip.open(path))`. In `tables`, each row of `rows` is our level difference in the two rounds followed by the four seats of each round in finish order. Each item in `summary` gives mean, lower bound and upper bound. Weights, engine and deal sequences are identified by SHA-256.

**Scores can be checked without the model.** Look at where the first-place finisher's partner finishes: second, third or fourth gives that team +3, +2 or +1 level. Recomputing from finish orders with this rule, all 114,688 rounds match: 16 same-deal tables, 9 fresh-deal tables and 3 submitted-package tables. Each table's means of seven quantities also all match: pair score, net levels, our team first, self first, our team first and second, their team first and second, and self last. The three tables share some deals, so they are not 114,688 independent samples.
