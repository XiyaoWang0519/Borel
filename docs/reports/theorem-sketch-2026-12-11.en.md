[中文](theorem-sketch-2026-12-11.md) | **English**

# Which hands make Theorem and Sketch choose differently

December 11, 2026, Toronto. Theorem v0 (u21700) and Sketch v9 (u36000) as on Botzone, played locally at level 2, no tribute. The trigger was [this ranked match](https://botzone.org.cn/match/6b1c50bf7c4b853066bcf6de), in which Theorem passed 11 times in a row at the start; replaying the release package gives identical results every time, and Sketch also passes on all 11 of those hands.

**When both could beat the play, Theorem did not show a higher overall tendency to pass.** It is more willing to break up pairs and triples to answer a single, and less likely to use a bomb to beat an opponent. The specific differences vary with the combination type and the number of players left. Over 520 fresh deals played with swapped seats (1,040 rounds), Theorem won 597 rounds, a win rate of **57.40% [55.29%, 59.42%]**, with a net gain of **0.422 levels per round [0.335, 0.508]**. The number of times each side took the top two places by itself was 282 and 167, a gap of 11.06 percentage points [8.17, 13.85]. This describes only how these two archived checkpoints performed in this setup; it cannot be attributed to any one style of play or to model size.

## Showing both the same position

At every step both models were shown the same hand, public history and legal plays. Only the model whose turn it was actually played. After excluding cases with only one possible action there are 73,854 decisions, and the first choices differ in 26.61% [26.24%, 26.98%]. Grouping the same rank across different suits, while still distinguishing wild cards, combination types and announced ranks, the difference is 24.14% [23.78%, 24.51%]. When leading this proportion is 41.26% [40.33%, 42.21%], and when following it is 20.47% [20.09%, 20.86%].

In what follows the last column is always Theorem minus Sketch, in percentage points, with brackets giving a 95% interval from resampling whole deals. Bombs include straight flushes and the four-joker bomb. "Ordinary cards" means the play can be legally beaten without using a bomb, including usable wild cards and jokers.

| Share of follows that passed | Opportunities | Theorem | Sketch | Difference and interval |
|---|---:|---:|---:|---:|
| Has a play that beats | 60,803 | 54.32% | 54.44% | −0.12 [−0.48, +0.23] |
| Opponent is on top, has a play that beats | 45,684 | 44.30% | 44.28% | +0.02 [−0.42, +0.46] |
| Partner is on top, has a play that beats | 15,119 | 84.58% | 85.14% | −0.57 [−1.03, −0.11] |
| Opponent is on top, has an ordinary-card play that beats | 27,597 | 25.97% | 27.25% | −1.29 [−1.81, −0.74] |
| Opponent is on top, can only beat with a bomb | 18,087 | 72.28% | 70.27% | +2.02 [+1.31, +2.75] |
| Opponent plays a single, can follow with a single | 15,550 | 20.30% | 23.55% | −3.25 [−3.91, −2.55] |
| Opponent plays a pair, can follow with a pair | 4,903 | 28.02% | 26.51% | +1.51 [+0.32, +2.69] |
| Opponent plays a triple, can follow with a triple | 987 | 41.95% | 34.35% | +7.60 [+4.70, +10.36] |
| Opponent plays a full house, can follow with a full house | 3,782 | 32.97% | 30.04% | +2.93 [+1.71, +4.21] |

Disagreements in which one model plays and the other passes make up 13.06% [12.76%, 13.37%]; Theorem passed alone 3,932 times and Sketch passed alone 4,008 times. The totals are close, but which hand to play is often different. Looking at 136 deals first, then the remaining 384 deals separately: when the opponent plays a single and it can follow, Theorem passes 3.42 percentage points less often [−4.20, −2.58], and when the opponent is on top and it can only bomb, it passes 2.16 percentage points more often [1.34, 2.97].

| Specific choice | Opportunities | Theorem | Sketch | Difference and interval |
|---|---:|---:|---:|---:|
| First lead of the deal is at least three cards | 520 | 62.69% | 53.46% | +9.23 [+5.00, +13.65] |
| First lead of the deal is a straight | 520 | 24.62% | 17.31% | +7.31 [+4.04, +10.58] |
| Leads a straight afterwards | 12,011 | 8.70% | 8.82% | −0.12 [−0.51, +0.29] |
| When it can follow an opponent's single, breaks a natural pair or triple to follow the single | 15,550 | 16.87% | 13.34% | +3.54 [+2.96, +4.13] |
| When it can follow an opponent's single and holds a joker, follows with a single joker | 9,054 | 36.64% | 33.78% | +2.86 [+2.11, +3.60] |
| Opponent is on top, a bomb is available, plays the bomb | 40,723 | 14.80% | 15.98% | −1.18 [−1.55, −0.82] |
| One opponent has finished, our side still has two players, the other opponent still holds cards after playing, a bomb is available, plays the bomb | 2,060 | 22.91% | 28.01% | −5.10 [−6.81, −3.42] |
| Only one player left on each side, the opponent still holds cards after playing, a bomb is available, plays the bomb | 906 | 40.29% | 34.44% | +5.85 [+1.68, +10.20] |

The first lead is the same in both seat swaps, so the table counts it once. A natural pair or triple is counted when that rank has exactly two or three cards, excluding the heart 2 and the jokers. Over a full round, both models used about 1.55 bombs per seat on average, a difference of +0.001 [−0.025, +0.027]. The timing of bombs separates the two models better than the total count does.

## How common is passing 11 times in a row

Counting the trajectories actually played, each model has 2,080 seat samples. Seats that passed on 11 or more consecutive turns of their own, with a beating play available every time: Theorem has 49 seats (2.36%) and Sketch has 29 (1.39%), a difference of +0.96 percentage points [0.24, 1.68]. Restricted to 11 consecutive voluntary passes starting from the opening, there are only 7 and 1, a difference of +0.29 percentage points [0.05, 0.58]. These rare cases are easily affected by individual deals.

If cases with no beating play are included, the share of rounds containing at least one run of 11 passes is 5.29% and 5.53%, a difference of −0.24 percentage points [−1.54, +1.06]. These numbers are affected by both opponents' and partners' plays at once. The two models' pass rates on the same hand cannot be multiplied directly to estimate the probability of a run of passes.

## Change one hand only, then play on to the end

For positions with at most 12 cards left, taking each card number in turn, six cases were drawn from each of three kinds of disagreement (Theorem keeping a bomb, Theorem breaking a combination or using a joker to answer a single, and Theorem leading a triple). The two branches change only this one step; the other seats and all later models stay fixed, and the plays follow the new position. The scores below are from the viewpoint of that seat's side. Card number, seat-swap index and decision index start from 0, and forced passes are omitted.

- **2 / 1 / 62, keeping the bomb wins one more level.** The opponent plays a J; the player holds 777, 88 and four 10s, and the partner has 4 cards left. Theorem passes. The partner takes 1st finisher with four 9s, the player takes the lead via the partner's wind and plays 777 with 88, the opponent plays three As with two 6s, and the player goes out with four 10s, a double-up win by 3 levels. With Sketch's choice, bombing the four 10s first and then playing 777 with 88, the player finishes first and the partner third, winning by 2 levels. What the partner actually held was seen only in the post-hoc review.
- **0 / 0 / 44, keeping the bomb loses two more levels.** Facing 556677, the player holds a wild card, three 7s, five 8s, a pair of 10s and the small joker. Theorem passes, and the opponents later take both top places, a loss by 3 levels. With Sketch's choice, bombing on the spot with the wild card plus three 7s, the player finishes second, a loss by 1 level.

The small samples only illustrate how a disagreement affects a round; they do not estimate the average payoff of forcing a change of policy.

## Checks and data

Code version `d51411e`. The policy weights come from the two Botzone release packages, with Theorem stored in half precision and Sketch in single precision; after loading the corresponding PyTorch models, both were run in single precision on the local CPU, taking the highest-scoring action, with no search. Used `gd.RuleConfig.botzone()` and `eval.duplicate.generate_deals(520, 202612117, 0)`, with a random first player and the two sides swapped for each deal. On the first deal, both rounds were rechecked with uncached single-step inference over a total of 306 choices by both models, all matching. All matches were additionally checked hand by hand with the engine for the number of legal plays, the acting seat and the finishing order. Resampling whole deals with replacement 5,000 times over the 520 deals, the two rounds of the same deal and all decisions are drawn together. Intervals are computed item by item, and the many sub-scenarios are exploratory comparisons. Results for single rounds at level 2 without tribute do not represent other level cards, full level-up matches or online ranked win rates.

- The [per-game record](data/theorem-sketch-2026-12-11/games.json.gz) contains checksums of the weights, source and deal set. Games 2i and 2i+1 correspond to deal i, with Theorem seated at 0/2 and then 1/3. Each step records, in order, the seat, the number of legal plays, and the two models' indexes in the engine's play table. The engine skips forced passes automatically.
- In the [statistics and intervals](data/theorem-sketch-2026-12-11/summary.json), each `seat` row gives, in order, the numerator and denominator for the two models and the difference, with the lower and upper interval limits (proportion or count per seat). The disagreement rates in `matched` and `detail` use zero as the reference, and the first hand keeps its duplicated rows from both rounds. The seat statistics separately reconstruct forced passes hand by hand.
- The [18 hand branches and outcomes](data/theorem-sketch-2026-12-11/replay.json.gz) keep the card layout of each hand and the two continuations. The scripts and unsummarized records are in `.work/behavior-1211/` on the local machine.
