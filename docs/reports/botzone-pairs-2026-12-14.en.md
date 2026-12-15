[中文](botzone-pairs-2026-12-14.md) | **English**

# How the second deal of a ladder match is dealt

**In all 10 ladder matches recorded on December 4, the second deal reversed the seating order and was dealt anew.** The earlier wording "the two teams swap hands" was wrong. When choosing the version to put on the ladder, give different candidates the same two deals. Only when controlling for luck on its own should the two sides swap seats and replay the same deal.

## The evidence is in the first hand

Take the [first deal](https://botzone.org.cn/match/6b1350afac40a1496dab9a48) and the [second deal](https://botzone.org.cn/match/6b1350afac40a1496dab9a4d) at 18:45 Toronto time as an example. In the first deal the players are labeled A, B, C, D in playing order, and the second deal is D, C, B, A. Our side moved from seat 2 to seat 1, first lost 1 level, then won 2 levels, and the ladder gained 5.37 points.

If the hands had merely been swapped, every hand of the first deal should be found in the second deal, all 27 cards identical. I compared the four hands pairwise across the two deals, 16 comparisons. Ignoring even the suits, counting the cards of each rank, taking the smaller of the two hands and summing, the most similar two hands overlap by only 20 cards.

| Check | [Raw records](data/botzone-ladder-2026-12-04/pairs.csv) checked group by group |
|---|---|
| Seating order reversed, partners unchanged | all 10 groups conform |
| Any hand of the second deal has exactly the same ranks as any hand of the first deal | 0 of 160 comparisons. In each group the most similar two hands overlap by 19 to 22 cards |
| Level 2, no tribute, seat 0 leads first | all 20 deals conform |
| Rebuild our own hand, round and history from the raw plays, and check action legality | all 1,666 play requests pass |
| Compute levels from the finishing order and compare with the referee and the original table deal by deal | all 20 deals identical |
| Two-deal total and ladder change | all 5 groups with a net win gained points, all 3 groups with a net loss lost points, and the 2 tied groups lost 0.31 and 0.29 points |

These data support taking the positive, zero or negative total of the two deals as the local win/draw/loss. The sample comes from one account on one day. They cannot determine the full rating formula, the random algorithm for shuffling each deal, the distribution of the first player across matches on the whole site, or the weight of each opponent. The [platform ladder description](https://wiki.botzone.org.cn/index.php?title=天梯) publishes the pairwise calculation principle.

## What to do locally

The [evaluation entry point](../../eval/README.md#local-ladder) has the real seat 0 play first in both deals. In every four groups the candidate starts once from each of the four seats, sitting in seat `s` in the first deal and `3−s` in the second deal, with the whole table reversed. Each of the two deals is dealt 108 cards, and information from the previous deal is not carried over. Different candidates use the same seed, same partner and same opponents, and are compared by whole group.

**Report seat numbers uniformly only after play is finished.** During development the whole table was once rotated by an angle so that the candidate sat in seat 0 and then seat 1 in the model input. In a trial game, in one hand with the same cards and the same relative order, Sketch once played a full house and once played only a pair. This single example is enough to refute "rotation always gives the same play". The results of that version are discarded. The raw records are on this machine in `ladder/old-rotation.py` and `eval/audit-more.log`, seed 2026121803, second deal, hand 58.

With `--same-hands` the old same-deal comparison can be redone. With four identical seats and deterministic play, the same-deal comparison is necessarily a tie in every group, while a re-dealt game may have wins and losses. The two answer different questions. The [comparison program](../../eval/paired.py) refuses to mix them. The historical DanLM standard evaluation and the two training lines are left as they were.

## Review record

The [deal-by-deal evidence](data/botzone-ladder-2026-12-04/replay-2026-12-14.json) gives the replay number, the SHA-256 of the raw game record, the number of cards of each of the 15 ranks in each seat, the first player, the finishing order and the score. Each deal can be viewed by appending its number to `https://botzone.org.cn/match/`. The original pages and the checking program on this machine are in `.work/borel-review-2026-12-13/ladder/`. First read the four deal commands of each deal, then replay all plays in the referee's order. All comparisons were exhaustive checks.

There is also a replay discrepancy. One player's 27 passes are recorded as `[]` as they are, while in the history the referee sent to the next player they are written as `[[], []]`. Replaying this player from their own replies used to raise an error. The [parser](../../eval/botzone/protocol.py) can now read both forms, and a [test](../../tests/test_botzone.py) covers this example. The online submission was not modified.
