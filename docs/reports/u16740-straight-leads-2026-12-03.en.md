[中文](u16740-straight-leads-2026-12-03.md) | **English**

# For the same deal, does how the next player responds change which play to lead?

December 3, 2026, Toronto. A review of u16740 from the November 30 training line against DanLM v1 over 1,000 duplicate deals, each played twice with seats swapped. Both sides play the highest-scored play, with tribute and return tribute fixed. In addition, 960 local CPU replays were run on 160 leading positions from play 51 onward.

**In 18 positions, changing the lead play changed the winner. Changing only the next player's first response to the lead changed the level difference between the two ways of leading in 22 of the positions, and in 3 of them it reversed which way of leading is better.** The 160 positions come from 136 deals and are the subset in which a straight and another ordinary way of leading can be compared. The numbers below cannot be read directly as a training gain or a win-rate improvement per hundred deals.

## Giving the same hand to two models

We took the 2,306 responses in actual DanLM play to our ordinary straight in which there was a real choice. With the acting seat's hand, the table and the deal's public record held fixed, u16740 chose at that seat from the candidates both engines can represent. All 2,306 of DanLM's actual plays are among our candidates. Differences and 95% intervals come from 5,000 resamples grouped by original deal number; the same deal with swapped seats and multiple responses within one deal are resampled together.

| Situation facing a straight, and play | DanLM actual | u16740, same hand | DanLM minus u16740, percentage points |
|---|---:|---:|---:|
| All 2,306 plays, beating with a bomb (including straight flush) | 18.08% | 13.70% | +4.38 [2.73, 5.99] |
| All 2,306 plays, beating with a larger ordinary straight | 30.53% | 32.87% | −2.34 [−3.65, −1.09] |
| Of these, 871 plays, directly following the straight led, beating with a bomb | 10.10% | 8.61% | +1.49 [−0.58, 3.62] |
| The same 871 plays, beating with a larger ordinary straight | 40.07% | 44.09% | −4.02 [−6.43, −1.68] |

Conversely, asking DanLM how it would play from the 2,852 positions in actual play where our side met a straight, DanLM's first choice was a bomb 34.50% of the time, while u16740 actually did so 15.71% of the time, a difference of +18.79 percentage points [17.05, 20.57]. The card distributions reached from the two kinds of seats differ; the same-hand swap comparison holds within each sample. "Same hand" here means the two policies see the same acting seat's own cards; the opponents' private cards are used only for review afterward.

## Three hands you can follow directly

**Deal 493, swapped seats b, play 59, level 6.** Our player 1 holds the big joker, a heart 6 (wild card), AA, 5555, a 4, a 3 and 22. After leading 778899 and all three others passing, the next player, DanLM, had nine cards left. Here the model used the wild card to make AA2233 and kept 5555, and again all three others passed. It then led a single 4; after it was beaten, it had to take back with the big joker, and the next player then bombed the big joker with four 8s, and our side finally lost 1 level.

Changing only play 59 to A, 2, 3, 4 plus the wild card as the straight A2345, DanLM also let it pass. But our side still kept a 2, an A, the big joker and four 5s, and this time our team went out as the first two finishers and won 3 levels. If only the next player's first move is decided by u16740, with the same hand it would bomb directly with the four 8s; both ways of leading then lose 1 level in the end. The pass on the previous trick was visible at the time, while the four 8s were only known afterward. DanLM passed against both ways of leading at the time; when it brought out the bomb and what our side had left after finishing the lead together decided this 4-level gap.

**Deal 602, swapped seats b, play 51, level K.** We hold 20 cards and actually led 556677. Against the real DanLM, this play lost 1 level, while leading 34567 instead won 1 level. The next player's nine cards were AAA, 4444 and 33. DanLM passed against both ways of leading. Handing only its first move to u16740, it bombed with four 4s against both leads, and play then returned to DanLM. In that case leading 556677 still lost 1 level, while leading 34567 lost 3 levels. If from then on the two opponent seats were always switched to u16740, the two plays lost 2 and won 1 level respectively, so how the next few tricks are played also changes the conclusion. This next player had not faced our ordinary straight or consecutive triples before this point, so this deal has very little direct evidence for this judgment.

**Deal 416, swapped seats b, play 52, level J.** On the previous trick, again we led 778899 and all three others passed. This time the model led 333444 (a plate) and won 2 levels; leading A2345 instead, all three passed again, but our side finally lost 2 levels. If one only asks "can the straight win this trick", the two deals give the same answer; the remaining cards and the overall result are opposite. After looking at the cases, we went back through the 160 plays and found 5 that meet the condition "our own previous lead was a straight or consecutive triples, all three passed, we lead again, and the next player is an opponent". The level difference of choosing the straight relative to the other way of leading was −4, −1, 0, +1 and +4; among these, only deal 493 has a straight and consecutive triples exactly as each other's alternatives. This condition has not yet been tested on independent deals.

## How the 160 plays look overall

Following the original record of the deal, we selected our leads from play 51 onward. When the actual choice was an ordinary straight, we took the highest-scored other ordinary card type among the model's top four groups; when the actual choice was another ordinary card type, we took the highest-scored ordinary straight among the top four groups. Within a group, the probabilities of candidates that have the same rank and card type and differ only in suit are added; the wild card is listed separately; actual play still uses the highest-scored single candidate. All candidates come from the model's own alternatives. No wins or losses or opponent hands were looked at when choosing the positions. Of the 62 plays that originally led a straight, 51 met the condition, and another 109 plays originally led other ordinary cards. Each position is changed by one step independently, and the results cannot be added into a whole-deal gain.

For each play, the original way of leading and the alternative were each played under three opponent conditions, six times in all. For the 160 runs with the original opponents and original lead, the public actions before the starting point were verified play by play, and afterward the actions, full finishing order and scores were all reproduced. All six kinds of branch played out normally.

| Opponent setting | Other ordinary lead minus straight, mean level difference per selected position (95% interval) |
|---|---:|
| Two DanLM opponents as usual | −0.038 [−0.303, +0.214] |
| If the first move falls to an opponent, only that seat responds with u16740, then DanLM resumes | +0.056 [−0.202, +0.300] |
| From the lead onward, both opponents switched to u16740 | +0.069 [−0.212, +0.363] |

Against the real DanLM, choosing another ordinary lead was better in 36 plays, tied in 85, and choosing the straight was better in 39. Relative to each deal's original choice, after the change 13 plays turned from losses to wins and 5 from wins to losses. Subtracting the mean lead difference between the real opponent and the first-move-only swap gives −0.094 levels [−0.218, +0.019]. The cases were picked after the fact and replayed on fixed hidden cards; that changing the play changes the winner does not mean the public information at the time was enough to recognise how to change it.

## What level these data can answer

Here the history is reset each deal, which lets us judge the opponent's play patterns, how large the effect of a single response is, and which real-card opportunities the original model actually missed. To verify whether seeing the first three deals lets it win more, the same seat would need to be given the real or a mismatched public record of the first three deals, compared on independent deals and opponents.

In another history check the same day, four u16740 players played 60 self-play matches; from 3,399 positions, replacing the first few deals with ones of equal length gave a mean total variation of the play probabilities of 1.65% [1.54%, 1.75%], and the first choice changed in 62 plays. Deleting the first few deals gave 2.72% [2.53%, 2.91%], and the first choice changed in 99 plays. Both sides of the replaced record come from the same style of play, so that experiment measures sensitivity to the prefix.

## Sources and rechecks

- [Raw data and play-by-play replays](data/u16740-straight-leads-2026-12-03/replays.json.gz) is gzip-compressed JSON. It contains 160 starting points, 960 continuations, the first choices of the swapped-seat policy on 2,306 same-position plays, the play types of the 2,852 reverse plays, the step-by-step records of the original deals for the three examples, and the play-by-play data of history swaps in independent self-play. Self-play intervals are resampled by match; intervals against DanLM are resampled by deal number.
- It uses the slim weights from the [u16740 strength evaluation](greedy-fresh-u16740-2026-12-03.en.md), SHA-256 `23dfd01c85f49db1374a5646629fdcfe625660074eea5cd5cfe6727b7b7e1673`; repository version `216ccf1fb56e`, standard card set seed 2026111001, the first 1,000 deals. The original 2,000 games are in `.work/habit-reading-2026-12-03/u16740.jsonl`, and the replay and statistics scripts are in `.work/straight-lead-review-2026-12-03/`. The data package contains the SHA-256 of the game records and scripts.
