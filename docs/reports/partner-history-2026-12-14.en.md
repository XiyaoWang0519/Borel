[中文](partner-history-2026-12-14.md) | **English**

# Does Replacing the Partner's Previous Deal Record Change How This Deal Is Played?

**Both lines occasionally change their minds. There is no evidence that either has become a steady winner by recognizing its partner.** Keep the per-round summary (每局摘要) and let the two lines keep training. Judging whether a model reads people requires whole matches; Botzone restarts every deal, so it cannot answer this question.

## The Same Lemma, an Early Bomb and a Late Bomb Six Levels Apart

Playing 3, the player before it leads three 8s, the player after it has one card left, and Lemma holds four 9s. The cards of the second deal and the memory of the other three players are identical; only the first deal that Lemma sees is swapped.

- Seeing the true record, it passed first. After the previous player then led three Aces, it bombed with the four 9s. The previous player covered with four Js, but in the end its side finished one after the other and won 3 levels.
- Seeing a record played by a different partner, it bombed immediately, then led a single 3, and in the end the opponents finished 1st and 2nd and it lost 3 levels.

A counterexample is in the same batch of deals. Playing 5, Lemma has 33, 66 and AAA left and is on lead. With the true record it first played AAA with 33, and lost 3 levels at the end. With the swapped record it first played a pair of 3s and won 1 level. These two hands show that an old record can change the choice of play, but they cannot establish that it understood its partner. The examples are rows 413 and 833 of Lemma in the [per-deal data](data/partner-history-2026-12-14.json.gz), counting from 0.

## Separating "a Different History" from "a Different Person"

The home player always sits in seat 0, using Lemma u33232 and Theorem u36456 respectively. The partner alternates between Sketch u2232 and u36000, and both opponents use u36000. The first deal is played to the end before the second deal starts. Each line has 512 deal seeds, each with two partners, giving 1,024 comparable second deals. In the first deal, the late Sketch finished earlier than the early version: on average 0.21 places earlier [0.10, 0.31] when paired with Lemma, and 0.25 places earlier [0.14, 0.36] when paired with Theorem.

Only the previous-deal record seen by the home player is changed. The substitute record comes from a different deal in which the four players finished in the same order; the one whose event count is closest is preferred. When the record is emptied, only the previous deal is emptied; this deal's hand, tribute and return tribute, and the situation are all kept. At every move where there is a choice, the four inputs are recomputed on the true position. As soon as the first choice changes, the four players play the deal out from the first divergence. Later divergences also change the result.

| What the true record is replaced with | Lemma changed choices / 18,305 | Theorem changed choices / 18,266 | Lemma level difference, true record | Theorem level difference, true record |
|---|---:|---:|---:|---:|
| A record from a different partner | 95 | 90 | +0.017 [−0.014, +0.048] | −0.019 [−0.051, +0.009] |
| Another deal played by the same partner | 105 | 84 | +0.003 [−0.029, +0.037] | −0.023 [−0.053, +0.004] |
| Empty record | 100 | 73 | −0.006 [−0.038, +0.027] | −0.006 [−0.027, +0.016] |

The level difference is the true record minus the substitute record, computed on the second deal. After swapping in another partner's record, the two lines changed 185 choices in total, of which 93 switched between playing and passing. Swapping in another record from the same partner also changed 189 choices. Comparing the two kinds of substitution directly, the net level difference per deal, same partner minus different partner, is +0.014 [−0.026, +0.054] for Lemma and +0.005 [−0.031, +0.038] for Theorem.

## Rechecking a Good-Looking Result on New Deals

After the first batch of deals was computed, only positions where both kinds of substitute record had the same length as the true record were picked; for Theorem, the same-partner record looked able to win 0.050 more levels [+0.007, +0.103]. Of 298 deals, only 10 changed the level count, 8 better and 2 worse. This is a subset chosen after seeing the data, and is not enough to change the training direction.

Before seeing the next batch of results, Theorem was fixed, and both records were required to be the same length as the true record with the same finishing order. Another 1,024 fresh seeds were issued, starting from 357113, each paired with each of the two partners. Reusing the first batch's record library, 671 of the 2,048 starts found two qualifying records, coming from 547 seeds. The other 1,377 starts were left without results.

**The original advantage did not reproduce.** The same-partner record played better than the different-partner record in 9 deals and worse in 10, with 652 deals at the same level count. The mean was −0.006 levels [−0.032, +0.018]. Comparing the true record directly against the different-partner record, 12 deals were better and 12 worse, with a mean of −0.001 levels [−0.035, +0.031]. This test can still accommodate a small gain, so it cannot be used to infer the final ceiling of either line.

## Scope of the Checks

The two partners were grouped by the same deal seed and resampled 10,000 times for a 95% interval, with random seed 20261214. The first batch of deals started from 2026121601. By rule, move by move, the first batch's 2,048 deals and another 536 replayed deals were rechecked; 515 of the latter diverged, and 21 were used to check the original-path replay. On the new deals, 11,505 choices and 166 branches across 671 deals were rechecked, 11 of the branches being used to check the original-path replay. A single record was used as a substitute at most 14 times in the first batch and at most 17 times in the new deals. The intervals cover only this fixed set of records and the current checkpoints; they do not account for differences from changing the record library or retraining.

Only the effect of one finished deal on the next deal was measured. Replacing the whole record also changed the cards the home player and the two opponents had played. Both partners are Sketch, so they cannot represent a human, long-term familiarity, or a partner who changes only the style of play while staying equally strong.

December 14, 2026, Toronto. Full house play, fixed tribute and return-tribute rules, no weight updates. The raw records and the recomputation tools are on this machine in `.work/borel-review-2026-12-13/history/`: `partners.py`, `verify.py` and `analyze.py` for the first batch, and `holdout.py` and `holdout_check.py` for the recheck. The data contain the weight and source digests, the substitution mapping, divergence step numbers and branch results.
