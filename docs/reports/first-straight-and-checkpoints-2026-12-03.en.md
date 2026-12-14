[中文](first-straight-and-checkpoints-2026-12-03.md) | **English**

# The first straight, the first play, and how the old main line plays the same hand

Toronto, December 3, 2026. [The previous review](u16740-straight-leads-2026-12-03.en.md) found instances where the opponent's first move can change whether a lead is good or bad. This time we return to the original 1,000 duplicate deals, restrict "the first straight" to the first ordinary straight played in a deal, and let the old main line and different archives of the new line each choose a play once in the same position. All intervals are 95% intervals from resampling 5,000 times grouped by deal number.

## The first straight and later straights

Looking only at the 2,306 positions with a choice where DanLM actually responded to an opponent's ordinary straight, we then let u16740 take the same hand and see the same history of this deal. The two rule interfaces agreed on "whether a bomb can be played at this moment" in all 2,306 plays. The table below counts only opportunities with a legal bomb; bombs include straight flushes. One straight may be answered by two players in turn; once someone plays another ordinary straight, the latter counts as a later straight.

| Situation | Responses | DanLM bombs | u16740 bombs | Difference, percentage points |
|---|---:|---:|---:|---:|
| The first ordinary straight of the deal is still on the table | 886 | 12.87% | 11.85% | +1.02 [-1.36, +3.41] |
| Of which the first move right after the lead | 619 | 11.15% | 9.69% | +1.45 [-1.14, +4.08] |
| Ordinary straights played later in the deal | 1,299 | 23.33% | 16.24% | +7.08 [+4.69, +9.52] |

If beating with a larger ordinary straight also counts as "playing", then among the 886 plays facing the first straight, DanLM beat it 54.97% of the time and u16740 57.56%, a difference of -2.60 percentage points [-5.60, +0.45]. The extra bombing that could be measured is concentrated in later straights. The situations when the first straight and later straights appear are different; the effect of changing only "which straight it is" under the same situation was not estimated here, and neither was how much more would be won by adopting the rule of thumb.

## The first play of the deal

Take, for each deal, the one seating arrangement in which DanLM holds the opening lead, 1,000 plays in all. Keep the actual tribute and return-tribute results and everyone's hands, take DanLM's actual choice, and let u16740 choose normally from the same position. Only the first play of the deal is compared.

| Lead type | DanLM | u16740 | DanLM minus u16740, percentage points |
|---|---:|---:|---:|
| Single | 33.3% | 28.5% | +4.8 [+1.6, +8.1] |
| Pair | 5.9% | 4.2% | +1.7 [-0.1, +3.4] |
| Single or pair | 39.2% | 32.7% | +6.5 [+3.1, +9.9] |
| At least five cards at once | 60.4% | 67.3% | -6.9 [-10.2, -3.5] |

Checked back by the opening background. Among the 492 deals without tribute, the proportions of the two models opening with a single or pair are 35.6% and 37.0%, a difference of -1.4 percentage points [-6.3, +3.5]. Single tribute, 319 deals, is 41.1% versus 25.7%; double tribute, 116 deals, is 44.8% versus 30.2%; tribute refusal, 73 deals, is 46.6% versus 38.4%. The tribute background varies together with the deal conditions. The observed opening tendency cannot be directly interpreted as probing intent or as human-level skill.

## Replaying three examples with the new and old models

Let each archive choose only the disputed move, after which u16740 and DanLM play to the end with their own original play. The figure in parentheses is our final level difference on this actual hidden-card layout. The old main line chooses by the candidate plays used in its training. For all three deals, all the old version's candidates can be mapped onto the current evaluation interface.

| Archive | Deal 493, step 59 | Deal 602, step 51 | Deal 416, step 52 |
|---|---|---|---|
| New line u2232 | Wild-card-completed AA2233 (-1) | 556677 (-1) | Single 5 (+1) |
| New line u4588, u5208, u5332, u8809, u16740 | Wild-card-completed AA2233 (-1) | 556677 (-1) | 333444 (+2) |
| Old line u195450 | A2345 (+3) | 556677 (-1) | 333444 (+2) |
| Old line u234993 | A2345 (+3) | 556677 (-1) | 23456 (+3) |

In deal 493, both old-line archives break one real 5 out of the four 5s, keeping the heart level card. The A2345 taken from the new line's alternatives in the previous review uses the wild card to fill the 5 and keeps the four 5s; both plays are +3 when played out. Restricting u16740 to the old version's candidates, it still plays three consecutive pairs; giving u195450 the new version's candidates, it still plays the straight, changing to use the wild card to keep the bomb. The difference in card type in this play persists after the candidates are unified.

The scope was then extended to all 160 plays of the last time (136 deals). With u195450 choosing this move in place of u16740, the final level difference improved in 24 plays, fell in 8 and was unchanged in 128; 4 plays went from loss to win and 1 from win to loss. The mean per selected opportunity is +0.150 levels [+0.019, +0.291]. Among the 160 plays, the old main line's training candidates could all be mapped. The sample specially picks positions where the new model leads in the second half of the deal and straights and other card types rank high, so it cannot be used to estimate the two lines' general error rate or their converged performance. For whole-deal strength, see the [4,000-deal head-to-head](h2h-u16740-u195450-2026-12-03.en.md).

## Verification materials

[The raw choices, per-play scores, the resampled-by-deal results and file checksums](data/first-straight-and-checkpoints-2026-12-03/choices.json.gz). The local scripts are in `.work/first-straight-check-2026-12-03/` and read the raw game records of the same-day review. Standard deal set seed 2026111001, repository version `216ccf1fb56e`, frozen weights, local CPU inference. The opponent's actual plays, whether a legal bomb was in hand, the tribute background and the identity of each archive are all saved in the data; all policies in play other than the changed play are kept as originally set.
