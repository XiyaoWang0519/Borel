[中文](decision-replay-review-2026-11-29.md) | **English**

# The three models' strongest checkpoints: reading deals, then testing with "change one move and replay" (2026-11-29)

The same day there is another, independent review, [checkpoint-game-review-2026-11-29.md](checkpoint-game-review-2026-11-29.en.md) (96 deals, three concrete decisions, opening style, "go out whenever possible"). The two do not depend on each other; the focus of this one is to take each impression from reading deals and test it by replay.

## In one sentence

Of the gaps between the three models and DanLM, what can be traced to single-step decisions and confirmed by replay is mainly **which card type to choose when leading in the second half of a deal**; a smaller part is the judgment of **whether to cover with ordinary cards or let go**. "Bombing less often and later than DanLM" is a very visible style difference, but changing to bomb the way DanLM does does not get better results, and conversely replacing its bombs with passes does not make it worse. The four intuitions from reading deals all failed on replay and are listed in Section 5. No class of decisions was found where we judge clearly better than DanLM.

## 1. What was done

**Models and cards.** The old mainline u195450, the previous-generation large model u35588 and the new recipe u7316, each with its own partner, against DanLM v1. The first 1,000 deals of the standard deal set (seed 2026111001, tribute proportion 0.5), each played once with seats swapped, 2,000 deals per model. Both sides play their own highest-scored move, with no search. The evaluation code is the Git `0fe5b3d` version.

**Records.** For every step (both sides), besides the hand and the move played, three more things are recorded: our model's probability for each way of playing; its value network's estimate of the position; and DanLM's score for each way of playing (how many levels it expects to win by at the end of this deal). DanLM's scores are read straight from its own interface, after checking that its highest-scored move is the card it actually played (all 555 steps agree). Recording changes no side's play: for the first 40 deals (80 games) of each model, the original evaluation program was also run again at the same time, and the rankings and step counts all agree.

| Model | Valid games | Per-game level difference vs DanLM over these 2,000 games | Win rate | Figure from the existing evaluation |
|---|---:|---:|---:|---:|
| Old mainline u195450 | 1,998 | −0.186 ± 0.052 | 46.0% | −0.131 (20,000 deals) |
| Previous-generation large model u35588 | 2,000 | −0.486 ± 0.051 | 39.2% | −0.476 (20,000 deals) |
| New recipe u7316 | 1,999 | −0.287 ± 0.051 | 45.1% | −0.276 (4,000 deals) |

3 games were voided because of small rule differences between the two sides (a known issue).

**Reading deals.** The deals were rendered as a trick-by-trick Chinese score record, with each step carrying the model's probabilities and DanLM's differing opinion. 15 deals were read in full (all three models are covered; some deals where both sides lost, some won, some picked at random), and about 90 single-step positions with context were read in addition.

**Replay.** Both sides are deterministic, so one step in the record can be replaced with another card play and the rest replayed as before: every step before the change is identical to the original game, and after the change both sides still play to the end in their own way. The difference in results is the actual value, on this deal, of "playing this step differently", using the real hidden cards and the real opponent. **A single game carries luck; but replaying every decision of a class and taking the average gives an unbiased estimate of what that kind of change is worth**, provided the class was not picked according to wins and losses. Three sets were run:

1. Main test. All of our decisions where "DanLM's first choice differs from ours and DanLM's own score gap is at least 0.10" are replaced with DanLM's first choice. 42,851 instances across the three models.
2. Targeted. Three classes changed by fixed rules without looking at DanLM's opinion (see Sections 4 and 5), 4,405 instances in total.
3. Mirror. The other way round: in DanLM's seat, one of its steps is replaced with our model's first choice (taking only those where our model gives DanLM's actual move a probability of at most 10%). Old mainline 12,019 instances, new recipe 10,536.

Each model also has 60 unchanged replays, all of which reproduce the original results. The error intervals come from 2,000 resamples that keep "all changes in the same deal together" (several decisions in the same game are not independent samples, and intervals computed without this would be too narrow). An asterisk (*) means the 95% interval excludes 0. No multiple-comparison correction was applied, so a result that only just crosses the line in a single model should be discounted.

## 2. Leading in the second half of a deal: all three models lose points here

The table below shows, after replacing one of our steps with DanLM's play, how many more levels our side wins on average in that game.

| Change | Three models combined | Old mainline | Previous-generation large model | New recipe | Approx. times per game |
|---|---:|---:|---:|---:|---:|
| **Leads after step 51** | **+0.107 [+0.061, +0.152]*** | +0.115* | +0.080* | +0.135* | 0.77 |
| Leads in the first 50 steps | +0.037 [−0.018, +0.093] | +0.038 | +0.060 | +0.009 | 1.15 |
| We pass → DanLM covers with ordinary cards | +0.097 [+0.013, +0.176]* | +0.063 | +0.100 | +0.123 | 0.51 |
| 　of which our own hand is ≤10 cards | +0.239 [+0.098, +0.383]* | +0.141 | +0.214 | +0.352* | 0.09 |
| When covering, ordinary cards swapped for another ordinary play | +0.039 [−0.018, +0.099] | +0.019 | +0.072 | +0.017 | 0.89 |
| We bomb → DanLM passes | +0.087 [+0.003, +0.178]* | +0.269* | +0.038 | +0.022 | 0.34 |
| We pass → DanLM bombs | −0.057 [−0.114, +0.001] | −0.093 | −0.009 | −0.082 | 1.85 |
| We play ordinary cards → DanLM bombs | −0.209 [−0.292, −0.122]* | −0.272* | −0.216* | −0.104 | 0.53 |
| Partner's play is the highest, we pass → DanLM covers or bombs | −0.113 [−0.206, −0.016]* | −0.248* | −0.034 | −0.065 | 0.30 |
| All changes | +0.003 [−0.035, +0.038] | −0.022 | +0.022 | +0.008 | 7.14 |

"Steps" are counted from the first play in the play phase, with a pass also counting as a step; step 51 is roughly the midpoint of a deal.

- **Leading in the second half is the one item that is common to the three models and significant in each.** There are about 0.77 such disagreements per game, and each change to DanLM's lead wins on average 0.11 more levels, about 0.08 levels per game in total. For first-half leads no difference can be seen.
- The dividing line is clear: by step count, steps 1–20, 21–35 and 36–50 give +0.05, +0.06 and 0.00 (none distinguishable from zero), while steps 51–65, 66–80 and 81 onward give +0.14*, +0.10* and +0.07*.
- The more DanLM itself disagrees, the more the change is worth: when its score gap is 0.1–0.2, 0.2–0.4, 0.4–0.8 and above 0.8, the gains are +0.06*, +0.12*, +0.14* and +0.39* respectively.
- **The problem is in choosing the card type, not the size.** Within the same card type, leading larger or smaller than we did makes no difference (+0.03, 0.00). It makes a difference only when DanLM switches card type: when its lead plays more cards +0.10*, fewer cards +0.17*. The specific directions: full house changed to only three of a kind +0.45*, full house changed to a single +0.26*, pair changed to a single +0.18*, single changed to three of a kind +0.18*, single changed to a pair +0.14*. Both directions occur, so it is not that "we should lead some card type more", but that we do not correctly see which card type in this position the opponents cannot beat and the partner can.
- It is not only when the model is unsure that it errs. When the model gives its own move 70% or more probability, the change is worth even more (+0.20*, +0.15*); below 40% only +0.05.
- It depends on the partner's and opponents' card counts: with the partner at 6–10 cards left +0.24*, with the partner already out +0.02; with the opponent with the fewest at 2 cards left +0.20*, at 3–5 cards +0.14*, at 1 card +0.03 (the model handles the 1-card-left case reasonably well).
- In the second half, where our lead used level cards, wild cards or jokers and DanLM's did not, the change is worth +0.14* (about 0.07 times per game). Regardless of half, where our lead broke up our own bomb and DanLM's did not, +0.43* (rare, about 0.02 times per game).

**Failing to cover when we should.** In positions where the opponent plays, we pass, and DanLM would cover with ordinary cards (not a bomb), the combined gain is +0.10*. It concentrates where our own hand is at most 10 cards (+0.24*), and where the largest card in the play DanLM would make is only A, K or lower (+0.19*, +0.15*); where covering needs jokers, level cards or wild cards, the change makes no difference (+0.01).

**Magnitude.** These two items together are about 0.13 levels per game. Single-step changes cannot simply be added, and should be read only as an order of magnitude: for the old mainline (−0.13 to −0.19) this is a large part of the gap, while for the previous-generation large model (−0.49) it is only a small part, and for the rest of its gap the "change one step" method found no concentrated location.

## 3. Bombs: the style differs a lot, but this is not where points are lost

Same cards, same seats, comparing the two sides' play (per team per game):

| | Old mainline | DanLM | Previous-generation large model | DanLM | New recipe | DanLM |
|---|---:|---:|---:|---:|---:|---:|
| 1st-finisher rate | 46.0% | 54.0% | 39.2% | 60.8% | 45.1% | 54.9% |
| Bombs played | 3.05 | 3.23 | 2.95 | 3.25 | 3.17 | 3.26 |
| Of bombs, played with ≥20 cards still in hand | 25% | 32% | 28% | 31% | 35% | 35% |
| Of bombs, played when an opponent had ≤5 cards left | 38% | 25% | 37% | 25% | 28% | 27% |
| Natural bombs unused in hand at the end | 0.096 | 0.058 | 0.163 | 0.044 | 0.098 | 0.056 |
| Going out with a bomb | 0.301 | 0.286 | 0.262 | 0.393 | 0.219 | 0.326 |
| Share of singles among leads | 43.4% | 40.1% | 48.4% | 38.8% | 44.0% | 39.9% |
| Cards per lead | 2.61 | 2.80 | 2.49 | 2.84 | 2.61 | 2.80 |
| Straights played | 0.83 | 1.11 | 0.72 | 1.11 | 0.73 | 1.08 |
| Share of wild cards used in straight flushes | 5% | 13% | 5% | 13% | 7% | 14% |
| Big joker played as a single with ≥20 cards still in hand | 37% | 22% | 36% | 24% | 37% | 21% |

- The old mainline and the previous-generation large model keep bombs for later defense, while DanLM uses bombs earlier to seize the lead. The new recipe's bomb timing is already the same as DanLM's.
- In DanLM's scores, "we pass, it would bomb" is the largest class of disagreement between it and us (2.9 times per game for the old mainline). In reading deals these positions also looked the most glaring (the opponent about to go out, a bomb in hand, yet a pass). **But the replay result is: changing our pass to DanLM's bomb made none of the three models better** (combined −0.06, interval [−0.114, +0.001]); with 20 or more cards still in hand it is clearly worse (−0.12*). Changing ordinary cards to DanLM's bomb is worse (−0.21*).
- Conversely, only the old mainline has one real flaw: where it bombs and DanLM would pass, changing to a pass is worth +0.27*. Broken down, it concentrates in **bombing the opponent while the opponent still has 11 or more cards** (+0.49 ± 0.12) and **bombing the opponent's bomb** (+0.46 ± 0.13; these two ± are standard errors not grouped by deal). The previous-generation large model and the new recipe do not have this problem.
- When the partner's play is the highest, DanLM is keener to cover or bomb the partner's play (it bombs the partner two to five times as often as we do). Changing as it does makes us worse (−0.11*).
- The differences in straights, straight flushes and wild cards show no cost in replay: where we lead a single and DanLM wants to lead a straight, the change gives −0.08 [−0.28, +0.14] (358 instances, indistinguishable); where DanLM wants a straight flush and we did not play one, the change gives −0.10 to +0.07 (all indistinguishable); where DanLM's play used a wild card and ours did not, the change is actually worse (−0.11* when following the opponent).

**Correction (the evening of 2026-11-29).** The conclusions above about straight flushes and wild cards missed one kind of play. Our candidate plays do not allow "using a wild card to stand in for a natural card already in hand" (for example, to keep a four-of-a-kind 4 bomb, using a wild card in place of the diamond 4 in hand to make a straight flush), while DanLM can play this way. In these records, DanLM's wild-card straight flushes number about 250 per 2,000 games, of which 36–37 (about 15%) are not among our candidates; counting by "the wild card stands in for a card that is in hand", it is 40–42 (about 17%). In the main test, 621 changes could not be replayed because "this play is not among our candidates" (straights 191, straight flushes 175, bombs 95, three consecutive pairs 64, etc.); they were simply skipped at the time without checking what they were. So the statement above that "the change is indistinguishable" holds only for plays that exist among our candidates, and what the forbidden class is worth was not measured. This problem was found by the user checking the hands; the fix of the candidate plays is being handled by a separate piece of work.

## 4. Seen on only one model

- **New recipe: full house taking away a pair of level cards.** With smaller spare pairs clearly in hand, it plays a pair of level cards (the largest pair apart from jokers) as "the pair that goes with" the triple. Over 2,000 games the new recipe does this 93 times, the old mainline 11 times and the previous-generation large model 9 times. Replaying with the paired pair replaced by the smallest spare pair: the three models combined +0.24 [+0.018, +0.473]* (113 instances), the new recipe alone +0.20 [−0.034, +0.462] (93 instances). The frequency is low (under 0.05 times per game) and the effect on the total is about 0.01 levels per game, but it is a habit newly appearing in this round of training. The cause was not investigated.
- **Old mainline: bombing the opponent's bomb while the opponent still has many cards.** See Section 3. About 0.1 times per game, about 0.46 levels each time.
- **Previous-generation large model:** leads singles the most (48%), leaves the most bombs unused (0.16 per game, against DanLM's 0.04 on the same cards), and has the lowest 1st-finisher rate. These are descriptions and were not separately tested by replay.

## 5. Things taken as flaws when reading deals but not confirmed by replay

| Intuition from reading deals | Test method | Result |
|---|---|---|
| The opponent is about to go out yet we do not bomb; we should bomb more | Main test: pass changed to DanLM's bomb | −0.06 (not better), −0.12* with many cards in hand |
| When the partner has only 1 card left we should lead the smallest single to let him go out | Targeted: whenever the partner has 1 card left and our lead is not the smallest single, change all of them to the smallest single (1,301 instances) | **−0.81 [−0.95, −0.66]***, clearly worse; when the next opponent also has only 1 card left −1.33*. Done the same way with the partner at 2 cards, −0.76* |
| The big joker is played too early | Targeted: whenever we use the big joker to cover an opponent's single with ≥20 cards in hand, change all of them to a pass (1,955 instances) | −0.10 [−0.20, +0.003], not better |
| Playing few straights (a third fewer than DanLM) is a weakness | In the main test, those where we lead a single and DanLM wants to lead a straight (358 instances) | −0.08 [−0.28, +0.14], indistinguishable |

The first two were the impressions I was most sure of after reading a dozen or so deals, and as a result one did not hold and the other had the direction completely reversed. DanLM itself, with the partner at 1 card left, leads the smallest single only 12–15% of the time (we do 14–18%). So any statement in this report without a replay number should be read as description only.

## 6. Mirror test: replacing DanLM's play with ours at DanLM's seat

The previous sections all "replace our seat's play with DanLM's". This section goes the other way: at DanLM's seat, one of its steps is replaced with the card our model most wants to play (taking only decisions where our model gives DanLM's actual move a probability of at most 10%, that is, where we strongly disagree with it), after which DanLM plays as usual. The table below is the change in **DanLM's side's** score, and a negative number means DanLM's original play was better. Only the old mainline and the new recipe were run, 22,555 instances in total; each model's 60 unchanged replays reproduce the original results.

| Replace this DanLM step with our first choice | Combined | Old mainline | New recipe | Instances |
|---|---:|---:|---:|---:|
| All | −0.079 [−0.123, −0.038]* | −0.096* | −0.060 | 22,555 |
| Leads in the first 50 steps | −0.092 [−0.159, −0.025]* | −0.096* | −0.085 | 4,654 |
| Leads after step 51 | −0.018 [−0.079, +0.039] | −0.021 | −0.014 | 2,670 |
| DanLM bombs → we would pass | +0.025 [−0.058, +0.105] | −0.016 | +0.098 | 2,529 |
| DanLM bombs → we would play ordinary cards | −0.044 [−0.187, +0.098] | −0.041 | −0.047 | 802 |
| DanLM passes → we would bomb | −0.063 [−0.168, +0.039] | −0.004 | −0.096 | 1,828 |
| DanLM passes → we would cover with ordinary cards | −0.142 [−0.233, −0.048]* | −0.173* | −0.098 | 1,881 |
| DanLM plays ordinary cards → we would pass | +0.016 [−0.084, +0.121] | +0.015 | +0.017 | 1,510 |
| When covering, ordinary cards swapped for another play of ours | −0.180 [−0.250, −0.112]* | −0.202* | −0.156* | 4,263 |
| Partner's play is the highest, DanLM covers or bombs → we would pass | +0.024 [−0.102, +0.152] | −0.128 | +0.156 | 860 |
| Partner's play is the highest, DanLM passes → we would cover | −0.113 [−0.279, +0.050] | −0.039 | −0.200 | 424 |

- **Whether to bomb really is neutral.** Where DanLM bombs and we would pass, replacing its bomb with a pass makes DanLM neither worse nor better (+0.02). Together with Section 3 (replacing our pass with its bomb does not make us better), both directions say this is style, not anyone's skill.
- **Whether to cover with ordinary cards or let go, DanLM judges better.** Where it passes and we would cover, replacing with our cover makes it worse (−0.14*); in Section 2, where we pass and it would cover, replacing with its cover makes us better (+0.10*). Both directions point the same way. Which ordinary play to use when covering is also chosen better by it (−0.18*).
- **Leads.** At its seat, replacing first-half leads with ours makes it worse (−0.09*); for second-half ones the change is indistinguishable. At our seat it is the other way round: replacing second-half leads with its is better, and first-half ones are indistinguishable. Not one of the two tests shows our way of leading to be better. The reason the first and second halves do not line up was not investigated; one possibility is that after a lead the same side has to keep playing, so each side's way of leading is matched to its own later play.
- **No class of decisions was found where we judge clearly better than DanLM.** Not one item in the table has its interval entirely above 0. The closest is the new recipe's "DanLM covers or bombs the partner's play, we would pass" (+0.16 [−0.04, +0.35]), whose interval still contains 0.

## 7. A few example deals

The examples only show what such positions look like. A single example's replay result carries the luck of that deal's hidden cards, and conclusions rest on the average over the whole class.

**Wrong card type led in the second half (new recipe, deal 41, our seats 0 and 2, playing level 3, original game −3).** Seat 2 holds 17 cards: the small joker, one level card, K, J, 10·10·10, 9999, 88, 77, 66. Opponent seat 1 has only 4 cards left. It breaks up the three consecutive pairs 66-77-88 and first leads a pair of 7s (probability 28%, second choice single J 20%), later leads a pair of 8s, and finally, with 9 cards left, leads a single K, while seat 1 now has only two cards (the small joker and a 9) and takes it with the small joker. In these three steps DanLM would play three consecutive pairs 667788, full house 10·10·10+66, full house 10·10·10+66. Changing only the first step, this game goes +1; changing only the third step, also +1.

**Wrong card type led in the second half (old mainline, deal 136, our seats 1 and 3, playing level 3, original game −3).** The value network thinks our side is ahead (+1.2). Seat 1 has 11 cards left: one level card, KK, 999, 88, 222, and opponent seat 2 has 6 cards left (big joker, AA, QQ, 9). Seat 1 leads a pair of 8s (73%), and seat 2 follows by going out with QQ and AA, then finishes 1st. DanLM would lead the full house 222+88, which the opponent cannot beat without a triple. Changing only this step, this game goes +2. On the same deal, the new recipe won 3 levels from both seats.

**Failing to cover when we should (new recipe, deal 962, original game −3).** 8 cards in hand: four level cards, 9, 10·10, 66. The opponent plays the full house KKK+55, and it passes (68%), unwilling to break up its four level cards. DanLM covers with three 9s taking 66. Changing only this step, this game goes +3.

**Old mainline bombing the opponent's bomb (deal 801, step 13, original game −3).** 24 cards still in hand; the opponent has just bombed with 2222, and it bombs back with 4444 (57%, pass 41%). Changed to a pass, this game goes +1.

**New recipe taking away a pair of level cards (deal 792, step 14).** 24 cards in hand with three spare pairs 33, 77, JJ; it leads the full house 888 with a pair of level cards 5 (22%, taking 33 is 16%). Changing it in this game leaves the result unchanged; the 113 instances of this kind average +0.24.

**Looks wrong but is not (previous-generation large model, deal 532, step 65).** 10 cards in hand, with a five-of-a-kind 4 bomb, the next opponent has only 1 card left and the partner has 2; the opponent has just covered with a bomb, and it chooses to pass at 100%. DanLM thinks it should bomb (score gap 0.90). Replayed with the bomb, the result is unchanged (−2).

## 8. Limitations

- A replay changes only one step, after which the original model continues playing. It measures "what is it worth for the current model to play a different card at this step", not "what is it worth to learn DanLM's whole way of playing". That bombing more like DanLM brings no benefit may be because our model cannot use the lead after bombing, which was not separated out.
- The main test looks only at disagreements where DanLM's score gap is at least 0.10. Smaller disagreements, and places where both sides choose the same but both are bad, are out of scope.
- There is only one opponent, DanLM v1. Each model has 2,000 games, and the three models use the same batch of deals, so they cannot be taken as three independent repeats.
- The breakdown tables have many items, with no multiple-comparison correction. Those where the three models agree in direction and the combined interval is far from 0 (second-half leads, changing ordinary cards to a bomb being worse, giving the partner a lead being worse) are of high credibility; those that only just cross the line in a single model are of low credibility.
- Only 15 deals were read in full; they were used to find leads and do not constitute evidence.
- The value network's position estimates were learned in self-play and are not necessarily accurate against DanLM; the report treats them only as a reference.

## 9. Raw materials

Local directory `.work/game-reading-2026-11-29/`, all on local CPU.

- Records: `{old-u195450,large-u35588,new-u7316}.jsonl` (one line per game, containing starting hands, tribute cards and both sides' views at every step). Script `record.py`.
- Reading deals: `show.py` (whole-deal score record), `decisions.py` (picking single-step positions by condition), `render.py`.
- Replay: `replay.py`, `make_jobs.py`, `replay-<model>.json` (main test); `make_custom.py`, `replay-custom.json` (targeted); `replay_rev.py`, `make_jobs_rev.py`, `replay-rev-<model>.json` (mirror).
- Statistics: `headline.py`, `summary.py` (the numbers of Section 2 of this report are fixed in `summary.json`), `latelead.py`, `lead_detail.py`, `bombs.py`, `style.py`, `playtypes.py`, `kicker.py`, `analyze_rev.py`.
- First 16 hex digits of the weight-file SHA-256: old mainline `e4a3c989e01ca3f8`, previous-generation large model (slim copy) `82d3291c5a942f09`, new recipe (slim copy) `aacc8a86158ac2e0`, DanLM v1 `5341d7316bac1ead`.
- Before the mirror test began, the evaluation code in the repository was changed by another piece of work (not yet committed). The mirror test used the committed source saved in `src-0fe5b3d/` and the engine of the time, the same version as the earlier sets.
