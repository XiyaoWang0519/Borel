[中文](endgame-coverage-2026-11-30.md) | **English**

# When the hidden cards are determined, and what exact endgame search is worth (2026-11-30)

Sections 1 and 2 are read-only statistics; section 5 looks into why the old checkpoints lose points under today's rules; section 3 writes an exact solver that handles only "two players left" and compares it against the actual play on the same deals; section 4 plugs the solver into the player (exact solving when two players are left, sampled solving when three are left) and replays the same deals against DanLM. No training was done. The starting point was the owner's idea: once play reaches the point where the hidden cards are determined (or nearly determined), switch from the model to exact search. This page first answers two prerequisite questions: how many such situations are there, and is the late-game point loss already measured located in these situations.

## In one sentence

Situations where the hidden cards are fully determined are almost only the "two players left" kind, making up 3.7% of our plays that have a choice (about 1.25 per deal); in these situations, swapping our lead for DanLM's did not improve things. About ninety percent of the already-measured late-game lead point loss (about 0.083 levels per deal) happens while all four players still hold cards, when the number of possible distributions of the hidden cards is over 1,000, and mostly over 10 million.

Both our model and DanLM turn winnable positions into losses when two players are left, at a similar rate: among plays that have a choice and are winnable, ours is 3.0% and DanLM's is 3.2%. Replacing our seats with exact solving wins 0.021 more levels per deal [0.017, 0.024] (section 3).

Plugging both the two-player and three-player search into the player and replaying the same 1,000 deals against DanLM: the three models together win 0.043 more levels per deal [0.035, 0.052]; on the new recipe u7316 the two-player part is +0.019, and the three-player part adds another +0.027 (section 4). The three-player search currently covers only about thirty percent of three-player situations.

## Method

- **Games.** The three checkpoints recorded on November 29 (old main line u195450, widened version u35588, new recipe u7316), each playing 2,000 legs against DanLM on the same 1,000 deals, 5,997 valid legs in total. For sources and evaluation settings see [Reading the games plus single-step replay](decision-replay-review-2026-11-29.en.md).
- **What is counted.** For each of our plays with two or more legal options (204,939 in total, about 34 per leg), standing in the position of the player who plays: the cards not yet seen (not in one's own hand and not played) are a known pile, and how many cards each of the other three players holds is also public. We count how many different ways this pile can be dealt out by the players' card counts. Identical cards in the two decks are not counted twice.
- **Matching the replay results.** The main test of that report replaces one step of ours with DanLM's play and replays (42,851 times). Here each replay is grouped by the number of distributions at that time and the number of players still holding cards. Intervals resample "the same model's same deal" as a group 2,000 times.
- **Self-check.** The counting formula agrees with exhaustive enumeration on 200 random small examples. Adding the groups back up, late-game leads total 4,649 with a mean of +0.107 levels, the same as the original report.

## Results

### 1. How many such situations are there

| Possible distributions of the hidden cards | Share of our plays with a choice | About how many per deal |
|---|---:|---:|
| 1 (fully determined) | 3.7% | 1.25 |
| At most 10 | 6.0% | 2.0 |
| At most 100 | 8.7% | 3.0 |
| At most 1,000 | 11.5% | 3.9 |
| At most 100,000 | 17.2% | 5.9 |
| At most 10 million | 22.6% | 7.7 |
| Over 10 million | 77.4% | 26.4 |

The numbers of the three models are nearly identical (fully determined 3.5% to 3.9%, at most 1,000 11.1% to 11.8%).

- **Fully determined happens almost only when two players are left.** Of the 7,516 fully determined cases, 7,506 are two-players-left; only 10 are fully determined with three players left; with all four players present there is none.
- **The two-players-left stage occurs in 52% to 53% of legs.** By then the 1st and 2nd finishers are settled, and the contest is for 3rd versus last, exactly a difference of 1 level. Our hand has a median of 7 cards and the opponent's 5; in ninety percent of cases the two together hold at most 26 cards.
- **Situations with at most 1,000 distributions**: more than half have three players left (13,252), next are two players left (7,506), and with all four players present there are 2,912. The median of cards left on the whole table is 17, ninety percent at most 28; the median step at which they occur is step 78.

By step, the proportion with at most 1,000 distributions:

| Step | Our plays with a choice | At most 1,000 distributions | Fully determined |
|---|---:|---:|---:|
| Steps 1–50 | 134,249 | 0.2% | 0.0% |
| Steps 51–65 | 33,261 | 10.5% | 2.3% |
| Steps 66–80 | 24,300 | 40.9% | 11.9% |
| Step 81 onward | 13,129 | 76.1% | 29.2% |

### 2. Is the already-measured point loss in these situations

For leads from step 51 onward, how many levels we win on average after swapping to DanLM's lead (three models combined):

| Group | Count | About how many per deal | Extra levels won per occurrence | Converted per deal |
|---|---:|---:|---:|---:|
| All | 4,649 | 0.775 | +0.107 | 0.083 |
| 1 distribution (fully determined) | 577 | 0.096 | −0.009 [−0.041, +0.025] | −0.001 |
| 2–10 distributions | 449 | 0.075 | −0.033 [−0.081, +0.009] | −0.003 |
| 11–100 distributions | 474 | 0.079 | +0.080 [−0.019, +0.188] | 0.006 |
| 101–1,000 distributions | 428 | 0.071 | +0.152 [+0.033, +0.274] | 0.011 |
| 1,001–100,000 distributions | 667 | 0.111 | +0.139 [+0.028, +0.245] | 0.016 |
| 100,000–10 million distributions | 575 | 0.096 | +0.132 [+0.002, +0.272] | 0.013 |
| Over 10 million distributions | 1,479 | 0.247 | +0.166 [+0.074, +0.266] | 0.041 |
| 2 players left | 577 | 0.096 | −0.009 [−0.041, +0.025] | −0.001 |
| 3 players left | 1,648 | 0.275 | +0.035 [+0.000, +0.068] | 0.010 |
| 4 players left | 2,424 | 0.404 | +0.184 [+0.104, +0.259] | 0.074 |

- **The point loss is concentrated when all four players still hold cards**: about 0.074 levels of the 0.083 levels per deal. The parts with at most 1,000 distributions total about 0.014 levels, and the parts above 1,000 about 0.069 levels.
- **When the hidden cards are determined or nearly determined (at most 10 distributions), our leads are no worse than DanLM's**: the point estimates of both groups are slightly below zero, with intervals containing zero.
- By cards left on the whole table: over 40 cards +0.175 [+0.079, +0.280], 31–40 cards +0.078 [−0.023, +0.186], 21–30 cards +0.131 [+0.048, +0.212], at most 20 cards +0.053 [+0.005, +0.103].

Splitting all changes of the main test (not just leads) the same way: the 4,042 cases with at most 1,000 distributions average +0.024 [−0.008, +0.056], the 38,809 cases above 1,000 are +0.001 [−0.038, +0.041]; the 1,082 cases with two players left are −0.017 [−0.050, +0.016].

### 3. With two players left, compared with exact solving

With two players left, both sides' cards are open, and the only thing contested is who goes out first (3rd finisher, 1 level). The solver tries all legal plays of both sides to the end, and answers one question: can we go out first no matter how the opponent responds. The rules are today's rules (a wild card played as a single or a pair may be declared small), and the plays are all legal plays.

Of the 5,997 legs, 3,171 reached the two-players-left stage; 3,041 of them were solved within the limited search budget (2 million positions per leg), and 130 legs (4.1%, all large-hand legs where the two sides together hold twenty-odd cards or more) were not solved and are not counted in the numbers below.

| | Old main line u195450 | Widened u35588 | New recipe u7316 | Total |
|---|---:|---:|---:|---:|
| Legs solved | 990 | 1,017 | 1,034 | 3,041 |
| We could force a win on entering this stage | 54.7% | 55.8% | 49.8% | 53.4% |
| We actually got 3rd finisher | 54.1% | 54.5% | 48.8% | 52.4% |
| Ours: winnable plays with a choice | 1,680 | 1,668 | 1,459 | 4,807 |
| 　of which played into a forced loss | 45 (2.7%) | 50 (3.0%) | 50 (3.4%) | 145 (3.0%) |
| DanLM: winnable plays with a choice | 1,165 | 1,068 | 1,347 | 3,580 |
| 　of which played into a forced loss | 39 (3.3%) | 37 (3.5%) | 40 (3.0%) | 116 (3.2%) |
| Legs recoverable by replacing our seats with exact solving | 35 | 46 | 44 | 125 |
| 　converted to level difference per leg | +0.018 [0.012, 0.024] | +0.023 [0.017, 0.030] | +0.022 [0.016, 0.029] | +0.021 [0.017, 0.024] |
| Legs recoverable by replacing DanLM's seats with exact solving | 33 | 29 | 34 | 96 |
| 　converted to level difference per leg | 0.017 | 0.015 | 0.017 | 0.016 [0.013, 0.019] |

- **How "recoverable legs" are counted.** We actually lost the 3rd-finisher contest, and at least once on our turn the position was a forced win. Forced win means winning however the opponent plays, so these legs would certainly be won back with exact solving, exactly 1 level per leg, with no replay needed. The per-leg level difference is averaged over all 5,997 legs, and the interval is resampled over deals 5,000 times.
- **Our error rate in this stage is similar to DanLM's.** DanLM also turns winnable two-player endgames into losses, so "as good as DanLM" does not mean playing optimally.
- **Size.** 0.021 levels per leg is about one sixth of the old main line's gap to DanLM (0.131) and about one thirteenth of the new recipe's gap (0.276). If the 130 unsolved legs were counted too, this number could only grow, by at most another 0.022 (assuming all 130 legs are recoverable, which they will not be).
- **Mistakes come mostly when many cards are left.** Of the 145 mistakes, 42 were with 12 or more cards left in our own hand, 73 with 7 to 11 cards, and 30 with 6 cards or fewer.
- **How long solving takes.** It uses Python plus the engine interface, with no optimization. Half the legs need to search only a dozen or so positions, 99% of legs are solved within 10 seconds, and the slowest takes 21 seconds; another 4.1% exceeded the limited search budget.

Two example deals (both old main line, our turn to lead):

- **Deal 390, level 9.** Our hand ♥2 ♣2 ♥7 ♣7 ♦7 ♣8, DanLM has only ♠K ♣K left. We led the triple 7s, leaving a pair of 2s and an 8, and whichever we lead first gets taken by a K that then goes out. The forced-win play is the full house (777 with 22), which DanLM cannot take, and then lead the 8 to go out.
- **Deal 16, level 4.** Our hand ♦4 (level card) ♣5 ♣5, DanLM ♥2 ♥9 ♣9 ♣9 ♦9 ♠K. We first led the level card ♦4, which was blown up by the four 9s, and the pair of 5s never got a chance to be played. The forced-win play is to lead the pair of 5s first: whether DanLM covers with a pair of 9s or bombs with four 9s, the single it leads afterward is taken by the ♦4 and we go out.

**Self-check.** For the 1,406 positions where the two sides together hold at most 9 cards, a separate exhaustive recomputation without any optimization agrees in all cases. Following the actual play and looking at the verdict before and after each step, no impossible changes such as "on the opponent's turn to play, we switch from forced win to forced loss" occurred (0 times). In 39 legs, a play near this stage has a non-unique declaration (a straight with a wild card and the like), and the first reading under which "every later step is still legal" was used.

**Comparison with the old rules (for reference only).** These deals were played under the rules before November 29 (a wild card played as a single could only be the level card; the owner confirmed on November 30 that this rule was wrong and it has been retired). Re-solving under the old rules leaves the numbers almost unchanged: 145 mistakes of ours, 125 recoverable legs, +0.021 levels per leg. So the conclusion above does not depend on "declaring the wild card small".

### 4. Plugged into the player, replayed against DanLM

**Method.** Our two seats are played by the model as usual, and search takes over only in two cases:

- **Two players left:** the opponent's cards are determined. Solve exactly, and if a forced-win play exists, play it.
- **Three players left:** the other two players' cards are uncertain. Sample 24 distributions from the public information (each unseen card is equally likely to be with either of the two players, and cards publicly known such as tribute are fixed); each distribution is solved exactly to the end as open cards, and the average result of each candidate play is taken; the model's own choice is replaced only if the candidate beats it by at least 0.1 levels on average. The search looks at nobody's hidden cards.
- In all other cases, when the search exceeds its budget (800,000 positions per play), or when the model's choice is already among the best, the model's choice is used. Three-player situations are tried only when the whole table has at most 22 cards.

The cards, seats and opponent are the same as in the November 29 record (the first 1,000 deals of seed 2026111001, one leg per seat swap per deal, DanLM taking the highest-scoring play), and the rules are today's rules. Neither side has randomness, so the two matches differ only where search changed a play. Intervals resample deals 5,000 times.

| Model | Model plays alone | With two-player and three-player search | Extra levels won (95% interval) | Legs with changed result |
|---|---:|---:|---:|---|
| Old main line u195450 | −0.346 | −0.298 | +0.048 [0.032, 0.064] | 163 legs: 124 better, 39 worse |
| Widened u35588 | −0.752 | −0.715 | +0.037 [0.022, 0.051] | 147 legs: 109 better, 38 worse |
| New recipe u7316 | −0.289 | −0.243 | +0.046 [0.032, 0.060] | 131 legs: 105 better, 26 worse |
| Three combined (6,000 legs) | | | +0.043 [0.035, 0.052] | |

The new recipe was also run separately with "two-player search only", to separate the two parts:

| New recipe u7316 | Level difference per leg | Extra levels won over the previous row | Legs with changed result |
|---|---:|---:|---|
| Model plays alone | −0.289 | | |
| Add only two-player exact solving | −0.270 | +0.019 [0.014, 0.026] | 38 legs, all better |
| Add three-player sampled solving as well | −0.243 | +0.027 [0.014, 0.040] | 96 legs: 70 better, 26 worse |

- **The two-player part agrees with the accounting in section 3.** Section 3, using the definition of "forced win", computes +0.022 for the new recipe, the actual play gives +0.019, and not a single leg got worse.
- **The three-player part is worth more than the two-player part, and only a small portion of it was done.** Of the 30,315 plays in three-player situations across the three models, 19,508 were not tried because the whole table had more than 22 cards, 1,659 exceeded the search budget, and of the 9,148 (30%) that were computed, 991 (11%) were changed. Of the 7,597 plays in two-player situations, 197 were changed, and 494 (6.5%) exceeded the search budget.
- **The three-player search makes some legs worse** (about a quarter of the changes are worse). It solves every distribution as open cards, which amounts to assuming that after this play everyone sees the cards and the partner will cooperate seamlessly; in reality this is not so. On average it is still a gain.
- **The win rate is unchanged.** These two stages do not change who takes 1st finisher, only how much is won or lost.
- **Time spent.** Search averages 1.9 seconds per leg (Python, single core), with no optimization.

**One thing seen in passing: the old main line and the widened version are much worse under today's rules than in the original record.** On the same 2,000 legs, with the model playing alone:

| Model | November 29 record (old rules) | Today's rules | Difference |
|---|---:|---:|---:|
| Old main line u195450 | −0.186 | −0.343 | −0.157 |
| Widened u35588 | −0.486 | −0.752 | −0.266 |
| New recipe u7316 | −0.287 | −0.287 | 0.000 |

(This table takes only the legs valid on both sides, so its numbers differ slightly from the table above.) Under today's rules, the new recipe u7316 against the old main line u195450 on the same deals is +0.057 [−0.043, +0.160], so no ranking can be made. See section 5 for the reason. The "extra levels won by adding search" above compares the same program with and without search, and is not affected by this.

### 5. Why the old main line and the widened version lose points under today's rules

**It is not a problem of the evaluation program.** Restoring the rules and the available plays of our seats to what they were when the November 29 record was made, all three models went back to the original record:

| Model | November 29 record | Replay with the then settings restored | Today's settings |
|---|---:|---:|---:|
| Old main line u195450 | −0.186 | −0.190 | −0.346 |
| Widened u35588 | −0.486 | −0.498 | −0.752 |
| New recipe u7316 | −0.287 | −0.294 | −0.289 |

From November 29 to today, our seats can choose from four more classes of plays. Restoring just one class at a time and replaying (2,000 legs each, same cards), to see how much it recovers:

| Restore only this class | Old main line | Widened | New recipe |
|---|---:|---:|---:|
| Today's settings (none restored) | −0.346 | −0.752 | −0.289 |
| A wild card as a single or pair may not be declared small | −0.249 | −0.747 | |
| Keep only the largest declaration of the same hand | −0.255 | −0.746 | |
| Both of the above together | −0.252 | −0.745 | −0.293 |
| Keep only one suit among the same face values | −0.365 | −0.596 | |
| Do not let a wild card substitute for a card already in hand | −0.311 | −0.615 | |
| Both of the above together | −0.328 | −0.496 | −0.293 |
| All four classes restored | −0.190 | −0.498 | −0.294 |

Now count, for each model under today's settings, how many times it chose a play that was not available on November 29 (average count per leg):

| What was chosen | Old main line | Widened | New recipe |
|---|---:|---:|---:|
| The same cards declared as a smaller hand (mainly a wild-card single declared small) | 0.187 | 0.026 | 0.015 |
| A wild card used although the same hand could be played without it (mainly bombs) | 0.049 | 0.152 | 0.013 |
| A different suit chosen among the same face values | 1.36 | 2.67 | 1.29 |

- **The old main line mainly stumbles on "declaring the wild card small".** It declares a wild-card single as a small card about 0.19 times per leg (344 times in 2,000 legs), and restoring this item recovers about 0.09 levels. Restoring either of the first two classes has the same effect, and restoring both does not add up, because "keep only the largest declaration" already removes the small declaration of the wild card. The remaining about 0.06 levels come from suits and wild-card substitution.
- **The widened version stumbles on the other two classes, and the two items roughly add up**: suits about 0.16 levels, wild-card substitution about 0.14 levels. It wastes the wild card in a bomb about 0.15 times per leg (297 times in 2,000 legs), and chooses "change the suit" plays twice as often as the other two models, singles the most (2,553 times, versus 958 for the old main line and 1,037 for the new recipe).
- **The new recipe almost never chooses the plays that cost the first two classes** (0.015 and 0.013 times per leg), so no single item affects it.
- **Why the new recipe is unaffected was not confirmed by experiment.** None of the three models was trained on these plays. One difference between the new recipe and the other two is that when it scores each play, it can see "what cards are left in hand after playing"; whether the wild card is kept or spent, it can see; the other two see only the cards played out. This is the most plausible explanation.

**What this means.**

- The old main line and the widened version cannot be evaluated directly under today's rules: they pick plays they never learned. To evaluate them, our seats must use the November 29 play settings (the script of this section can do this; see the four switches under "Files" below).
- "The new recipe and the old main line cannot be told apart under today's rules" is true, but the reason is that the old main line does not know how to use the added plays, not that the new recipe's playing strength caught up: under the old plays that both were trained on, the old main line still leads by 0.156 levels [0.108, 0.203] (section 12 of [the November 27 round's record](from-scratch-run-2026-11-27.en.md)).
- Models trained from scratch since November 30 have always used today's plays, and do not have this problem.

## What can and cannot be said

- **Can say:** switching to exact search conditioned on "the hidden cards are already determined" covers about 1.25 plays per leg, 52% of legs, and at most 1 level of win or loss. Widening the condition to "the distributions can all be listed" (say 1,000) covers about 3.9 plays per leg. The great majority of the already-measured late-game lead point loss lies outside these two ranges.
- **The two-players-left stage: exact solving is worth about 0.021 levels per leg** (section 3). This is certain to be gained: it needs no training and holds against any opponent. The finding in section 2 that "swapping to DanLM's lead did not improve things" does not contradict it, because DanLM makes just as many mistakes in this stage.
- **The endgame search is worth about 0.04 levels per leg in total, for all three models** (section 4). It is added at play time and needs no training.
- **Not done to the end.** Seventy percent of three-player situations were not tried because many cards were left; how many distributions to sample and how much higher a candidate must be to replace were both set once and not tuned; situations where all four players hold cards were not touched. There is no data on how much more a faster solver could cover or win.
- **Cannot say "search is impossible in situations with many distributions".** When there are many distributions, one can sample a portion rather than list them all. But then many cards remain on the whole table, how long it takes to solve each distribution exactly to the end has not been measured, and "solve as open cards after sampling" assumes everyone sees the cards after this play, an assumption that fails most when the hidden cards are very uncertain.

## Limitations

- The distribution count did not use publicly known holdings (the big jokers revealed by tribute, return tribute and tribute refusal), so it is an upper bound, and the true count can only be smaller.
- The replay covers only plays where "DanLM's first choice differs from ours and its own score margin is at least 0.10", and changes only one step.
- The three models played the same deals, not three independent repetitions. There are many groups, and no multiple-comparison correction was done.
- These deals were played before the November 29 change to the play rules; there is no checkpoint yet of a model trained with the full set of plays to test.
- The opponent in section 4 is only DanLM, the deals are the same 1,000, and the three models are not three independent repetitions.
- The three settings of the three-player search in section 4 (24 distributions, the 0.1-level threshold, the 22-card cap) were tried only in this one combination.
- In section 3, 130 legs were not solved; they have many cards and probably more mistakes, so 0.021 is an underestimate.

## Files

On the local machine, `.work/endgame-coverage-2026-11-30/`: `coverage.py` (the script, runs in about 17 seconds) and `coverage.json` (the numbers of each table). The inputs are the three game records and the three main-test replay results in `.work/game-reading-2026-11-29/`, unchanged.

Section 3 is in `.work/endgame-exact-2026-11-30/` on the local machine: `solve_two.py` (solving, about 6.5 minutes with 10 processes), `analyze_two.py` (statistics), `examples.py` (example deals), `two-new.json` and `summary-new.json` (today's rules), `two-old.json` and `summary-old.json` (old-rules comparison). The code is the engine at commit `ab5918e`.

Section 4 is in the same directory: `endgame_policy.py` (the wrapper that takes over play, and the three-player solving), `closed_loop.py` (the matches), `compare_loop.py` (deal-by-deal comparison), `loop-<model>-<plain|two|both>.json` (per-leg results), `compare-<model>.json`. Each model "playing alone" takes about 1 minute, and "with search" about 6 to 7 minutes (12 processes).

Section 5: `rules_ablation.py` (four switches `--pure`, `--suit-dedup`, `--prune`, `--wild`; the November 29 setting is `--pure 0 --suit-dedup 1 --prune 1 --wild minimal`; `--log` records what each play chose), `abl-<model>-<name>.json` (per-leg results of each setting). Each takes about 1 minute.
