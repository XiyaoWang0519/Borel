[中文](back-return-trial-2026-11-29.md) | **English**

# How much more can be won by returning a different card (2026-11-29)

## Measured results

In each deal only one return tribute (back-return) is changed; the rest of the exchange follows the rules. The table below includes the zero-difference positions where the rules' first choice is selected. The unit is the **net level-up difference for our team per target back-return**, with intervals computed over independent deals.

| Returned to | Trial deals per candidate (screening / reselection) | Real deals | Deals with a changed choice | Mean net level difference | 97.5% interval |
|---|---|---|---|---|---|
| Partner | 24 / 100 | 55 | 26 | +0.074 | [-0.067, +0.215] |
| Partner | 48 / 200 | 55 | 31 | +0.011 | [-0.141, +0.166] |
| Opponent | 24 / 100 | 64 | 29 | -0.149 | [-0.322, +0.018] |
| Opponent | 48 / 200 | 64 | 24 | -0.050 | [-0.195, +0.092] |

Neither group met the pre-run criterion. **For now, keep the rule-based back-return and defer connecting back-return to PPO.** Both sets of intervals also leave room for +0.05 levels, so a smaller gain is still possible. This is the trial-play performance of a fixed u7316; the effect after specifically training a back-return head still needs a separate test.

After doubling the budget, the increment on the same real hands is -0.062 levels for partner (interval [-0.153, +0.013]) and +0.099 levels for opponent (interval [-0.048, +0.239]). Both intervals cross zero, so it cannot currently be confirmed that doubling the budget improves the real score.

![Net level difference on real deals relative to the rules, for the small and large trial-play budgets](data/back-return-2026-11-29/real-deal-gains.png)

### Which back-returns won on real hands

Classified by the card the rules would originally have given away. Positive and negative differences are judged from the mean result over 32 play seeds. A positive difference in one deal may contain sampling luck and cannot be taken as a general rule for that card type.

| Card the rules would send | Returned to | All | Changed | Positive | Negative | Mean net level difference |
|---|---|---|---|---|---|---|
| Single in the middle of a straight | Partner | 33 | 19 | 9 | 10 | -0.038 |
| Single in the middle of a straight | Opponent | 34 | 9 | 3 | 6 | -0.069 |
| Single only at a straight's endpoint | Partner | 10 | 4 | 1 | 3 | -0.062 |
| Single only at a straight's endpoint | Opponent | 6 | 0 | 0 | 0 | +0.000 |
| Single not in a complete natural straight | Partner | 4 | 1 | 1 | 0 | +0.008 |
| Single not in a complete natural straight | Opponent | 7 | 0 | 0 | 0 | +0.000 |
| One of a pair of the same rank | Partner | 8 | 7 | 5 | 2 | +0.309 |
| One of a pair of the same rank | Opponent | 17 | 15 | 6 | 7 | -0.051 |

Of the 33 connecting-point positions returned to the partner, 9 can also use a wild card (配子) to fill the gap. In 15 deals the large budget actually kept at least one natural straight that would otherwise have been lost, and 7 of them gained a positive difference on the real hands.

Of the 34 connecting-point positions returned to the opponent, 11 can also use a wild card to fill the gap. In 8 deals the large budget actually kept at least one natural straight that would otherwise have been lost, and 3 of them gained a positive difference on the real hands.

A stricter breakdown is listed separately: the rules would send the only natural card in the middle of a straight, with none of the penalties for breaking a pair, a triple, a bomb or a straight flush, or for sending a 5 or 10. This is exactly the case the fixed rules treat as an ordinary single. The following is a post-hoc split and cannot replace the criterion for the whole group.

| Returned to | Unprotected connecting points | Changed | Kept the original natural straight | Positive | Mean net level difference |
|---|---|---|---|---|---|
| Partner | 25 | 16 | 13 | 7 | -0.077 |
| Opponent | 32 | 9 | 8 | 3 | -0.073 |

Two real hands returned to the partner directly address the opening question. Both hands hold natural 5, 6, 7, 8, 9, and the rules would send ♠7 and ♥7 respectively. The trial play on the first hand returned ♦4 instead, keeping the straight, and our team won 0.375 fewer levels on average (partner-014); on the second hand it returned ♦3 instead, also keeping the straight, and won 0.125 more levels on average (partner-029). Both numbers are averages over 32 play pairs on their own original hands, and explain two different deals.

[Per-deal results](data/back-return-2026-11-29/positions.csv) · [Summary numbers](data/back-return-2026-11-29/summary.json) · [Per-deal raw hidden hands, branch scores and real hands](data/back-return-2026-11-29/raw-rounds.jsonl.gz) · [Complete local archive including the frozen source](../../.work/back-return-2026-11-29/raw-evidence.tar.gz)

Each row of the raw compressed file is one independent real deal. The worlds file segment of each stage lists the four sampled hands, the play seeds and the order of candidate cards; the scores file segment is arranged first by hidden hands, then by candidate. The real segment gives the repeated scoring on the original deal; when both budgets choose the rules' card, that deal is recorded as zero directly.

## Pre-run agreement

Only our side's single back-return is changed; for tribute and, in the double-tribute case, the other player's back-return, the current house engine rules are used throughout. All four players are fixed to u7316, sampling moves from the model's original probabilities at temperature 1. Every branch is played out as a full deal, scored by the net level-ups of the returning player's team. Campus or local compute is used.

- Positions are drawn from independently shuffled real double decks, keeping the duplicate evaluation's random level card, previous-deal finishing order and no-level-holder setting. In each deal the first or second back-return slot is drawn at random, and nonexistent slots are skipped. Each deal is selected at most once. This represents back-return opportunities in standard evaluation deals; there is no play history from the previous deal. Partner and opponent are collected in equal numbers and answer the question separately.
- All candidates of the same hand share the same hidden cards and play random numbers. The selection program is given only its own original hand and the public exchange history. After the original deal is drawn, the engine replays it from the start, and must reproduce all known rule choices, including no tribute refusal, tied tribute suits and back-returns that have already happened. Every accepted set of hidden cards must reproduce the same hand, whom to return to, the legal candidates and the rules' first choice.
- In the small budget each candidate is first tried on 24 deals, keeping the top two and the rules' first choice, and each is re-compared on another 100 deals. The large budget is 48 and 200 deals; the two budgets share the prefixes of their respective stages and both re-select the top two from the first round. Ties keep the rules' first choice first, then follow the engine's candidate order. The second round is rescored.
- Only after selection are the real four hands from which the position was generated used for verification; the small budget, the large budget and the rules use the same set of 32 new random seeds. Identical choices are recorded as zero. Each position is first averaged over the 32 seeds, and then intervals are computed over positions. The fraction of changed choices and the difference after doubling the budget are also given. A per-deal "win" means that the position's mean difference on the real hands is positive, from which one cannot assert that the single-deal effect is significant.
- First, 4 deals per class are taken as a variance pilot, and the pilot does not enter the formal statistics. The formal sample size of each class is set by the standard deviation s of the per-deal difference under the large budget in the pilot, rounded up from (2.24 × max(s, 0.20) / 0.15)², with at least 12 and at most 64 deals per class. This cap is a compute trade-off of this bounded evaluation, and where the interval is still wide, the conclusion is withheld. Formal deal seeds are separate from the pilot.
- The large budget is the primary criterion. For each of the two receiver groups, whole deals are resampled 10,000 times, taking a two-sided 97.5% interval for each, controlling false positives when looking at the two groups together. Only if a class's point estimate is at least **+0.05 levels per back-return** and the lower end of the interval is above 0 does it support connecting that class to training; if the upper end of the interval is below +0.05, this method did not reach a magnitude worth pursuing. All other cases count as insufficient evidence. The small budget and the card-type analysis are used only for explanation.
- "Straight connecting points" are listed separately: the card the rules return is the only natural card of that rank, located in the middle three slots of a complete natural five-card straight; removing it makes that window disappear. Endpoints, pairs/triples/bombs and other singles are also reported, recording whether a wild card can still fill the gap. The totals of each class, the number of changed choices, the number of positive differences on real hands and the mean net difference are given; causes are not inferred backwards from winning individual cases only.

This section was written before the model's trial play. The raw data and frozen copies are kept in the repository's `.work/back-return-2026-11-29/`.

## What was actually done and the checks

The original deal is shuffled first, tribute and back-return follow the rules, and the position is cut off only when the target seat is reached. The selection program receives only the returning player's own cards and the public history. From before the shuffle, it deals out the other three hands again, first dealing to the seat with the strictest limit "the largest card in hand cannot exceed the tribute card", with the heart level card as an exception. The engine then replays from before tribute, and a sample is accepted only if there is no tribute refusal, the tribute giver actually picks the same suit by the rules, and the back-returns that have already happened are also identical. This also exploits the known fixed tribute policy. Real-deal verification uses the original shuffle record. See the [sampler](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/eval/back_return_worlds.py) (deleted from the repository on 2026-12-07) and the [trial-play program](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/eval/back_return_trial.py) (deleted from the repository on 2026-12-07).

Play uses the full legal candidates and the public exchange history. Each seat draws random numbers according to its own decision count, and the two back-return choices use the same random numbers in the same repetition. 4 positions and 16 full-deal branches were checked independently by computing the full history hand by hand, and the 16 final-result net levels are the same as in the formal batch computation. Another 64 deals were drawn, and for each deal the card counts of the two decks, the engine's tribute and back-return, the receiver, the current hand, the candidates and the rules' first choice were checked. [Check results](../../.work/back-return-2026-11-29/validation.json)

The sampling distribution was also compared separately. In a position where the level is 4 and the tribute publicly given is the ♠A, the tribute giver may still hold a heart 4 wild card. With the other three hands fully reshuffled and screened deal by deal with the engine, 1,024 deals were accepted, and 34.7% of the tribute givers held that wild card. The formal sampler drew another 1,024 deals, with 35.4% correspondingly. Under the two methods, the mean number of ♠A before tribute is 1.212 and 1.214. Regression cases that deliberately create single-tribute and double-tribute refusals, and tribute of a small card while still holding a larger non-wild card, were all rejected. The 40 related tests pass. [Independent reshuffle comparison](../../.work/back-return-2026-11-29/sampler-crosscheck.json) · [Test log](../../.work/back-return-2026-11-29/tests.log)

The local source is a workspace snapshot based on `0fe5b3d7580c026bf06a9826608cb2c7c579b1ef`; the experiment was compiled separately and involves no change to the rules or the oracle. The snapshot content SHA-256 is `0db25b96c9676e9ab8f3d3122e4f13216d837112301f52f64f5b296b009953e5`. The u7316 slim checkpoint SHA-256 is `aacc8a86158ac2e0ecb6bdf10c8cf932af3871b77fc2ee9790c516757fbefeed`. The SHA-256 of the pre-written criterion is `09fb9788e1fd8a98b9bf771b6310d53c75a4c9e94481923c1b86f249c8cd1e54`. Pilot deal seed 20261129091, formal deals 20261129092. [First-version source manifest](../../.work/back-return-2026-11-29/source-identity-v1.json) · [Original pre-run text](../../.work/back-return-2026-11-29/preregistered.md)

## How many straight connecting points the rules actually send

Another 10,000 original deals were shuffled, looking only at the exchange and not at wins or losses. The level card and the previous-deal finishing order follow the evaluation distribution above, seed 20261129094. There were 11,342 back-returns in total. The table below counts the **natural** straights that would disappear once the card is taken; with a wild card in hand there is a chance to fill the gap, at the cost of using up the wild card. A single card may sit in several straights at once, and each back-return is counted once.

| Returned to | Count | Rules' first choice is in the middle of a straight | Of which no wild card in hand to fill | Mean number of legal back-returns |
|---|---:|---:|---:|---:|
| Partner | 3,199 | 1,990 (62.2%) | 1,234 | 14.58 |
| Opponent | 8,143 | 4,891 (60.1%) | 3,105 | 14.51 |

In this batch of openings, the partner accounts for 28.2% of actual back-return opportunities. The formal evaluation deliberately collects more partner cards and reports the two groups separately. Specifically for 5, 6, 7, 8, 9: there were **615 cases** with only one natural 7 in hand yet choosing it to return, of which 234 went to the partner and 381 to the opponent. After checking the rules' penalties item by item, **593** of these 615 cases treated the 7 as an ordinary single with no penalty at all for breaking up cards. Relaxed to any rank, 6,044 of the 11,342 back-returns (53.3%) send such a completely unprotected single in the middle of a straight. This answers "how often is this kind of card encountered". Whether it should be kept depends on the net level difference after trial play on real hands. [All opening records](../../.work/back-return-2026-11-29/opening-rows.jsonl) · [Statistics script](../../.work/back-return-2026-11-29/count-openings.py)

## Formal quantities locked after the pilot

The pilot used 8 real deals, 4 per class. Under the large budget, the sample standard deviation of the per-deal mean difference "chosen back-return minus the rules" is 0.493 levels in the partner group and 0.585 levels in the opponent group. Substituted into the pre-run formula, the formal groups are **55 deals and 64 deals**, and the formal results use only these 119 deals. The opponent group hits the cap of 64 deals. Both classes use another set of independent seeds. [Pilot per-group summary](../../.work/back-return-2026-11-29/pilot-summary.json) · [Formal sample manifest](../../.work/back-return-2026-11-29/confirmation-size.json)

While checking tied scores during execution, it was found that if two non-rule candidates in the second round tie, the first version would reuse the first-round score order. This has been corrected to the engine candidate order agreed before the run; the choices of the 8 pilot deals and the formal sample sizes were not affected. The revised snapshot changes only this one line, with content SHA-256 `8dcf64fb6d270fc1e7b0cd536740d8f381e8e6d4bbe506fdb5fa2fe05ed11976`. At acceptance, the choices were re-made from the raw scores under the same rule. [First-version manifest](../../.work/back-return-2026-11-29/source-identity-v1.json) · [Revision record](../../.work/back-return-2026-11-29/freeze-v2.json)

For recomputation, the same program receives `pilot` or `confirm`, the back-return target and the index separately. For example, specifying `--split pilot --root partner-000` independently reruns the first pilot deal for the partner; the per-stage files save the hidden hands, play seeds, the final level of each candidate and the difference between the two back-returns on the real hands. Identical choices are recorded as zero directly. The statistics resampled by position are in the [summary program](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/eval/back_return_summary.py) (deleted from the repository on 2026-12-07).


## Completion check

The formal part actually played 164,024 branches, of which 4,960 were scored on real hands. Including the pilot, the total is 175,560. All scores of 127 positions were read back independently, the first choices of both budgets, tie ordering, number of changed choices and per-deal differences were recomputed, and 31,496 sampled sets of hidden cards were re-verified with the same engine. All formal results come from this machine's CPU. Campus CPU job 23387 produced no output 10 minutes 18 seconds after being allocated and was released, so the campus results counted are zero. [Compute record](../../.work/back-return-2026-11-29/compute.json) · [Raw data audit](../../.work/back-return-2026-11-29/audit.json)
