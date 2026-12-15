[中文](history-play-style-2026-09-29.md) | **English**

# How the Main Line's End Point Plays: Play Statistics of u2623 against B11 and u0844 (2026-09-29)

Status: finished, local CPU, no cloud cost. This is a description of play style, not a strength evaluation and not a new strength conclusion: all play is greedy, there are only two opponents, B11 and u0844, and the statistics deals are all single-round duplicate deals without tribute; the final test set was not opened.

## Method

- **Models under test**: the main line's end point u2623 (update 2623, about 172 million decisions); the references are B11 main (the MLP baseline) and the previous main-line point u0844 (the end of main-w4, update 844, about 55.3 million decisions). The three checkpoints are the same files used in the strength evaluation (`.work/longrun-batched-eval-2026-09-29/ckpt/u2623.pt`, `u0844.pt`; B11 is `.work/runpod-longrun-2026-09-25/payload/artifacts/b11-main.pt`).
- **Recorder**: `eval/record_games.py` in the repository (commit `aa5d3ef`) does not support history policies and cannot feed them the history event stream. Negative control: running u2623 directly with it fails with `select() before start_match()`. So a copy that supports the history stream, `review_lib.py`, was made in the kit: it calls `start_match()` once per match, and all public actions (including tribute and forced passes) are fed to the history policy through `eval.history_policy.apply_and_observe`, the same event source as the evaluator. All other modules come from a read-only export of `b8c0c54`.
- **Recorder check** (`verify.json`): compare decision by decision in the non-forced play stage (round, seat, cards played, history prefix length).
  | Check | Evaluator decisions | Recorder decisions | Match |
  |---|---:|---:|---|
  | Duplicate deal 0 (two legs) | 202 | 202 | Match |
  | Duplicate deal 1 (two legs) | 135 | 135 | Match |
  | Duplicate deal 2 (two legs) | 182 | 182 | Match |
  | Whole match (seed 424242, 17 rounds, longest prefix 1,747) | 1,239 | 1,239 | Match, same winner |
- **This check is not empty** (`blind_control.json`): with the same 10 deals, turning off u2623's history input (`observe()` set to empty) makes 3 deals (numbers 0, 3, 5) play differently and the other 7 identical. So missing history feeding would be caught by the comparison above.
- **Samples**:
  - Against B11: 1,000 duplicate deals × two legs = 2,000 single rounds, deal seed 20260929; u2623 has 73,548 non-forced decisions, B11 has 72,998.
  - Against u0844: 500 deals × two legs = 1,000 single rounds, seed 20260930; u2623 has 36,683, u0844 has 34,449.
  - These two sets of deals are not the 256 development deals used for the strength evaluation. The seeds were not written into the kit's output files; they were recovered by looking up `generate_deals` from the level-card sequence of the first 12 deals in `statsB11.rounds.json` and `statsU0844.rounds.json`.
  - 5 complete matches were also recorded for replay (MATCHES in `record.py`, seeds 92901–92905): matches 1–3 are u2623 against B11 (seats swapped), match 4 is u2623 against u0844, match 5 is u2623 self-play.
- **Metrics**: defined in `analyze.py`. Ratios are given with Wilson 95% intervals, and differences between the two sides use a bootstrap clustered by deal (2,000 resamples) for the 95% interval. 22 ratios in total were compared, and the intervals are not corrected for multiple comparisons.

## Results: main differences between u2623 and B11 (2,000 single rounds)

| Metric (denominator) | u2623 | B11 | Difference 95% interval |
|---|---:|---:|---|
| Leading a single, the card played is the smallest in hand (single leads) | 3,233/6,258 = 51.7% | 4,313/5,907 = 73.0% | −23.4% .. −19.4% |
| When leading a single that is not the smallest, the smallest card belongs to a pair or combination (same subset) | 1,514/3,025 = 50.0% | 305/1,594 = 19.1% | +27.9% .. +34.0% |
| Bomb played on a partner's cards (all bombs) | 14/5,090 = 0.3% | 63/5,109 = 1.2% | −1.3% .. −0.6% |
| Bomb played as a lead (all bombs) | 74/5,090 = 1.5% | 208/5,109 = 4.1% | −3.2% .. −2.1% |
| Bomb played while an opponent has ≤5 cards left (all bombs) | 814/5,090 = 16.0% | 583/5,109 = 11.4% | +3.3% .. +5.9% |
| Bomb played when only a bomb can beat the opponent and the opponent has ≤5 cards | 612/1,140 = 53.7% | 451/964 = 46.8% | +2.5% .. +11.4% |
| Bomb played when only a bomb can beat the opponent and the opponent has >5 cards | 2,696/8,012 = 33.6% | 2,324/6,831 = 34.0% | −1.7% .. +1.0% |
| Breaking up a combination when following (following with a single/pair) | 5,529/23,790 = 23.2% | 5,147/23,757 = 21.7% | +1.0% .. +2.1% |

- **The total number of bombs is almost the same**: u2623 1.27 per player-round, B11 1.28. The difference is in when to bomb: u2623 rarely bombs its partner, rarely leads with a bomb, and more often saves bombs for when opponents are about to go out.
- **Wild card (heart level card) into a bomb**: each side holds 2,000 wild cards (4,000 player-rounds); u2623 puts one into a bomb 665 times, B11 547 times. This item has only counts, no interval.
- **No distinguishable difference in pass rate**: passing on a partner's cards 84.0% against 84.3% (difference −1.2% .. +0.7%), passing on an opponent's non-bomb cards 24.5% against 24.9% (−0.9% .. +0.2%).
- **Result (description only)**: over these 1,000 deals u2623 is net +0.076 levels per round, 95% interval −0.008 .. +0.160, and the interval contains 0. 1st finisher 51.2% against 48.8%, double-up (both partners finish first and second) 23.8% against 21.9%.

Interpretation (an opinion, not a measurement): u2623's leads look more like "keep combinations first, deal with loose cards afterward", while B11 more often dumps the smallest single directly; u2623's bombs look more like a tool to stop opponents from going out.

## What changed from u0844 to u2623 (1,000 single rounds)

| Metric | u2623 | u0844 | Difference 95% interval |
|---|---:|---:|---|
| Bomb played while an opponent has ≤5 cards (all bombs) | 426/2,439 = 17.5% | 154/2,305 = 6.7% | +9.0% .. +12.5% |
| Bomb played when only a bomb can beat the opponent and the opponent has >5 cards | 1,128/3,377 = 33.4% | 1,228/2,984 = 41.2% | −10.0% .. −5.6% |
| Passing on a partner's cards | 5,696/6,529 = 87.2% | 4,994/6,277 = 79.6% | +6.4% .. +9.1% |
| Passing on an opponent's cards | 6,876/22,332 = 30.8% | 5,931/21,300 = 27.8% | +2.2% .. +3.7% |
| When leading a single that is not the smallest, the smallest card belongs to a pair or combination | 702/1,596 = 44.0% | 465/1,282 = 36.3% | +4.0% .. +11.6% |
| Bomb played as a lead (all bombs) | 35/2,439 = 1.4% | 13/2,305 = 0.6% | +0.3% .. +1.5% |

- Bombs shift from "bomb even when the opponent has many cards" to "save them for when the opponent is about to go out"; fewer plays on the partner. Wild card into a bomb 348 times against 274 (1,000 cards each), into a straight flush 95 times against 184.
- Over these 500 deals u2623 against u0844 is net +0.425 levels per round, 95% interval +0.306 .. +0.542; 1st finisher 56.9% against 43.1%, double-up 29.5% against 16.4%.
- The share of leading the smallest card is the same for both (50.1% against 50.1%, difference −1.9% .. +2.0%), so "not dumping the smallest single" was already present at u0844 and did not appear only in these 8 hours of training.

## Supplementary finding one: how big a bomb when holding 5 or 6 cards of one rank

Recomputed from `statsB11.decisions.jsonl.gz`: when a bomb is played, the rank used has 5 or 6 natural cards in hand (wild cards not counted). "Full bomb" means playing all of those natural cards.

| Holding | u2623 full bomb | B11 full bomb |
|---|---:|---:|
| 5 cards | 597/778 = 76.7% | 671/790 = 84.9% |
| 6 cards | 60/85 = 70.6% | 62/87 = 71.3% |
| Total | 657/863 = 76.1% | 733/877 = 83.6% |

- The difference is mainly when holding 5 cards: u2623 played only 4 cards 181 times, B11 119 times. When holding 6 cards the two are close. No clustered interval was computed for this item.
- Among u2623's 206 "small-bomb splits", in 180 a suit combination of the full bomb also appears among the stored top 4 candidates; under the "merged suits" convention below, only 2 times was the highest merged play not the one played. So the small-bomb splitting is mostly not caused by the greedy artifact below; the model itself more often plays the bomb one size smaller.

## Supplementary finding two: an artifact of greedily taking the largest single action

The evaluation uses greedy play: take the single action with the highest probability. The same play type (same ranks and card type) often has several suit combinations, and the probability is spread across them, so "the single combination with the highest probability" is not necessarily "the play with the highest probability after merging suits". The record stores only the top 4 candidates' probabilities for each history-policy decision, so merging can only be done within the top 4 (wild card usage counts as a different play).

| Sample | Decisions with probability records | Different after merging within the top 4 | Different even if all remaining probability is given to the greedy play |
|---|---:|---:|---:|
| Statistics deals against B11 (all u2623) | 73,548 | 356 (0.48%) | 115 (0.16%) |
| 5 replay matches (u2623 and u0844) | 2,647 | 10 (0.38%) | 3 (0.11%) |

- 0.16% is a strict lower bound; 0.48% looks only at the top 4 candidates, and may both miss combinations outside the top 4 and over-count because of unrecorded probability, so it is not an upper bound.
- Examples:
  - Match 5 (self-play), round 1, play 9, North holds 6 nines: the 4-card bomb ♠9♠9♣9♦9 has probability 0.26, the single largest; two 5-card bomb combinations 0.26 + 0.22 = 0.48. Greedy played the 4-card bomb.
  - Match 4 (u2623 against u0844), round 3, play 48, North u2623: pair of 4s probability 0.23; three pair-of-aces combinations 0.19 + 0.15 + 0.12 = 0.46. Greedy played the pair of 4s, and played a pair of aces at play 52.
  - Statistics deal against B11 `D11L0` (deal number 11 counting from 0, first leg), play 1: straight 6–10 probability 0.29; two 7–J combinations 0.26 + 0.23 = 0.50.
- Training samples from the full distribution and is not affected by this problem. The user has decided not to change the evaluation's selection rule for now.

## A few moments in the replays (opinions, not measurements)

Rounds and plays are numbered as on the replay page (rounds start from 1).

1. **Match 1, round 8 (playing A), plays 84–98**. North u2623 holds a straight flush; East has 11 and then 6 cards, and both times it does not bomb (probabilities 0.96 and 0.82 for passing); after East plays a full house leaving only 1 card, North immediately takes over with a straight flush containing a wild card (0.99), then leads a single ♥6, when East and partner South both have only 1 card left. West follows with ♦J, and South goes out with the big joker. In this round South and North finish first, but North finishes last, so they level up only 1. My view: saving bombs until the opponents are about to go out matches the statistics above; leading a single to the partner is a risky move, which succeeded here.
2. **Match 3, round 9 (playing 9), plays 84–93**. South has gone out, West (B11) has 2 cards left. North first bombs West's three aces with 5555, East bombs back and then plays a full house, and North bombs again with 2222. Both bombs were played when the opponent had 2 cards left; the result is that West still finished second, and South and North levelled up 2 with 1st and 3rd finishes.
3. **Match 5, round 1, play 9**: see supplementary finding two, a 4-card bomb played from 6 nines.
4. **Match 4, round 3, play 48**: see supplementary finding two, the choice between pair of 4s and pair of aces.

## Limitations

- All play is greedy, while training samples; the play statistics reflect the greedy policy.
- There are only two opponents, and the statistics deals are all single-round duplicate deals without tribute, with no match-level context of levels and tribute.
- 22 ratio metrics are compared at the same time without multiple-comparison correction, so marginal differences in single items should be treated with caution.
- The metric definitions (for example "breaking up a combination" looks only at straights, consecutive pairs, plates and bombs that natural cards can form) are an approximation, see `analyze.py`.
- The 5 replay matches are only examples; u2623 won all 3 against B11, but 3 matches are not enough to show who is stronger.

## Code and artifacts

- The kit is in `.work/game-review-2026-09-29/` (`.work/` is not in the repository): `record.py` (lineups and seeds), `review_lib.py` (the history-stream recorder copy), `verify.py` / `verify.json`, `blind_control.py` / `blind_control.json`, `analyze.py`, `analysis_b11.txt`, `analysis_u0844.txt`, the raw decisions `statsB11.decisions.jsonl.gz`, `statsU0844.decisions.jsonl.gz`, `viewA/viewB.decisions.jsonl`, and the replay page `game-review.html` (data in `games.json`).
- At run time `PYTHONPATH` points to the read-only export of `b8c0c54` at `.work/longrun-batched-eval-2026-09-29/src-b8c0c54/`. The recorder copy was not committed to the repository.
- Supplementary findings one and two were recomputed for this report, reading only the decision files above.

## Next steps

1. If replays are used for analysis later, merge the history-stream recorder into `eval/record_games.py` and keep the check above as a test.
2. The greedy artifact affects about 0.48% of decisions by the top-4 count (strict lower bound 0.16%); not handled for now. If the evaluation rule is changed in the future, the convention must be decided first and then remeasured on the same 256 development deals.
3. Whether "small-bomb splitting" and "not dumping the smallest single" are advantageous can only be answered by a strength comparison; these statistics cannot answer it.
