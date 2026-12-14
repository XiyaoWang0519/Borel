[中文](gap-diagnostics-2026-11-27.md) | **English**

# Where the gap to DanLM comes from: five checks and a three-party discussion (2026-11-27)

This is a record of measurements and a discussion; no training code was changed and no training was started. All times are Toronto time.
The models examined were mainly the large model u35588 (2.33 billion decisions, −0.476 levels per round against DanLM, win rate 39.3%) and the old main line u195450 (−0.131).
The next training run decided on this basis is in the [from-scratch training plan](from-scratch-run-2026-11-27.en.md).

## Conclusions

- **The yardstick is largely trustworthy.** In the evaluation against DanLM, history is cleared for every deal, scoring when passing A differs from training, and the two sides' wild-card rules differ; all three were checked,
  and together they affect results by at most 0.06 levels, which cannot explain a gap of 0.48 levels.
- **The gap is a gap in overall playing strength.** Points are lost both in the first half of a round and in the finish, about 0.2 to 0.3 levels each, with no single stage being the main cause.
- **The opponents in training are weak.** Old checkpoints in training play by sampling from probabilities, and are 0.33 to 0.37 levels weaker than when they take the highest score.
- **The two lineages rank in the same order of strength, and mixed teams have no coordination problem.**
- The gap is still entirely in the number of rounds won: the large model gains +2.11 levels on average when it wins and −2.15 when it loses; the magnitude is unchanged, and a win rate of 50% would give −0.02.

## 1. Did clearing history in the evaluation put the large model at a disadvantage

**Question.** Training is whole matches: the first round has empty history and always plays 2, and each later round carries the public record of the earlier rounds. The evaluation against DanLM treats each deal independently,
clears history, and draws the level card randomly from 2 to A. The large model reads history, and this combination in the evaluation was not seen in training.

**Method.** The large model played 400 whole matches of self-play at all four seats, and 4,457 openings of "round 2 onward" were extracted, together with the real public history of the preceding rounds.
Each opening is played against DanLM from both seat arrangements under three conditions: A, the current practice (history cleared); M, with the real round number and the two sides' levels but history cleared; and B, which adds the real history on top.
The cards, DanLM's inputs, tribute outcomes and scoring are identical. The old main line u195450 was given the same comparison as a control.

| Model / history source | Deals | B − A | B − M | M − A |
|---|---:|---|---|---|
| Large model / self-play history | 4,433 | +0.021 [−0.014, +0.057], indistinguishable | +0.048 [+0.014, +0.084] | −0.026 [−0.058, +0.005] |
| Large model / history of whole matches against DanLM (appended, one seat arrangement) | 4,573 | +0.041 [−0.011, +0.091], indistinguishable | +0.050 [+0.002, +0.099] | −0.009 [−0.053, +0.035] |
| Old main line / self-play history (control) | 4,448 | −0.005 [−0.024, +0.014] | +0.005 [−0.007, +0.018] | −0.010 [−0.028, +0.008] |

Brackets are 95% intervals (bootstrap over whole deals). The moderator recomputed the first row from the raw per-round records, and the numbers agree.

- Even taking the upper limit, clearing history costs the large model at most 0.06 levels.
- With the same real round number and levels, having history beats not having it by about 0.05 levels, in the same direction on both sets of deals. This is a secondary comparison with no correction for multiple comparisons.
- All pipeline self-checks pass: the first 300 deals of the standard deal set reproduce the existing results deal by deal; condition A is identical round by round to the unchanged evaluation; cached inference equals full-sequence recomputation.
- **The half not measured:** half of the standard deal set consists of deals without tribute, which the evaluation treats as the first round with a random level card. Such deals have no corresponding history in real matches.
  Splitting the existing 20,000 deals by level card (see Section 2), the combination seen in training (no tribute and playing 2) is no better than other levels: −0.515 versus −0.463,
  a difference of −0.052 [−0.136, +0.037], indistinguishable.

Artifacts: `.work/eval-history-prefix-2026-11-27/` (`README.md`, `PREREG.md`, `results/`, `analysis/`).

## 2. Splitting the existing 20,000 deals by level card

Existing per-deal results of five checkpoints on the same set of 20,000 deals, grouped by level card (the level card is recomputed from the deal seed).

| Checkpoint | Playing 2 | Playing 3 to K | Playing A | A minus (3 to K) |
|---|---:|---:|---:|---|
| Large model u35588 | −0.553 | −0.478 | −0.376 | +0.103 [+0.043, +0.163] |
| Old main line u35588 | −0.907 | −0.875 | −0.741 | +0.134 [+0.072, +0.198] |
| Old main line u44268 | −0.791 | −0.716 | −0.630 | +0.086 [+0.024, +0.149] |
| Old main line u195450 | −0.185 | −0.131 | −0.077 | +0.054 [−0.010, +0.115] |
| Old main line u234993 | −0.142 | −0.170 | +0.004 | +0.173 [+0.110, +0.237] |

- **Playing A is not a disadvantage; it is in fact the best level card.** In training, when playing A the banker side taking 1st and 4th place scores 0, while the evaluation scores +1; this inconsistency caused no loss.
- All five checkpoints are worst when playing 8. They played the same set of deals, so this does not count as five independent pieces of evidence, and a different set of deals is needed to confirm it.
- Deals with tribute versus without: the stronger the old main line, the relatively better it is on deals with tribute (u195450 with tribute −0.095, without tribute −0.168), while the large model is the opposite (−0.494 versus −0.463).
  The large model's masking hides "who holds the tribute cards", and the old main line does not mask it. The two models differ in many other ways too, so this can only be taken as a sign.

The scripts are in the session's temporary directory and were not kept as a suite; recomputing needs only `eval.danlm.arena.generate_deals(20000, 2026111001, 0.5)` and each checkpoint's per-deal result file.

## 3. The wild-card action reduction and the 49 voided deals

- **The 49 voided deals have nothing to do with the action reduction.** DanLM's engine allows a single (or a pair of) wild card(s) played alone to be declared as a rank lower than the level card, while our engine, per
  [RULES.md](../RULES.md) Section 4, only recognizes it as the level card (the national sports administration's competition rules do the same). All 49 are the same chain: DanLM leads this way,
  our side passes, DanLM's partner follows with a small card, our engine judges this play illegal, and the whole deal is voided. Excluding them changes the total score by less than 0.002 levels.
- DanLM does this to hand the lead to its partner. It occurs 244 times in the 20,000 deals. The condition written in RULES.md 13.3, "handle it when we see it used deliberately to come back", has been triggered.
  Of these, 195 were not voided, but our engine recorded that card as the level card and the model thought a joker or a bomb was needed to beat it. The estimated impact is within 0.003 levels, not measured separately.
- All 1,232 "candidate mismatches" are three level cards plus two wild cards: our side recognizes an extra reading of the full house, while DanLM only recognizes a bomb. The evaluation filters these automatically.
- **DanLM plays combinations that are forbidden on our side:** 131 of 85,557 decisions in 2,000 deals (0.15%), roughly once every 15 rounds. Eighty percent are in the opening (hand of 21 cards or more),
  seventy percent are straights and straight flushes, and the most common use is replacing one natural card in a straight with a wild card to preserve a bomb (49 times).
  The rules document's worry of "spending extra wild cards to keep another straight flush" appeared only 3 times.
- Opening up wild-card usage entirely doubles the average number of candidate plays when a wild card is held (28 → 56), up to 1,069 → 2,803 in the worst case.

Conclusion: do not open it up entirely. Consider opening up only the category of "using a wild card to preserve a bomb" once the gap has shrunk to about 0.1 levels.

Artifacts: `.work/action-reduction-audit-2026-11-27/` (done by Gemini 4 Neon; the moderator spot-checked the result files).

## 4. Relay evaluation: losing in the first half or in the finish

**Method.** The first 4,064 deals of the standard deal set, each played from both seat arrangements, with DanLM always as the opponent. Each of our two seats is paired with a DanLM that has received notifications in sync since the deal,
and our model also records the public history throughout. At the switch point, the two partners change hands together. Tribute is the same in all conditions.

With "someone has 10 or fewer cards left" as the switch point (3,981 deals valid for all six ways of playing):

| First half | Finish | Net level difference per round | 1st-finisher rate |
|---|---|---:|---:|
| Ours | Ours | −0.485 | 39.0% |
| Ours | DanLM | −0.293 | 44.1% |
| DanLM | Ours | −0.365 | 42.2% |
| DanLM | DanLM | −0.034 | 49.3% |

- Changing only the finish to DanLM: +0.192 [+0.150, +0.233]. Changing only the first half to DanLM with our side finishing: 0.331 lower than DanLM throughout [0.296, 0.367].
- With a different switch point (54 cards played at the whole table): +0.144 and −0.265, same conclusion; which of the two stages is worse cannot be told apart (−0.042 [−0.092, +0.006]).
- The losses of the two stages add up to more than the total gap, which indicates overlap.
- The "10 cards left" line is drawn early; when triggered, the whole table has usually played only 43 cards, so the "finish" here is most of a round.
- The side that takes over midway faces a position produced by the other side's style, which is unfamiliar to both sides. How much of "our side's takeover loses 0.33" comes from unfamiliarity cannot be separated by this experiment.
- Self-checks: the 8,128 rounds with our side throughout reproduce the old results item by item; for the 2,764 deals with DanLM throughout and identical tribute, the net level difference is 0 for every deal.

Artifacts: `.work/relay-eval-2026-11-27/` (done by GPT-6.2 Astra; the moderator checked the result files).

## 5. Internal play-offs (run on RunPod)

Whole matches, with the same match seed played once in each seat arrangement, 320 seeds per group (about 6,100 to 7,600 rounds).
**This item ran on a RunPod secure cloud RTX 4090**, 77 minutes, about 1.15 US dollars. First 48 seeds were played once on the Mac and once on the machine, and the result of every round was identical.

Our side is the large model u35588, two players taking the highest score:

| Opponent | Opponent samples from probabilities | Opponent takes highest score | Difference |
|---|---:|---:|---|
| Large model u26459 | +0.734 | +0.369 | −0.365 [−0.439, −0.296] |
| Large model u19840 | +1.109 | +0.781 | −0.329 [−0.408, −0.250] |

| Matchup | Net level difference per round |
|---|---:|
| Large model u35588 vs old main line u35588 | +0.495 [+0.442, +0.546] |
| Large model u35588 vs old main line u195450 | −0.426 [−0.482, −0.375] |
| Large model, two players, vs u234993, two players | −0.443 |
| Large model + u195450 (both seat arrangements) vs u234993, two players | −0.196, −0.212 |
| u195450, two players, vs u234993, two players | −0.036 |

- The same checkpoint playing by sampling from probabilities is 0.33 to 0.37 levels weaker than taking the highest score. In training, the old-checkpoint opponents and partners all play by sampling from probabilities.
  This does not answer whether "letting some opponents take the highest score" can train a stronger model.
- The strength ranking from playing each other agrees with the ranking of each against DanLM. The mixed team minus the midpoint of the two pure teams: +0.036 [−0.012, +0.084], indistinguishable.

Artifacts: `.work/crossplay-runpod-2026-11-27/` (`README.md`, `pod-out/`, `parity/`).

## 6. Three-party discussion

It started when the user asked "what else hasn't been tried". Claude Fable 5.2, GPT-6.2 Astra and Gemini 4 Carbon each proposed ideas independently, unable to see one another;
after the moderator checked the key claims, the latter two reviewed each other for one round.

Only one idea was raised independently by all three: when the model scores each play, it cannot get "what cards remain in hand after playing it", and the candidates cannot see each other.

Statements corrected in the discussion:

- "Card-counting information was masked" is not accurate. `card_counter` keeps one's own hand, unseen cards, each player's remaining count and the current table,
  and what is masked is what each player has played, the previous action, tribute and known holdings.
- The large model differs from the old main line in more than two things: the history-reading module, the learning rate and the opponent pool were also changed.
- "The old main line stops getting stronger" rests on a single point, u234993, between 12.8 billion and 15.4 billion. (Another record of the same day,
  [plateau-diagnostics](plateau-diagnostics-2026-11-27.en.md), filled in this stretch with a round-robin of 6 checkpoints: it is flat after 8.5 billion, not circling.)
- Gemini's claim that the search's 0.5-level threshold for changing the move blocks good moves does not hold: on October 20 the threshold was set to 0, with the same result.
- The search's gain shrinks as the model gets stronger; on m7 it is +0.083, with an interval spanning zero.

Where each idea went is in Section 5 of the [from-scratch training plan](from-scratch-run-2026-11-27.en.md).

## Limitations

- The five checks measured only u35588 and a few old main-line checkpoints.
- The checks used different deal sets (the standard 20,000, self-play openings, whole matches), so the values cannot be added directly.
- Items 3 and 4 were done by other models; the moderator checked the result files and key numbers but did not review their scripts line by line.
