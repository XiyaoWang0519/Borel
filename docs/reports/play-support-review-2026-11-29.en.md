[中文](play-support-review-2026-11-29.md) | **English**

# Four fixes added after review: wild-card declarations lowered, big jokers shown on tribute refusal, no distinction between the two decks, full house with a pair of wild cards counts as one play (2026-11-29)

This is the record of a review of the three play audits from the same day. The first four sections are changes that are implemented and tested; the fifth section lists items that were not handled. Base commit `0fe5b3d`; the changes are all in the local working tree, there was no retraining, and the effect on playing strength was not measured. [Previous report](play-information-2026-11-29.en.md) · [Original referee follow-up](play-support-followup-2026-11-29.en.md)

## 1. The house rules let a wild card played alone or as a pair declare a small value (implemented)

Previously the house rules said a wild card played alone could only be a level card, and two wild cards could only be a pair of level cards. The owner confirmed that the actual way of playing is: a wild card played alone can be declared as a small card, so that the partner can take it. The original Botzone referee and DanLM already allow this. Training used house, so the model could never choose this play in training.

Now house allows one wild card to be declared as any single from 2 to A (including the current level), and two wild cards as a pair of any rank. The next player must beat the declared rank. A joker cannot be replaced by a wild card; that does not change.

- Rule text: [RULES.md](../RULES.md) section 4, wild-card rules 2 and 3, decision item O12, test vectors T-ORD-03, T-ORD-06, T-PAIR-05, T-LEG-02, T-LEG-10.
- Switch: `RuleConfig::pure_wild_declarations`, on by default in house and explicitly off in the `ogd` profile (the OpenGuanDan simulator only lists the level-card reading). The Python side can read and write this switch; turning it off gives the house of before November 29, used to reproduce old evaluations.
- The independent oracle was changed for the "all wild cards" branch to follow the new rule text. This is a rule change, not an oracle change made to let the engine pass.
- Measured: with level 7, the first player plays ♥7. When the declared value is 5, the next player's ♠4 can only pass and the partner's ♠8 can take it; when declared as the level card, the partner can only pass. In the partner's observation, the rank slot of the cards on the table is the declared rank.
- The training move-set label changed from `full_face_multisets_v1` to `v2`; behavior probes built under the old label are rebuilt.

## 2. The model can now see who showed a big joker on tribute refusal (implemented)

Section 10 of the rules lists "which seats showed a big joker on tribute refusal" as public information. The engine always recorded it and the search's deal sampling also used it, but the model's observation did not read it. Before the fix, the three splits of a double-down tribute refusal (previous player two, one each, next player two) looked completely identical to the first player.

The fix adds no input dimension: the observation already had a block "cards this seat is publicly known to still hold" (previously recording only tribute and return-tribute cards), and the big jokers shown on tribute refusal are now recorded there too, removed as they are played. So old weights still load.

| Split of the big jokers between the two losers | "Known to hold big joker" seen by the first player (next player, partner, previous player) |
|---|---|
| Next player two | 1, 0, 0 |
| One each | 1, 0, 1 |
| Previous player two | 0, 0, 1 |

After the seat holding two plays one, the flag stays 1. Botzone only announces "tribute refused" and not by whom, so the Botzone entry only marks the last finisher on a single-tribute refusal (both jokers must then be in that player's hand) and does not mark a double-down refusal.

## 3. The Botzone entry no longer distinguishes which deck a card is from (implemented)

Botzone numbers the two decks separately. The old entry, to let the model know which card from which deck it was playing, split the same hand into rows by number and wrote values into the model input that training never produced, for example 0.5 in the "holds two" slot.

Before the fix, its effect was measured. Using u73780 playing 10 random deals against itself, 850 decisions with a real choice, the same position was scored with "the input the entry fed at the time" and with "the input used in training", comparing only which play and which declaration was chosen:

| Part replaced | Decisions whose choice changed |
|---|---:|
| Everything replaced by the entry's input at the time | 157 (18.5%) |
| Only the hand, played-card and unseen-card representations replaced | 138 |
| Only the candidate-play representation replaced | 50 |
| Only the history representation replaced | 0 |

The owner's decision: the two decks are exactly the same, so we only need to know how many copies of a card there are, not which deck each came from. The current approach:

- A play has only one candidate row. The number is chosen only when filling in the reply. When the hand holds two copies of the same face and only one is played, the one that others already know is in this hand (from public tribute and return tribute) is played first.
- The model's input on Botzone is the same kind as in training: only face and count. The test checks that every scoring input contains only 0 and 1.
- When an opponent plays any copy of a face, every other seat sees the same thing: one of this face was played, and this hand is no longer guaranteed to still hold one.

[Pre-fix probe script](../../.work/play-support-review-2026-11-29/botzone_input_probe.py) · [Pre-fix result](../../.work/play-support-review-2026-11-29/botzone-input-probe.json)

## 4. A full house using two wild cards as the pair counts as one play (implemented)

When three 5s plus two ♥7 are played as a full house, Botzone allows the two wild cards to be written as a pair of 12 different ranks. The five cards played, the follow-play threshold (three 5s) and the scoring are the same. The owner decided to deduplicate. Now house and Botzone both have only one row; the same five cards as "a bomb of five 5s" remain a separate selectable row. Which pair to write in the reply is fixed by the entry to one choice, and the original referee accepts all 12. The corresponding engine switch `declare_full_house_pair` and the input slot it occupied were removed.

## 5. Not handled

- On resume, no check is made whether the move set has changed. The November 27 run was trained on a pruned move set.
- Tribute and return tribute are still chosen by fixed rules.
- On a Botzone double-down tribute refusal, the platform does not announce who holds the two big jokers, so the entry does not mark it.

## Verification

- 91 C++ tests pass, and the UBSan build also passes all 91; fuzz under UBSan ran 20,000 deals, 1,503,978 decisions, 0 failures.
- Full Python suite run file by file: of 2,510 items, 2,074 passed, 434 skipped, 2 failed. Both failures are a missing local data file from October 17, `root-00-selection.npz`, the same as before the changes. [Per-file results](../../.work/play-support-review-2026-11-29/python-suite.jsonl)
- New regression tests are in [test_play_support.py](../../tests/test_play_support.py) (whether the partner can take a wild card declared small, observations for the three tribute-refusal splits) and [test_rules.cpp](../../cpp/tests/test_rules.cpp).
- Original Botzone referee, whole deals: u73780, optional search off, 39 deals covering 13 level cards and no tribute, single tribute and double tribute, of which 7 deals had tribute refusal. All 3,522 play requests settled normally, with zero fallbacks and zero rulings against us. The number of plays differs from the 3,847 earlier the same day because the choices changed once the model input was restored to what it was in training. [Per-deal results](../../.work/play-support-review-2026-11-29/rounds.jsonl)
- This round also took over the closing verification of the `wild_usage = all` change set, and the numbers above are the results with all changes combined.

## Limits

The old weights were trained under the old rules. When evaluating the old weights under today's house, they meet the "wild card declared small" candidate that was never in training, so the results cannot be compared directly with earlier numbers. To reproduce an old evaluation, turn `pure_wild_declarations` off.
