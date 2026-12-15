[中文](play-information-2026-11-29.md) | **English**

# Play reduction, public information and original-judge re-check

2026-11-29, re-checked on the local worktree `0fe5b3d`. Training follows the house rules; Botzone follows the original judge rules stored in the repository. The original judge SHA-256 is `49a7346ddc0a06ebd8922e582d535fbc6fb5418ddea16b023a5f3384fc9b6fd9`. Per-game logs, raw inputs, check scripts and source digests are kept in [.work/play-information-2026-11-29](../../.work/play-information-2026-11-29/).

## Which plays can be merged

Check in turn what remains in hand after the play, what each seat can observe under this ruleset, and whether the later legal replies and the settlement are identical. If any of these differ, keep the choice. A remaining hand that happens to score the same in one endgame is no reason to merge two actions across all deals.

| Case | Implementation and reason |
|---|---|
| Same natural rank, different suits | Training, model play and human card selection all use Full. Suits affect the remaining hand, and partners and opponents can also see which suits were actually played. |
| The same set of physical cards has several legal combination types or main points | Each declaration gets its own row. Even if our own remaining hand is identical, a later player may be able to answer only the low declaration. |
| Two physical cards with the same face from the two decks | house publishes only the face and the count, so the two copies of the same face are interchangeable. Botzone publishes card IDs; when both are in hand, each can be chosen separately, and tribute and return records are tracked by ID. |
| The secondary point of a full house | house's actions and public record carry only the combination type, main point and actual faces. Botzone publishes the secondary point; three natural 5s plus two wild cards have 12 legal secondary points. Each can be played, encoded and replayed. |
| Same wild-card declared point, differing only in declared suit or declared ID | By convention treated as one declaration. ♥7 declared as a single 5 gives the model only one option declaring 5. The ID of the ♥7 actually played is still recorded. Where the suit turns the legal combination from an ordinary straight into a straight flush, the two combinations are each selectable. |
| Order of the cards within one play | The engine treats it as a multiset; for the same set of actual IDs, combination type and declared points, Botzone gives one fixed spelling. |

The training and checkpoint behaviour probes explicitly use the full house candidates, recording the action-set version and the wild-card usage configuration. Botzone keeps its original 154-dimensional candidate width, and encodes the secondary point and the physical copies in free positions of the corresponding combination types. The public history keeps the information about which copy was played, while the private hand structure of tribute and return tribute is still removed from the public history. The `wild_usage` enumeration for wild cards is handled by an independent change made in the same period. Botzone itself allows a lone wild card, as a single or a pair, to be declared as any natural point; in house these two kinds can declare only the level card.

## The same endgame through the real entry points

Playing level 7, our leading seat has ♠5, ♦5, ♠9, ♦9, ♥7 and ♦10. The partner holds three 8s and a pair of 3s. Branching from the same legal 108-card game prefix, with the other three seats and the later policy held the same.

| Leader's choice | Training and human entry | Botzone original judge |
|---|---|---|
| The same five cards declared as three 5s with two 9s | Default VecEnv row 13 (counting from zero) can be submitted; web hint probability 54.42%, and after selection the event reports three 5s | The partner plays three 8s with a pair of 3s and goes out in one hand; our side levels up 3 |
| The same five cards declared as three 9s with two 5s | Default VecEnv row 14 can be submitted; web hint probability 37.12%, and after selection the event reports three 9s | The partner passes; our side levels up 1 |
| ♥7 declared as a single 5 | This lower declaration belongs to Botzone rules | The normal play entry picks the declaration of 5; the partner has three natural single-8 candidates, and after one is chosen the original judge continues |
| ♥7 declared as a single level-card 7 | Both rulesets accept the level card | The partner has zero natural single-8 candidates. Forcing a single 8 as a counterexample, the original judge returns `SMALLER_POINTS` |

For Botzone's two-branch test, a targeted scorer chose each target from among the normal candidates, and the original judge then ruled. The web probabilities come from the existing u7316 model. The original u73780 weights were also run through both release entry points, the ZIP and the single file; both chose three 9s on their own, and the original judge accepted both. [Training and web HTTP record](../../.work/play-information-2026-11-29/web-training-endgame.json) · [Full-house full settlement](../../.work/play-information-2026-11-29/botzone-endgame.json) · [Wild-card single branch](../../.work/play-information-2026-11-29/endgame-single.json) · [Packaged entry](../../.work/play-information-2026-11-29/packed-entry.json)

The declared suit was re-checked on its own. The same ♥7 was written as ♠5, ♥5, ♣5 and ♦5, and the original judge accepted all four. Continuing from a fixed real game with u73780 playing all four seats, the next 10 plays were identical hand by hand, and the final scores of the four branches were also identical. An independent regression also compared the next player's observation, the public-history tokens and the full candidate matrix, and all three were byte-for-byte identical. [Four original-judge branches](../../.work/play-information-2026-11-29/wild-suits.json)

## Coverage and limits

- 50 random opening hands for each of the 13 levels, seed 20261129. For the 650 hands, the default training candidates equal C++ Full item by item, 499,337 in total. Grouped by the earlier suit reduction there would be only 298,218, and 618 hands are affected. The widest hand has 3,216 rows, with the VecEnv encoding aligned row by row; the features of the 3,216 rows are all distinct, u7316 gave every row non-zero probability on CPU, and the last row also executed. [Per-hand record](../../.work/play-information-2026-11-29/suit-hands.jsonl) · [Model and VecEnv results](../../.work/play-information-2026-11-29/suit-training.json)
- Nine groups of small hands deliberately containing double wild cards, repeated suits, straight boundaries, joker pairs and long bombs were used to check 380,637 spellings of declarations. The original judge recognised 6,904 legal declarations. Accumulated across hands, mapping to actual IDs, main and secondary points and combination type gives 2,397 distinct candidates. The Botzone entry agrees item by item, and the C++ platform rules agree under projection onto card faces. All 5,775 follow comparisons among 76 combination types and main points agree. The original judge itself raised exceptions on 490 invalid inputs, and the independent classifier also did not recognise them as legal. This enumeration covers the selected hands. [Per-hand reverse enumeration](../../.work/play-information-2026-11-29/reverse.json)
- Two ♠3s were also verified with the original judge's public record. Seat 3 originally held card 10 and publicly received card 64. After card 10 is played, the next player can still determine that seat 3 holds card 64; after card 64 is played, that certain information disappears. The history tokens of the two branches also differ. [Portable original-judge regression](../../tests/test_botzone_fallback.py)
- Played 39 complete original-judge games with u73780, covering 13 levels, no tribute, single tribute and double tribute. 3,847 play requests, zero judge errors, zero fallbacks. A stress deal with 96,019 candidates and repeated faces also completed local NumPy inference. [Per-game list and raw logs](../../.work/play-information-2026-11-29/rounds.jsonl) · [Local stress sample](../../.work/play-information-2026-11-29/packed-entry.json)
- What this verified is candidate reachability, the public encoding and rule consequences. The existing weights were not retrained for the new candidates; the average strength and GPU throughput of training after the change have not been measured. Botzone verification ran locally with the original judge shipped in the repository. [Code, weights and judge versions](../../.work/play-information-2026-11-29/sources.json)

## Automated regression

The 90 C++ tests and the independent Python oracle's 14 rule test groups pass. Full mode was deep-checked step by step over 10,000 games and 751,600 decisions, with zero failures. The full Python suite gives 2,063 passed and 434 skipped. The random-seed checks of two historical experiments need `root-00-selection.npz` on the external drive, which this machine does not have, and both returned `FileNotFoundError`. [C++ tests](../../.work/play-information-2026-11-29/native.log) · [Deep random-game check](../../.work/play-information-2026-11-29/fuzz.log) · [Full test run](../../.work/play-information-2026-11-29/suite-final.txt)
